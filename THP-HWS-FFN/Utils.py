import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer.Constants import PAD
from transformer.Models import get_non_pad_mask
from transformer.SubLayers import WakeSleepProjection


def softplus(x, beta):
    # hard thresholding at 20
    temp = beta * x
    temp[temp > 20] = 20
    return 1.0 / beta * torch.log(1 + torch.exp(temp))


def compute_event(event, non_pad_mask):
    """ Log-likelihood of events. """

    # add 1e-9 in case some events have 0 likelihood
    event += math.pow(10, -9)
    event.masked_fill_(~non_pad_mask.bool(), 1.0)

    result = torch.log(event)
    return result


def compute_integral_biased(all_lambda, time, non_pad_mask):
    """ Log-likelihood of non-events, using linear interpolation. """

    diff_time = (time[:, 1:] - time[:, :-1]) * non_pad_mask[:, 1:]
    diff_lambda = (all_lambda[:, 1:] + all_lambda[:, :-1]) * non_pad_mask[:, 1:]

    biased_integral = diff_lambda * diff_time
    result = 0.5 * biased_integral
    return result


def compute_integral_unbiased(model, data, time, non_pad_mask, type_mask):
    """ Log-likelihood of non-events, using Monte Carlo integration. """

    num_samples = 100

    diff_time = (time[:, 1:] - time[:, :-1]) * non_pad_mask[:, 1:]
    temp_time = diff_time.unsqueeze(2) * \
                torch.rand([*diff_time.size(), num_samples], device=data.device)
    temp_time /= (time[:, :-1] + 1).unsqueeze(2)

    temp_hid = model.linear(data)[:, 1:, :]
    temp_hid = torch.sum(temp_hid * type_mask[:, 1:, :], dim=2, keepdim=True)

    all_lambda = softplus(temp_hid + model.alpha * temp_time, model.beta)
    all_lambda = torch.sum(all_lambda, dim=2) / num_samples

    unbiased_integral = all_lambda * diff_time
    return unbiased_integral


def log_likelihood(model, data, time, types):
    """ Log-likelihood of sequence. """

    non_pad_mask = get_non_pad_mask(types).squeeze(2)

    type_mask = torch.zeros([*types.size(), model.num_types], device=data.device)
    for i in range(model.num_types):
        type_mask[:, :, i] = (types == i + 1).bool().to(data.device)

    all_hid = model.linear(data)
    all_lambda = softplus(all_hid, model.beta)
    type_lambda = torch.sum(all_lambda * type_mask, dim=2)

    # event log-likelihood
    event_ll = compute_event(type_lambda, non_pad_mask)
    event_ll = torch.sum(event_ll, dim=-1)

    # non-event log-likelihood, either numerical integration or MC integration
    # non_event_ll = compute_integral_biased(type_lambda, time, non_pad_mask)
    non_event_ll = compute_integral_unbiased(model, data, time, non_pad_mask, type_mask)
    non_event_ll = torch.sum(non_event_ll, dim=-1)

    return event_ll, non_event_ll


def causal_nll(model, history, times, types, samples=32):
    """One loss per transition. history ends one event before the targets."""
    valid = types[:, 1:].ne(PAD)
    dt = (times[:, 1:] - times[:, :-1]).masked_fill(~valid, 0.)
    slope = model.alpha * dt / (times[:, :-1] + 1)
    logits = model.linear(history)
    target_idx = (types[:, 1:] - 1).clamp_min(0)
    target = logits.gather(-1, target_idx.unsqueeze(-1)).squeeze(-1)
    rate = softplus(target + slope, model.beta)
    # Fixed midpoints give all candidate memories the same integration nodes.
    grid = (torch.arange(samples, device=dt.device, dtype=dt.dtype) + .5) / samples
    offset = slope.unsqueeze(-1) * grid
    rates = softplus(logits.unsqueeze(2) + offset.unsqueeze(-1), model.beta)
    loss = dt * rates.sum(-1).mean(-1) - rate.clamp_min(1e-9).log()
    return loss.masked_fill(~valid, 0.)


def calibrate_memory(model, windows, rank, slots=0, causal=False):
    """Fit the last FFN's bases from one NLL gradient per calibration sequence."""
    ffn = model.encoder.layer_stack[-1].pos_ffn
    if not isinstance(ffn.w_2, nn.Linear):
        raise ValueError('Calibrate once on a plain pretrained THP.')
    weight = ffn.w_2.weight
    d, m = weight.shape
    if not 1 <= rank <= min(d, m) or slots < 0:
        raise ValueError('Expected 1 <= rank <= min(d, m) and slots >= 0.')

    model.eval()
    if weight.is_cuda and model.rnn is not None:
        # cuDNN needs training mode for LSTM backward. This LSTM has no dropout.
        model.rnn.rnn.train()
    weight.requires_grad_(True)
    A, B = weight.new_zeros(d, d), weight.new_zeros(m, m)
    for times, _, types in windows:
        # A gradient of the batch sum would introduce cross-window terms.
        for t, k in zip(times, types):
            mask = k.ne(PAD)
            if not mask.any():
                continue
            t = t[mask].unsqueeze(0).to(weight.device)
            k = k[mask].unsqueeze(0).to(weight.device)
            if causal:
                if k.size(1) < 2:
                    continue
                hidden, _ = model(k[:, :-1], t[:, :-1])
                loss = causal_nll(model, hidden, t, k)
            else:
                hidden, _ = model(k, t)
                event, integral = log_likelihood(model, hidden, t, k)
                loss = integral - event
            G, = torch.autograd.grad(loss.sum(), weight)
            A.addmm_(G, G.T)
            B.addmm_(G.T, G)

    if not torch.isfinite(A).all() or not torch.isfinite(B).all() or A.trace() == 0:
        raise ValueError('Calibration needs finite, nonzero window gradients.')
    U = torch.linalg.eigh(A).eigenvectors[:, -rank:].flip(1)
    V = torch.linalg.eigh(B).eigenvectors[:, -rank:].flip(1)
    model.zero_grad(set_to_none=True)
    model.requires_grad_(False)
    ffn.w_2 = WakeSleepProjection(ffn.w_2, U, V, slots).eval()
    return ffn.w_2


def type_loss(prediction, types, loss_func):
    """ Event prediction loss, cross entropy or label smoothing. """

    # convert [1,2,3] based types to [0,1,2]; also convert padding events to -1
    truth = types[:, 1:] - 1
    prediction = prediction[:, :-1, :]

    pred_type = torch.max(prediction, dim=-1)[1]
    correct_num = torch.sum(pred_type == truth)

    # compute cross entropy loss
    if isinstance(loss_func, LabelSmoothingLoss):
        loss = loss_func(prediction, truth)
    else:
        loss = loss_func(prediction.transpose(1, 2), truth)

    loss = torch.sum(loss)
    return loss, correct_num


def time_loss(prediction, event_time, types=None):
    """ Time prediction loss. """

    prediction.squeeze_(-1)

    true = event_time[:, 1:] - event_time[:, :-1]
    prediction = prediction[:, :-1]

    # event time gap prediction
    diff = prediction - true
    if types is not None:
        diff = diff.masked_fill(types[:, 1:].eq(PAD), 0.)
    se = torch.sum(diff * diff)
    return se


class LabelSmoothingLoss(nn.Module):
    """
    With label smoothing,
    KL-divergence between q_{smoothed ground truth prob.}(w)
    and p_{prob. computed by model}(w) is minimized.
    """

    def __init__(self, label_smoothing, tgt_vocab_size, ignore_index=-100):
        assert 0.0 < label_smoothing <= 1.0
        super(LabelSmoothingLoss, self).__init__()

        self.eps = label_smoothing
        self.num_classes = tgt_vocab_size
        self.ignore_index = ignore_index

    def forward(self, output, target):
        """
        output (FloatTensor): (batch_size) x n_classes
        target (LongTensor): batch_size
        """

        non_pad_mask = target.ne(self.ignore_index).float()

        target[target.eq(self.ignore_index)] = 0
        one_hot = F.one_hot(target, num_classes=self.num_classes).float()
        one_hot = one_hot * (1 - self.eps) + (1 - one_hot) * self.eps / self.num_classes

        log_prb = F.log_softmax(output, dim=-1)
        loss = -(one_hot * log_prb).sum(dim=-1)
        loss = loss * non_pad_mask
        return loss
