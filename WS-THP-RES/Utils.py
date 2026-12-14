import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer.Constants import PAD


def softplus(x, beta):
    beta = beta.clamp_min(1e-6)
    return F.softplus(beta * x) / beta


def interval_terms(model, logits, start, end, mark, samples=32):
    """Condition on the start event. Integrate ALL marks over (start, end]."""
    if samples < 1:
        raise ValueError("samples must be positive")
    valid = mark.ne(PAD)
    dt = (end - start).masked_fill(~valid, 0.)
    slope = model.alpha * dt / (start + 1)
    index = (mark - 1).clamp_min(0).unsqueeze(-1)
    target = logits.gather(-1, index).squeeze(-1)
    rate = softplus(target + slope, model.beta)
    grid = (torch.arange(samples, device=dt.device, dtype=dt.dtype) + .5) / samples
    offset = slope.unsqueeze(-1) * grid
    rates = softplus(logits.unsqueeze(-2) + offset.unsqueeze(-1), model.beta)
    integral = dt * rates.sum(-1).mean(-1)
    return rate.clamp_min(1e-9).log().masked_fill(~valid, 0.), integral.masked_fill(~valid, 0.)


def log_likelihood(model, data, time, types, samples=32):
    """Per-stream log event term and compensator, conditional on event 1."""
    event, integral = interval_terms(model, model.linear(data[:, :-1]),
                                     time[:, :-1], time[:, 1:], types[:, 1:], samples)
    return event.sum(-1), integral.sum(-1)


def causal_nll(model, history, times, types, samples=32):
    """One loss per transition. Pass h[:, :-1] as history."""
    event, integral = interval_terms(model, model.linear(history), times[:, :-1],
                                     times[:, 1:], types[:, 1:], samples)
    return integral - event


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

    prediction = prediction.squeeze(-1)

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
