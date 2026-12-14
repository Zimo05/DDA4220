"""Batch causal windows across streams. Only working memory recurs in time."""
from collections import Counter

import torch
import torch.nn.functional as F

from Utils import causal_nll
from preprocess.Dataset import EventData, collate_fn
from transformer.Models import ProjectionFeatures
from transformer.Sleep import admit_batch


def batches(wake, streams, batch_size):
    """Preserve file order, including the last partial batch."""
    for start in range(0, len(streams), batch_size):
        data = EventData(streams[start:start + batch_size])
        times, _, marks = collate_fn(data)
        times, marks = times.to(wake.keys), marks.to(wake.keys.device)
        yield times, marks, _features(wake, times, marks)


@torch.no_grad()
def _features(wake, times, marks):
    """Keep the exact bounded attention history, never a full-sequence prefix."""
    def windows(x):
        # Left padding aligns the last observed event at the end of each window.
        return F.pad(x[:, :-1], (wake.window - 1, 0)).unfold(1, wake.window, 1)

    valid = marks[:, 1:].ne(0)
    t, k = windows(times)[valid], windows(marks)[valid]
    # Limit activation memory when evaluating many overlapping windows.
    parts = [wake.model.encode_before_projection(ki, ti, last_only=True)
             for ti, ki in zip(t.split(256), k.split(256))]
    features = ProjectionFeatures(*(torch.cat(items) for items in zip(*parts)))
    present = k.ne(0)
    gaps = t.diff(dim=1) * present[:, :-1]
    n = present[:, :-1].sum(1).clamp_min(1)
    mean = gaps.sum(1) / n
    std = (((gaps - mean[:, None]).square() * present[:, :-1]).sum(1) / n).sqrt()
    freq = F.one_hot(k, wake.model.num_types + 1)[:, :, 1:].sum(1) / present.sum(1, keepdim=True)
    base_hidden = wake.model.apply_memory(features)[:, 0]
    context = torch.cat([base_hidden, mean[:, None], std[:, None], freq], -1)
    return valid, features, context


@torch.no_grad()
def frozen_hidden(wake, features, context):
    """Apply persistent memory to causal windows with zero working memory."""
    zero = wake.memory.C_wm.new_zeros(len(context), *wake.memory.C_wm.shape)
    _, offset, _, retrieved = wake.read_batch(context, zero, wake.parents.tolist())
    return wake.model.apply_memory(features, wake.memory.C_sem + offset + retrieved)


@torch.no_grad()
def score_batch(wake, t, k, cached):
    """Score all valid windows together, without transient state or writes."""
    valid, features, context = cached
    h = frozen_hidden(wake, features, context)
    times, marks = t.unfold(1, 2, 1)[valid], k.unfold(1, 2, 1)[valid]
    loss = causal_nll(wake.model, h, times, marks)
    error = wake.model.time_predictor.linear(h)[:, 0, 0] - times.diff(dim=1)[:, 0]
    correct = wake.model.type_predictor.linear(h)[:, 0].argmax(-1).eq(marks[:, 1] - 1)
    return torch.stack([loss.sum(), error.abs().sum(), error.square().sum(),
                        correct.sum(), valid.sum()]).double()


@torch.enable_grad()
def _candidates(wake, features, times, marks, working, offset):
    """Four independent inner SGD steps, sharing frozen support features."""
    core = working.detach()
    for _ in range(4):
        core.requires_grad_()
        h = wake.model.apply_memory(features, wake.memory.C_sem + offset + core)
        loss = causal_nll(wake.model, h, times, marks).mean(-1) + .01 * core.square().sum((-2, -1))
        grad, = torch.autograd.grad(loss.sum(), core)
        core = core.detach() - wake.lr * grad
    return core


def _proposals(wake, state, context):
    """Fit proposals from their own observed windows and score held-out feedback."""
    w, v = wake.window, wake.validation
    steps = torch.arange(1, len(state.pending)+1, device=state.k.device) * w
    rows, cols = (steps[None] + v <= state.steps[:, None]).nonzero(as_tuple=True)
    if not len(rows):
        return Counter()
    end = steps[cols]
    working, ema = (torch.stack(values, 1)[rows, cols] for values in zip(*state.pending))
    q, offset, _, retrieved = wake.read_batch(context[rows, end], ema, state.parents)

    # The original verification context starts at end-w, including only past
    # keys at every position. Extra positions are masked by causal attention.
    idx = end[:, None] + torch.arange(-w, 2*v+1, device=end.device)
    idx = idx.clamp_max(state.k.size(1)-1)
    times, marks = state.t[rows[:, None], idx], state.k[rows[:, None], idx]
    features = wake.model.encode_before_projection(marks[:, :-1], times[:, :-1])
    support = ProjectionFeatures(*(x[:, :w] for x in features))
    core = _candidates(wake, support, times[:, :w+1], marks[:, :w+1], working, offset)
    coherence = F.cosine_similarity(core.flatten(1), -ema.flatten(1), dim=1)

    # The bank is immutable through Wake. Only novelty, merge eligibility and
    # eviction must be rechecked against the live bank at each ordered commit.
    feedback = ProjectionFeatures(*(x[:, w:] for x in features))
    def losses(c):
        h = wake.model.apply_memory(feedback, wake.memory.C_sem + offset + c)
        return causal_nll(wake.model, h, times[:, w:], marks[:, w:])
    candidate = losses(core)
    semantic, read = losses(torch.zeros_like(core)), losses(retrieved)
    gains = {}
    for age in (v, 2*v):
        ref = candidate[:, :age].mean(1)
        gains[age] = (semantic[:, :age].mean(1) - ref, read[:, :age].mean(1) - ref)
    return admit_batch(wake, state, rows, end, core, q, coherence, gains)


@torch.no_grad()
def train_batch(wake, t, k, cached):
    """Each timestep updates all active rows against a common memory snapshot."""
    valid, features, context = cached
    def unpack(x):
        padded = x.new_zeros(*valid.shape, *x.shape[1:])
        padded[valid] = x
        return padded
    features = ProjectionFeatures(*(unpack(x) for x in features))
    context = unpack(context)
    state = wake.new_batch(t, k)
    losses, winners = [], []
    for i in range(valid.size(1)):
        step = ProjectionFeatures(*(x[:, i] for x in features))
        loss, winner = wake.step_batch(state, i, step, context[:, i])
        losses.append(loss)
        winners.append(winner)

    loss = torch.stack(losses, 1)
    if not (loss.isfinite().all() & state.C_wm.isfinite().all() & state.grad_ema.isfinite().all()):
        raise ValueError('Non-finite batched Wake update')
    winner = torch.stack(winners, 1)[valid]
    stamps = wake.clock + torch.arange(1, len(winner)+1, device=t.device)
    last = F.pad(wake.last, (1, 0))  # discard the null slot below
    last.scatter_reduce_(0, winner, stamps, reduce='amax')
    wake.last.copy_(last[1:])
    wake.clock.add_(len(winner))
    actions = _proposals(wake, state, context) if state.pending else Counter()
    return loss.double().sum(), len(winner), actions
