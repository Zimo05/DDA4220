"""Batched continual Wake for RES. Attention and routing never depend on S, E or P."""
from collections import deque
from dataclasses import dataclass

import torch
import torch.nn.functional as F

import Utils
from transformer.Wake import Context, Observation


@dataclass
class FrozenBatch:
    times: torch.Tensor
    marks: torch.Tensor
    x: torch.Tensor
    base: torch.Tensor
    v: torch.Tensor
    weights: torch.Tensor
    active: torch.Tensor
    schedule: list

    def observations(self, row, slot, start, stop, snapshots):
        """Materialize only a bounded, already observed visit for Light Sleep."""
        records = []
        for i in range(start, stop):
            features = (a[row:row+1, i:i+1] for a in (self.x, self.base, self.v, self.weights))
            ctx = Context(self.times[row, i], *features, slot, None)
            records.append(Observation(ctx, self.times[row, i+1], self.marks[row, i+1],
                                       snapshots[i-stop][row]))
        return records

    def replay_hidden(self, wake, semantic):
        """Reuse the causal features for both sides of the Deep Sleep check."""
        b = wake.block
        sem = self.base + F.linear(self.v, b.S)
        if semantic:
            return b.finish(self.x, sem)
        return b.finish(self.x, sem, b.episodic(self.v, self.weights),
                        wake.working.read(self.weights, self.v))


@torch.no_grad()
def prepare_batch(wake, times, marks):
    """Cache one ordered group of right-padded streams across passes of this task."""
    if wake.model.training or wake.model.rnn is not None:
        raise RuntimeError("Batched CL requires the eval-mode RES encoder without LSTM")
    times = times.to(wake.block.S)
    marks = marks.to(device=times.device, dtype=torch.long)
    if marks.ndim != 2 or marks.shape != times.shape or marks.size(1) < 2:
        raise ValueError("Expected matching [B,T] times and marks with T >= 2")
    valid = marks.ne(0)
    if ((~valid[:, :-1] & valid[:, 1:]).any() or not valid[:, :2].all()
            or (marks < 0).any() or (marks > wake.model.num_types).any()
            or not times.isfinite().all() or (times < 0).any()
            or (times.diff(dim=1).lt(0) & valid[:, 1:]).any()):
        raise ValueError("Expected ordered events with 1-based marks and right padding")
    x = wake.model.encoder.frozen_context(marks, times)
    base, v = wake.block.features(x)
    query, _ = wake.block.context_query(x, valid)
    weights, active = wake.block.retrieve(query, valid)
    # A real last event has no target either. The last column is an end sentinel.
    active[:, :-1].masked_fill_(~valid[:, 1:], -1)
    active[:, -1] = -1
    schedule = [[] for _ in range(marks.size(1)-1)]
    if wake.sleep is not None:
        # Copy routing decisions once. No device synchronization per stream/event.
        for row, slots in enumerate(active.tolist()):
            start = 0
            for i, (slot, nxt) in enumerate(zip(slots, slots[1:])):
                if slot < 0:
                    break
                reason = wake.sleep.trigger(i+1, slot, None if nxt < 0 else nxt)
                if reason:
                    first = max(start, i+1-wake.replay_size)
                    schedule[i].append((row, slot, reason, first))
                    start = i+1
    return FrozenBatch(times, marks, x, base, v, weights, active, schedule)


@torch.enable_grad()
def _transition(wake, batch, i, rows):
    """One forecast per live row. Only the row's winning P is differentiable."""
    slots = batch.active[:, i]
    valid = slots.ge(0)
    p = wake.working.adapters[rows, slots.clamp_min(0)].detach().requires_grad_()
    x, base, v, weights = (a[:, i:i+1] for a in (batch.x, batch.base, batch.v, batch.weights))
    work = wake.working.read(weights, v, override=(slots, p))
    hidden, _ = wake._readout(x, base, v, weights, None, work)
    logits = wake.model.linear(hidden)
    event, integral = Utils.interval_terms(wake.model, logits, batch.times[:, i],
                                           batch.times[:, i+1], batch.marks[:, i+1], wake.samples)
    nll = integral - event
    reg = .5 * wake.l2 * p.flatten(1).square().sum(-1)
    loss = (nll + reg).masked_fill(~valid, 0.)
    grad, = torch.autograd.grad(loss.sum(), p)

    score = nll.detach().double()
    first = wake.transitions.eq(0)
    delta = torch.where(first, 0., score - wake.mean)
    surprise = delta / (wake.variance.sqrt() + 1e-6)
    gate = torch.sigmoid((wake.gamma * surprise + wake.bias).to(p))
    norm = grad.flatten(1).norm(dim=-1)
    scale = (wake.clip / norm.clamp_min(1e-12)).clamp_max(1.)
    updated = p.detach() - (wake.lr * gate * scale)[:, None, None] * grad
    finite = score.isfinite() & norm.isfinite() & updated.flatten(1).isfinite().all(-1)
    if not (finite | ~valid).all():
        raise FloatingPointError("Nonfinite Wake transition. No write committed.")
    wake.working.write(slots, updated)
    mean = torch.where(first, score, wake.mean + (1 - wake.decay) * delta)
    variance = wake.decay * (wake.variance + (1 - wake.decay) * delta.square())
    wake.mean = torch.where(valid, mean, wake.mean)
    wake.variance = torch.where(valid & ~first, variance, wake.variance)
    wake.transitions += valid
    return score, p.detach()


def run_batch(wake, batch, deep=None):
    """Parallel forecasts, then ordered admission of this step's observed feedback."""
    if wake.pending is not None or wake.model.training or torch.is_inference_mode_enabled():
        raise RuntimeError("Batched Wake requires closed intervals and eval mode with autograd")
    size = batch.marks.size(0)
    rows = torch.arange(size, device=batch.marks.device)
    wake.reset_stream(batch_size=size)
    wake.mean = batch.times.new_zeros(size, dtype=torch.float64)
    wake.variance = torch.ones_like(wake.mean)
    wake.transitions = torch.zeros_like(rows)
    total = torch.zeros_like(wake.mean)
    snapshots = deque(maxlen=wake.replay_size)
    writes = rejections = 0
    for i, triggers in enumerate(batch.schedule):
        scores, before = _transition(wake, batch, i, rows)
        total += scores
        snapshots.append(before)
        # Shared E and replay are committed in file order, visible from step i+1.
        for row, slot, reason, first in triggers:
            records = batch.observations(row, slot, first, i+1, snapshots)
            result = wake.sleep(wake, slot, reason, row=row, records=records)
            writes += result['status'] == 'written'
            rejections += result['status'] == 'rejected'
    wake.closed = True
    slots = batch.active
    wake.usage.add_(torch.bincount(slots[slots >= 0], minlength=len(wake.usage)))
    if deep is not None:
        deep(wake, replay=(batch.times, batch.marks, batch))
    return dict(nll_sum=total.sum().item(), transitions=wake.transitions.sum().item(),
                light_writes=writes, light_rejections=rejections)
