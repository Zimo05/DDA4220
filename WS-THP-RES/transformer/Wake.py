"""Prequential WS-THP. A shared persistent bank with stream-local working memory."""
import math
from collections import deque
from dataclasses import dataclass

import torch
import torch.nn.functional as F

import Utils
from transformer.WSRB import WakeSleepResidualBlock, WorkingMemory


@dataclass
class Context:
    start: torch.Tensor
    x: torch.Tensor
    base: torch.Tensor
    v: torch.Tensor
    weights: torch.Tensor
    slot: int
    recurrent: tuple | None


@dataclass
class Observation:
    context: Context
    end: torch.Tensor
    mark: torch.Tensor
    # The issued prediction owns a separate clone, untouched by subsequent updates.
    p_before: torch.Tensor | None = None


class WakeController:
    """Freeze the supplied model in place. Only P receives Wake gradients."""

    def __init__(self, model, *, lr=0.01, decay=0.95, gamma=1., bias=0.,
                 clip=1., l2=1e-4, samples=32, sleep=None, replay_size=16):
        block = model.encoder.layer_stack[-1].pos_ffn
        if not isinstance(block, WakeSleepResidualBlock):
            raise ValueError("Wake requires a WS-THP checkpoint")
        if not all(map(math.isfinite, (lr, decay, gamma, bias, clip, l2))):
            raise ValueError("Wake hyperparameters must be finite")
        if not 0 <= decay < 1 or min(lr, gamma, l2) < 0 or clip <= 0 or min(samples, replay_size) < 1:
            raise ValueError("Invalid Wake hyperparameters")
        self.model = model.eval().requires_grad_(False)
        self.model.zero_grad(set_to_none=True)
        self.block = block
        self.lr, self.decay, self.gamma, self.bias = lr, decay, gamma, bias
        self.clip, self.l2, self.samples = clip, l2, samples
        self.sleep, self.replay_size = sleep, replay_size
        self.usage = block.counts.clone()  # Wake never mutates the bank, including its counters.
        # Bounded past contexts for admission after P is reset. No gradients or KV history.
        self.anchors = [deque(maxlen=replay_size) for _ in range(len(self.usage))]
        self.reset_stream()

    def reset_stream(self, batch_size=1):
        """Discard transient state. Keep the bank, counts and admission anchors."""
        self.working = WorkingMemory(self.block, batch_size)
        self.cache = [None] * len(self.model.encoder.layer_stack)
        self.recurrent = self.ema = self.pending = None
        self.mean, self.variance = None, 1.
        self.replay = [deque(maxlen=self.replay_size) for _ in range(len(self.usage))]
        self.transitions = 0
        self.closed = False
        self.last_time = 0.

    @torch.no_grad()
    def _context(self, time, mark):
        enc = self.model.encoder
        x = enc.event_emb(mark.view(1, 1))
        valid = mark.new_ones((1, 1), dtype=torch.bool)
        temporal = enc.temporal_enc(time.view(1, 1), valid.unsqueeze(-1))
        for i, layer in enumerate(enc.layer_stack):
            x, self.cache[i] = layer.slf_attn.step(x + temporal, self.cache[i])
            if i < len(self.cache) - 1:
                x = layer.pos_ffn(x)
        query, self.ema = self.block.context_query(x, valid, self.ema)
        weights, active = self.block.retrieve(query, valid)
        base, v = self.block.features(x)
        return Context(time, x, base, v, weights, active.item(), self.recurrent)

    def _readout(self, x, base, v, weights, recurrent, work=0.):
        """Independent contexts share the same bank but not their recurrent states."""
        b = self.block
        sem = base + F.linear(v, b.S)
        hidden = b.finish(x, sem, b.episodic(v, weights), work)
        return self._output(hidden, recurrent)

    def _output(self, hidden, recurrent):
        h = hidden.reshape(-1, 1, hidden.size(-1))
        state = None
        if self.model.rnn is not None:
            # cuDNN does not support backward through an eval-mode LSTM.
            with torch.backends.cudnn.flags(enabled=False):
                h, state = self.model.rnn.rnn(h, recurrent)
            h = self.model.rnn.projection(h)
            state = tuple(t.detach() for t in state)
        return h[:, 0], state

    def project(self, ctx, p=None):
        """Use the entire P bank with a differentiable winner, or exclude P when None."""
        work = 0. if p is None else self.working.read(
            ctx.weights, ctx.v, override=(ctx.slot, p))
        h, state = self._readout(ctx.x, ctx.base, ctx.v, ctx.weights, ctx.recurrent, work)
        return h[0], state

    @torch.no_grad()
    def prepare_replay(self, observations, *, row=0):
        """Pack fixed contexts once for the before/after checks of one E write."""
        contexts = [o.context for o in observations]
        x, base, v, weights = (torch.cat([getattr(c, key) for c in contexts], dim=1)
                               for key in ('x', 'base', 'v', 'weights'))
        recurrent = None
        if self.model.rnn is not None:
            zero = x.new_zeros(1, 1, self.model.rnn.rnn.hidden_size)
            recurrent = tuple(torch.cat([zero if c.recurrent is None else c.recurrent[i]
                                         for c in contexts], dim=1) for i in (0, 1))
        start = torch.stack([c.start for c in contexts])
        end = torch.stack([o.end for o in observations])
        mark = torch.stack([o.mark for o in observations])
        sem = base + F.linear(v, self.block.S)

        @torch.no_grad()
        def score():
            work = self.working.read(weights, v, row=row)
            epi = self.block.episodic(v, weights)
            full, _ = self._output(self.block.finish(x, sem, epi, work), recurrent)
            persistent, _ = self._output(self.block.finish(x, sem, epi), recurrent)
            event, integral = Utils.interval_terms(
                self.model, self.model.linear(persistent), start, end, mark, self.samples)
            return full, self.model.linear(full), integral - event
        return score

    def replay_scores(self, observations, *, row=0):
        """Check full outputs and P-free NLL at identical, already observed contexts."""
        return self.prepare_replay(observations, row=row)()

    @torch.enable_grad()
    def _predict(self, ctx):
        p = self.working.adapters[0, ctx.slot].detach().clone().requires_grad_()
        h, self.recurrent = self.project(ctx, p)
        logits = self.model.linear(h)
        self.pending = (ctx, p, logits, self.model.type_predictor.linear(h).detach(),
                        self.model.time_predictor.linear(h).detach().squeeze(-1))

    def predict(self):
        """Read the issued forecast without seeing a new timestamp or mark."""
        if self.pending is None:
            raise RuntimeError("No open interval. Seed the stream with step(time, mark).")
        ctx, _, logits, types, gap = self.pending
        return dict(start=ctx.start.item(), slot=ctx.slot, weights=ctx.weights[0, 0].clone(),
                    logits=logits.detach().clone(), type_logits=types.clone(), gap=gap.item())

    def interval_nll(self, logits, obs):
        event, integral = Utils.interval_terms(self.model, logits, obs.context.start,
                                               obs.end, obs.mark, self.samples)
        return integral - event

    @torch.enable_grad()
    def _observe(self, end, mark):
        ctx, p, logits, types, gap = self.pending
        obs = Observation(ctx, end, mark, p.detach())
        nll = self.interval_nll(logits, obs)
        # Keep gating and clipping on-device. Transfer the scalar diagnostics
        # together before committing the update, including the finite check.
        score = nll.detach()
        surprise = (torch.zeros_like(score) if self.mean is None else
                    (score.double() - self.mean) / (math.sqrt(self.variance) + 1e-6))
        gate = torch.sigmoid((self.gamma * surprise + self.bias).to(p))
        loss = nll + 0.5 * self.l2 * p.square().sum()
        grad, = torch.autograd.grad(loss, p)
        norm = grad.norm()
        scale = (self.clip / norm.clamp_min(1e-12)).clamp_max(1.)
        updated = p.detach() - self.lr * gate * scale * grad
        (value, objective, z, gate_value, grad_norm, update_norm, start, predicted_gap,
         predicted_type, finite) = torch.stack((
            score, loss.detach(), surprise, gate, norm, (updated-p.detach()).norm(),
            ctx.start, gap, types.argmax(), updated.isfinite().all())).tolist()
        if not math.isfinite(value) or not math.isfinite(grad_norm) or not finite:
            raise FloatingPointError("Nonfinite Wake transition. No write committed.")
        result = dict(start=start, slot=ctx.slot, weights=ctx.weights[0, 0].clone(),
                      logits=logits.detach().clone(), type_logits=types.clone(), gap=predicted_gap,
                      predicted_mark=int(predicted_type)+1, nll=value, loss=objective,
                      surprise=z, gate=gate_value, grad_norm=grad_norm, update_norm=update_norm,
                      light=None)
        delta = 0. if self.mean is None else value - self.mean
        self.working.adapters[0, ctx.slot].copy_(updated)
        self.usage[ctx.slot] += 1
        self.replay[ctx.slot].append(obs)
        if self.mean is None:
            self.mean = value
        else:
            self.mean += (1 - self.decay) * delta
            self.variance = self.decay * (self.variance + (1 - self.decay) * delta ** 2)
        self.transitions += 1
        self.pending = None
        return result

    def step(self, time, mark, *, end=False):
        """Consume a single event (1-based mark). Return the previous forecast and its score."""
        if self.closed:
            raise RuntimeError("Call reset_stream() before starting another sequence")
        if self.model.training or torch.is_inference_mode_enabled():
            raise RuntimeError("Wake needs eval() with autograd available")
        t, k = float(time), int(mark)
        if not math.isfinite(t) or t < 0 or k != float(mark) or not 1 <= k <= self.model.num_types:
            raise ValueError("Expected finite nonnegative time and a 1-based event mark")
        if t < self.last_time or t > torch.finfo(self.block.S.dtype).max:
            raise ValueError("Invalid or decreasing event time")
        timestamp = t
        t = self.block.S.new_tensor(t)
        k = self.block.counts.new_tensor(k)
        result = self._observe(t, k) if self.pending is not None else None
        self.last_time = timestamp
        ctx = None if end else self._context(t, k)
        if result is not None and self.sleep is not None:
            slot = result['slot']
            reason = self.sleep.trigger(self.transitions, slot, None if end else ctx.slot)
            if reason:
                result['light'] = self.sleep(self, slot, reason)
        if end:
            self.closed = True
        else:
            self._predict(ctx)
        return result

    def end_stream(self):
        """Close a stream with no further observation. Drop the unscored prediction."""
        if self.closed:
            return None
        slot = self.pending[0].slot if self.pending is not None else None
        self.pending = None
        self.closed = True
        if slot is not None and self.sleep is not None and self.replay[slot]:
            return self.sleep(self, slot, 'end')
        return None
