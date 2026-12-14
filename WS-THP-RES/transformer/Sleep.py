"""Light and deep consolidation in the shared residual space."""
import math
from dataclasses import replace

import torch

import Utils
from transformer.WSRB import WorkingMemory


class LightSleep:
    """Validate a frozen, earlier P on later feedback before promoting it to E."""

    def __init__(self, fraction=0.5, interval=16, *, require_gain=True, max_forgetting=1e-4,
                 validation_size=4, lambda_interf=1., lambda_write=1e-4):
        if not 0 <= fraction <= 1 or not isinstance(interval, int) or interval < 1:
            raise ValueError("Expected a fraction in [0,1] and positive integer interval")
        if not isinstance(validation_size, int) or validation_size < 0:
            raise ValueError("validation_size must be a nonnegative integer")
        if any(not math.isfinite(v) or v < 0 for v in (max_forgetting, lambda_interf, lambda_write)):
            raise ValueError("Forgetting limit and utility penalties must be finite and nonnegative")
        self.validation_size = validation_size
        self.lambda_interf, self.lambda_write = lambda_interf, lambda_write
        self.max_forgetting = max_forgetting
        self.fraction, self.interval, self.require_gain = fraction, interval, require_gain

    def trigger(self, transitions, previous, current):
        if current is None:
            return 'end'
        if previous != current:
            return 'switch'
        if transitions % self.interval == 0:
            return 'periodic'
        return None

    @torch.no_grad()
    def __call__(self, wake, slot, reason='manual', *, row=0, records=None):
        if wake.pending is not None:
            raise RuntimeError("Cannot consolidate an open interval")
        if not 0 <= slot < len(wake.usage):
            raise ValueError("Invalid slot")
        if records is None:
            records = wake.replay[slot]
        if not records:
            return dict(status='empty', slot=slot, reason=reason)
        e = wake.block.E[slot]
        p = wake.working.adapters[row, slot]
        old_e, old_p = e.clone(), p.clone()
        # A short visit can validate a residual from a previous visit. On the
        # first transition of a fresh slot the snapshot is zero, so no write.
        n = len(records)
        held_out = min(self.validation_size, max(1, n // 2))
        start = n - held_out if held_out else 0
        proposal = records[start].p_before if held_out else old_p
        if proposal is None:
            raise ValueError("Held-out validation needs the P snapshot from Wake")
        delta = self.fraction * proposal
        cost = delta.double().square().sum()
        groups = [(i, group) for i, group in enumerate(wake.anchors) if group]
        samples = list(records) + [obs for _, group in groups for obs in group]
        score = wake.prepare_replay(samples, row=row)
        h, logits, baseline_loss = score()
        accepted = False
        try:
            e.add_(delta)
            # Retain all Wake updates made during validation in working memory.
            p.sub_(delta)
            new_h, new_logits, candidate_loss = score()
            # All other E_m + P_m are untouched. Equality here preserves the
            # effective matrix for ANY soft mixture, even when this slot loses.
            # Reduce diagnostics on-device and synchronize once for the decision.
            checks = [torch.isclose(left, right, atol=2e-6, rtol=1e-5).all()
                      for left, right in ((e+p, old_e+old_p), (h, new_h), (logits, new_logits))]
            losses = torch.stack((baseline_loss, candidate_loss)).double()
            scores = losses[:, start:n].mean(dim=1)
            shifts = []
            offset = n
            for _, group in groups:
                window = slice(offset, offset + len(group))
                shifts.append((losses[1, window] - losses[0, window]).mean())
                offset += len(group)
            (equivalent, finite, hidden_err, logit_err, write_cost, before, after,
             *changes) = torch.stack((torch.stack(checks).all(), losses.isfinite().all(),
                                      (new_h-h).abs().max(), (new_logits-logits).abs().max(),
                                      cost, scores[0], scores[1], *shifts)).tolist()
            if not equivalent:
                raise ArithmeticError("Light Sleep changed a routed context")
            if not finite:
                raise FloatingPointError("Nonfinite replay score")
            drift = {i: change for (i, _), change in zip(groups, changes)}
            worst = max([0.] + list(drift.values()))
            interference = max([0.] + [d for i, d in drift.items() if i != slot])
            gain = before - after
            utility = gain - self.lambda_interf * interference - self.lambda_write * write_cost
            if not math.isfinite(utility):
                raise FloatingPointError("Nonfinite admission utility")
            if write_cost == 0:
                decision = 'no_candidate'
            elif worst > self.max_forgetting:
                decision = 'forgetting_limit'
            elif self.require_gain and utility <= 0:
                decision = 'nonpositive_utility'
            else:
                decision = 'accepted'
                accepted = True
        finally:
            if not accepted:
                e.copy_(old_e)
                p.copy_(old_p)
        wake.anchors[slot].extend(replace(obs, p_before=None) for obs in records)
        records.clear()
        return dict(status='written' if accepted else 'rejected', reason=reason, slot=slot,
                    decision=decision, validation_count=held_out, construction_count=n-held_out,
                    local_gain=gain, interference=interference, write_cost=write_cost,
                    lambda_interf=self.lambda_interf, lambda_write=self.lambda_write,
                    utility=utility, require_gain=self.require_gain,
                    fraction=self.fraction, max_hidden_error=hidden_err,
                    max_logit_error=logit_err,
                    checked_contexts=len(samples), anchor_nll_delta=drift, max_forgetting=worst,
                    episodic_nll_before=before, candidate_nll=after,
                    episodic_nll_after=after if accepted else before)


class DeepSleep:
    """Weighted recentering of every slot, including fallback and unused keys."""

    def __init__(self, rate=0.5):
        if not 0 <= rate <= 1:
            raise ValueError("Expected rate in [0,1]")
        self.rate = rate

    @staticmethod
    @torch.no_grad()
    def evaluate(wake, times, marks, batch=None):
        """Replay complete observed streams, rebuilding LSTM state for each mode."""
        model = wake.model
        times = torch.as_tensor(times, device=wake.block.S.device, dtype=wake.block.S.dtype)
        marks = torch.as_tensor(marks, device=times.device, dtype=torch.long)
        if times.ndim == 1:
            times, marks = times[None], marks[None]
        if marks.ndim != 2 or marks.shape != times.shape or not marks[:, 1:].ne(0).any():
            raise ValueError("Replay needs matching sequences with a valid transition")
        valid = marks[:, 1:].ne(0)
        # Replay the same fixed P snapshot on each side. Never score this as online NLL.
        if batch is None:
            snapshot = WorkingMemory(wake.block, len(marks))
            snapshot.adapters.copy_(wake.working.adapters)

        def run(semantic):
            if batch is None:
                hidden, _ = model(marks, times, semantic_only=semantic,
                                  working=None if semantic else snapshot)
            else:
                hidden = batch.replay_hidden(wake, semantic)
            losses = Utils.causal_nll(model, hidden[:, :-1], times, marks, wake.samples)
            return model.linear(hidden[:, :-1])[valid], losses[valid].mean().item()
        logits, full = run(False)
        _, semantic = run(True)
        return logits, full, semantic

    @torch.no_grad()
    def __call__(self, wake, replay=None):
        if wake.pending is not None:
            raise RuntimeError("Finish the interval before Deep Sleep")
        b = wake.block
        counts = wake.usage.to(b.S)
        if counts.sum() == 0:
            return dict(status='empty')
        weights = counts / counts.sum()
        shared = torch.einsum('m,mdr->dr', weights, b.E)
        shift = self.rate * shared
        s, e = b.S.clone(), b.E.clone()
        report = dict(status='consolidated', rate=self.rate, shared_norm=shared.norm().item(),
                      weights=weights.cpu().tolist())
        if replay is not None:
            logits, full, semantic = self.evaluate(wake, *replay)
        try:
            b.S.add_(shift)
            b.E.sub_(shift)
            # S + E_m is unchanged for every m, so every normalized mixture is preserved.
            diff = (s + e) - (b.S + b.E)
            report['max_matrix_error'] = diff.abs().max().item()
            if not torch.allclose(s + e, b.S + b.E, atol=2e-6, rtol=1e-5):
                raise ArithmeticError("Deep Sleep violated the residual identity")
            if replay is not None:
                after_logits, after_full, after_semantic = self.evaluate(wake, *replay)
                if not torch.allclose(logits, after_logits, atol=3e-6, rtol=1e-5):
                    raise ArithmeticError("Deep Sleep changed replay predictions")
                report.update(max_logit_error=(logits-after_logits).abs().max().item(),
                              full_nll_before=full, full_nll_after=after_full,
                              semantic_nll_before=semantic, semantic_nll_after=after_semantic,
                              semantic_gain=semantic-after_semantic)
        except Exception:
            b.S.copy_(s)
            b.E.copy_(e)
            raise
        return report
