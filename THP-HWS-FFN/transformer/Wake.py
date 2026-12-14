"""Event-wise Wake updates with independent transient state and one shared bank."""
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from Utils import causal_nll


def entmax15(scores):
    """1.5-entmax along the slot axis, with an always-present null slot."""
    # Threshold is at most one below max(x). Keep masked -inf out of cumsums.
    x = ((scores - scores.amax(-1, keepdim=True)) / 2).clamp_min(-2.)
    z = x.sort(dim=-1, descending=True).values
    n = torch.arange(1, z.size(-1) + 1, device=z.device, dtype=z.dtype)
    mean = z.cumsum(-1) / n
    variance = z.square().cumsum(-1) / n - mean.square()
    delta = 1 / n - variance
    thresholds = mean - delta.clamp_min(0).sqrt()
    size = (z >= thresholds).sum(-1, keepdim=True)
    tau = thresholds.gather(-1, size - 1)
    return (x - tau).relu().square()


@dataclass
class BatchWakeState:
    """Transient tensors only. Never register them as parameters or buffers."""
    t: torch.Tensor            # [B,T]
    k: torch.Tensor            # [B,T], right-padded
    C_wm: torch.Tensor         # [B,r,r]
    grad_ema: torch.Tensor     # [B,r,r]
    mean: torch.Tensor         # [B]
    var: torch.Tensor          # [B]
    steps: torch.Tensor        # [B], excludes padding
    alpha: torch.Tensor        # [B,M], excluding null
    parents: list             # fixed topology for this batch
    pending: list = field(default_factory=list)  # independent rows at window ends


class WakeController(nn.Module):
    """Wrap an already calibrated THP. The controller owns the slot metadata."""

    def __init__(self, model, window=16, validation=4, key_dim=32, lr=.1,
                 retention=(.5, .99), temperature=1., mix=.05, semantic_anchors=()):
        super().__init__()
        if min(window, validation, key_dim, temperature, lr) <= 0 or not 0 <= mix <= 1:
            raise ValueError('Sizes, temperature and lr must be positive, mix must be in [0,1].')
        if not 0 <= retention[0] <= retention[1] <= 1:
            raise ValueError('Expected 0 <= min retention <= max retention <= 1.')
        self.model = model
        self.window, self.validation, self.lr = window, validation, lr
        self.retention, self.temperature, self.mix = retention, temperature, mix
        self.path = f'encoder.layer_stack.{len(model.encoder.layer_stack)-1}.pos_ffn.w_2.'
        m = self.memory
        slots, r, _ = m.C_epi.shape
        features = m.U.size(0) + 2 + model.num_types + r*r
        self.context = nn.Sequential(nn.Linear(features, key_dim), nn.GELU(),
                                     nn.Linear(key_dim, key_dim))
        self.retrieval = nn.Parameter(torch.tensor([4., 1., .1]))
        self.adapt = nn.Linear(4, 2)
        self.write = nn.Linear(5, 4)
        # Explicit initial policies, usable before any controller training.
        with torch.no_grad():
            self.adapt.weight.copy_(torch.tensor([[1., 1., -.1, -.2], [-.5, 0., -.1, 0.]]))
            self.adapt.bias.copy_(torch.tensor([0., 2.]))
            # Rows: create, merge, defer, discard. Columns: abs, marg, novelty, norm, coherence.
            self.write.weight.copy_(torch.tensor([[1., 2., 1., -.01, .2], [1., 1., -1., -.01, .2],
                                                  [0., 0., 0., 0., -.2], [-1., -1., 0., 0., 0.]]))
            self.write.bias.copy_(torch.tensor([-.5, .5, .1, 0.]))
        for name in ('utility', 'count', 'last'):
            self.register_buffer(name, torch.zeros(slots))
        self.register_buffer('keys', torch.zeros(slots, key_dim))
        # Split i creates nodes 2i+1 and 2i+2. Node 0 is the shared semantic root.
        splits = max(0, slots - 1)
        self.register_buffer('parents', torch.full((splits,), -1, dtype=torch.long))
        self.register_buffer('centers', torch.zeros(splits, 2, key_dim))
        self.register_buffer('branches', torch.zeros(splits, 2, r, r))
        self.register_buffer('owner', torch.zeros(slots, dtype=torch.long))
        self.register_buffer('clock', torch.zeros(()))
        self.register_buffer('grad_ema', torch.zeros(r, r))
        self.register_buffer('anchor_t', torch.zeros(slots, validation + 1))
        self.register_buffer('anchor_k', torch.zeros(slots, validation + 1, dtype=torch.long))
        self.semantic_anchors = tuple(semantic_anchors)
        self.to(m.U)
        self.reset_stream()

    @property
    def memory(self):
        return self.model.encoder.layer_stack[-1].pos_ffn.w_2

    def reset_stream(self):
        self.memory.reset_stream()
        self.grad_ema.zero_()
        self.mean, self.var = None, 1.
        self.pending = None
        self.steps = 0
        self.t = self.keys.new_empty(0)
        self.k = self.t.long()

    def _run(self, t, k, core):
        # Functional overrides keep trial cores out of live memory, including during replay.
        m = self.memory
        state = {self.path + 'C_wm': core, self.path + 'C_sem': torch.zeros_like(core),
                 self.path + 'alpha': torch.zeros_like(m.alpha)}
        return torch.func.functional_call(self.model, state, torch.atleast_2d(k, t))

    def route(self, q):
        node = 0
        for i, parent in enumerate(self.parents.tolist()):
            if parent < 0:
                break
            if parent == node:
                node = 2*i + 1 + int((self.centers[i] @ q).argmax())
        return node

    def offset(self, node):
        delta = torch.zeros_like(self.memory.C_sem)
        while node:
            i, side = divmod(node - 1, 2)
            delta = delta + self.branches[i, side]
            node = int(self.parents[i])
        return delta

    def new_batch(self, times, marks):
        if times.ndim != 2 or times.shape != marks.shape or times.size(1) < 2:
            raise ValueError('Expected [batch, time] times and marks')
        b = times.size(0)
        working = self.memory.C_wm.new_zeros(b, *self.memory.C_wm.shape)
        return BatchWakeState(times, marks, working, torch.zeros_like(working),
                              times.new_zeros(b), times.new_ones(b), marks.new_zeros(b),
                              self.keys.new_zeros(b, len(self.count)), self.parents.tolist())

    def route_batch(self, q, parents):
        """Follow splits in creation order, moving only rows at the parent."""
        nodes = self.owner.new_zeros(len(q))
        offset = self.memory.C_sem.new_zeros(len(q), *self.memory.C_sem.shape)
        for i, parent in enumerate(parents):
            if parent < 0:
                break
            here = nodes == parent
            side = (q @ self.centers[i].T).argmax(-1)
            offset = offset + self.branches[i, side] * here[:, None, None]
            nodes = torch.where(here, 2*i+1+side, nodes)
        return nodes, offset

    def retrieve_batch(self, q, nodes, mask=None):
        used = (self.count > 0) & (self.owner == nodes[:, None])
        if mask is not None:
            used = used & mask
        a, b, c = self.retrieval.unbind()
        scores = a * (q @ self.keys.T) + b * self.utility + c * self.count.log1p()
        # Null stays available even when a leaf has no occupied slots.
        scores = F.pad(scores.masked_fill(~used, -torch.inf), (1, 0)) / self.temperature
        return torch.lerp(entmax15(scores), scores.softmax(-1), self.mix)

    def read_batch(self, context, ema, parents):
        q = F.normalize(self.context(torch.cat([context, ema.flatten(1)], -1)), dim=-1)
        nodes, offset = self.route_batch(q, parents)
        weights = self.retrieve_batch(q, nodes)
        retrieved = torch.einsum('bm,mij->bij', weights[:, 1:], self.memory.C_epi)
        return q, offset, weights, retrieved

    @torch.no_grad()
    def step_batch(self, state, i, features, context):
        """One synchronous event step. No updates to persistent memory here."""
        active = state.k[:, i+1].ne(0)
        _, offset, weights, retrieved = self.read_batch(context, state.grad_ema, state.parents)
        with torch.enable_grad():
            working = state.C_wm.detach().requires_grad_(True)
            core = self.memory.C_sem + offset + retrieved + working
            hidden = self.model.apply_memory(features, core)
            loss = causal_nll(self.model, hidden, state.t[:, i:i+2], state.k[:, i:i+2])
            loss = loss.squeeze(1).masked_fill(~active, 0.)
            grad, = torch.autograd.grad(loss.sum(), working)
        loss = loss.detach()
        mean = torch.where(state.steps == 0, loss, state.mean)
        updated, _, _, mean, var = self.transition(state.C_wm, loss, grad, weights, mean, state.var)
        keep = active[:, None, None]
        state.C_wm = torch.where(keep, updated, state.C_wm)
        state.grad_ema = torch.where(keep, torch.lerp(state.grad_ema, grad, .1), state.grad_ema)
        state.mean = torch.where(active, mean, state.mean)
        state.var = torch.where(active, var, state.var)
        state.alpha = torch.where(active[:, None], weights[:, 1:], state.alpha)
        state.steps += active.long()
        if (i+1) % self.window == 0 and i+1+self.validation < state.k.size(1):
            # State updates replace tensors, so these snapshots never alias future steps.
            state.pending.append((state.C_wm, state.grad_ema))
        return loss, weights.argmax(1)

    def query(self, t, k, ema=None, *, base_hidden=None):
        with torch.no_grad():
            h = (self._run(t, k, torch.zeros_like(self.memory.C_wm))[0][0, -1]
                 if base_hidden is None else base_hidden)
            gaps = t.diff() if len(t) > 1 else t.new_zeros(1)
            freq = F.one_hot(k - 1, self.model.num_types).to(t).mean(0)
            stats = torch.stack([gaps.mean(), gaps.std(unbiased=False)])
            features = torch.cat([h, stats, freq, (self.grad_ema if ema is None else ema).flatten()])
        return F.normalize(self.context(features), dim=0)

    def retrieve(self, q, node=None, mask=None):
        node = self.route(q) if node is None else node
        used = (self.count > 0) & (self.owner == node)
        if mask is not None:
            used = used & mask
        features = torch.stack([self.keys[used] @ q, self.utility[used], self.count[used].log1p()], 1)
        scores = features @ self.retrieval
        scores = torch.cat([q.new_zeros(1), scores]) / self.temperature
        p = torch.lerp(entmax15(scores), scores.softmax(0), self.mix)
        weights = torch.zeros_like(self.count)
        weights[used] = p[1:]
        return torch.cat([p[:1], weights])

    def predict(self):
        """Predict the next event using the currently observed prefix only."""
        if not len(self.t):
            raise ValueError('Observe an initial event before predicting.')
        return self._predict(self.t, self.k, self.memory.C_wm, self.grad_ema)

    def _predict(self, t, k, working, ema):
        t, k = t[-self.window:], k[-self.window:]
        features = None
        if not self.model.training and self.model.rnn is None:
            features = self.model.encode_before_projection(k[None], t[None], last_only=True)
        base = self.model.apply_memory(features)[0, -1] if features is not None else None
        q = self.query(t, k, ema, base_hidden=base)
        node = self.route(q)
        weights = self.retrieve(q, node)
        m = self.memory
        retrieved = torch.einsum('i,ijk->jk', weights[1:], m.C_epi)
        core = m.C_sem + self.offset(node) + retrieved + working
        if features is None:
            h, (logits, gap) = self._run(t, k, core)
        else:
            h = self.model.apply_memory(features, core)
            logits = self.model.type_predictor(h, features.mask)
            gap = self.model.time_predictor(h, features.mask)
        return h[:, -1:], logits[0, -1], gap[0, -1, 0], q, weights, retrieved

    def transition(self, working, loss, grad, weights, mean, var):
        """Functional inner update. Keep the gate-to-future-loss path differentiable."""
        delta = loss - mean if mean is not None else torch.zeros_like(loss)
        surprise = delta / (var ** .5 + 1e-6)
        mean = loss if mean is None else mean + .1 * delta
        var = .9 * (var + .1 * delta.square())
        entropy = -(weights * weights.clamp_min(1e-9).log()).sum(-1)
        norm = grad.norm(dim=(-2, -1))
        x = torch.stack([surprise, norm.log1p(), working.norm(dim=(-2, -1)), entropy], -1)
        gate, keep = self.adapt(x).sigmoid().unbind(-1)
        low, high = self.retention
        rho = low + (high - low) * keep
        updated = (rho[..., None, None] * working
                   - self.lr * gate[..., None, None] * grad / norm.clamp_min(1)[..., None, None])
        return updated, gate, rho, mean, var

    @torch.no_grad()
    def _adapt(self, loss, grad, weights):
        m = self.memory
        new, gate, rho, self.mean, self.var = self.transition(
            m.C_wm, loss, grad, weights, self.mean, self.var)
        self.grad_ema.lerp_(grad, .1)
        m.C_wm.copy_(new)
        m.alpha.copy_(weights[1:])
        return gate, rho

    def _loss(self, t, k, residual):
        h, _ = self._run(t[..., :-1], k[..., :-1], self.memory.C_sem + residual)
        return causal_nll(self.model, h, *torch.atleast_2d(t, k)).view_as(t[..., 1:])

    def prepare_replay(self, t, k):
        """Reuse the exact same frozen features for competing memory proposals."""
        if self.model.training or self.model.rnn is not None:
            return lambda residual: self._loss(t, k, residual)
        times, marks = torch.atleast_2d(t, k)
        features = self.model.encode_before_projection(marks[:, :-1], times[:, :-1])

        def score(residual):
            h = self.model.apply_memory(features, self.memory.C_sem + residual)
            return causal_nll(self.model, h, times, marks).view_as(t[..., 1:])
        return score

    @torch.enable_grad()
    def candidate(self, t, k, steps=4, penalty=.01, node=0, working=None):
        """Fit against semantic memory alone, initialized from detached WM."""
        core = (self.memory.C_wm if working is None else working).detach().clone()
        offset = self.offset(node)
        replay = self.prepare_replay(t, k)
        for _ in range(steps):
            core.requires_grad_()
            loss = replay(offset + core).mean() + penalty * core.square().sum()
            grad, = torch.autograd.grad(loss, core)
            core = core.detach() - self.lr * grad
        return core

    @torch.no_grad()
    def proposal(self, t, k, working, ema):
        q = self.query(t[1:], k[1:], ema)
        node = self.route(q)
        core = self.candidate(t, k, node=node, working=working)
        retrieved = torch.einsum('i,ijk->jk', self.retrieve(q, node)[1:], self.memory.C_epi)
        coherence = F.cosine_similarity(core.flatten(), -ema.flatten(), dim=0)
        return core, q, retrieved, coherence

    def _slot(self, core, utility):
        """Evict only if the candidate beats the lowest utility/usage/age/diversity score."""
        free = (self.count == 0).nonzero()
        if len(free):
            return int(free[0, 0])
        bank = F.normalize(torch.cat([self.memory.C_epi, core[None]]).flatten(1), dim=1)
        sim = (bank @ bank.T).fill_diagonal_(-1)
        diversity = 1 - sim.max(1).values
        old = self.utility + .1 * self.count.log1p() - .001 * (self.clock - self.last)
        scores = old + .1 * diversity[:-1]
        new = utility + .1 * (diversity[-1] + self.count.new_tensor(2.).log())
        j = int(scores.argmin())
        return j if new > scores[j] else None

    @torch.no_grad()
    def _commit(self, action, j, core, q, utility, t, k):
        m = self.memory
        if action == 'create':
            j = self._slot(core, utility)
            if j is None:
                return 'discard'
            self.count[j] = 0
            self.owner[j] = self.route(q)
        elif action == 'merge':
            eta = 1 / (self.count[j] + 1)
            core = torch.lerp(m.C_epi[j], core, eta)
            a, b = self.anchor_t[j], self.anchor_k[j]
            offset = self.offset(int(self.owner[j]))
            replay = self.prepare_replay(a, b)
            if replay(offset + core).mean() > replay(offset + m.C_epi[j]).mean() + 1e-6:
                return 'discard'
            q = F.normalize(torch.lerp(self.keys[j], q, eta), dim=0)
            utility = torch.lerp(self.utility[j], utility, eta)
        else:
            return action
        m.C_epi[j], self.keys[j], self.utility[j] = core, q, utility
        self.count[j] += 1
        self.last[j] = self.clock
        self.anchor_t[j] = t[-self.validation-1:]
        self.anchor_k[j] = k[-self.validation-1:]
        m.alpha.zero_()  # Never apply a stale retrieval weight to a changed slot.
        return action

    def write_features(self, core, q, retrieved, coherence, t, k, age):
        node = self.route(q)
        offset = self.offset(node)
        replay = self.prepare_replay(t, k)
        def score(c):
            return replay(offset + c)[-age:].mean()
        candidate_loss = score(core)
        absolute = score(torch.zeros_like(core)) - candidate_loss
        marginal = score(retrieved) - candidate_loss
        return self.admission_features(core, q, coherence, absolute, marginal, node)

    def admission_features(self, core, q, coherence, absolute, marginal, node):
        # Read novelty and merge targets from the current, ordered bank.
        used = (self.count > 0) & (self.owner == node)
        novelty, j = core.new_tensor(1.), None
        if used.any():
            sim = F.cosine_similarity(self.memory.C_epi.flatten(1), core.flatten(), dim=1)
            novelty = 1 - sim[used].max()
            joint = .5 * (self.keys @ q + sim)
            j = int(joint.masked_fill(~used, -torch.inf).argmax())
        return torch.stack([absolute, marginal, novelty, core.norm(), coherence]), j

    @torch.no_grad()
    def verify(self, age):
        _, core, q, retrieved, coherence = self.pending
        t, k = self.t[-self.window-age-1:], self.k[-self.window-age-1:]
        features, j = self.write_features(core, q, retrieved, coherence, t, k, age)
        result = self.admit(core, q, features, j, t, k, age)
        if result['action'] != 'defer':
            self.pending = None
        return result

    @torch.no_grad()
    def admit(self, core, q, features, j, t, k, age):
        absolute, marginal, novelty = features[:3]
        logits = self.write(features)
        if absolute <= 0 or marginal <= 0:
            logits[0] = -torch.inf
        if absolute <= 0 or j is None:
            logits[1] = -torch.inf
        if age >= 2 * self.validation:
            logits[2] = -torch.inf
        prob = logits.softmax(0)
        action = ('create', 'merge', 'defer', 'discard')[int(prob.argmax())]
        action = self._commit(action, j, core, q, absolute, t, k)
        return dict(action=action, utility=absolute, marginal=marginal, novelty=novelty, policy=prob)

    @torch.no_grad()
    def step(self, time, mark):
        """Observe one real event. Return its pre-update prediction and subsequent decision."""
        time, mark = self.t.new_tensor(float(time)), self.k.new_tensor(int(mark))
        if not 1 <= mark <= self.model.num_types or not time.isfinite() or time < 0 or (len(self.t) and time < self.t[-1]):
            raise ValueError('Expected a finite, ordered timestamp and a 1-based non-padding mark.')
        if not len(self.t):
            self.t, self.k = time[None], mark[None]
            return None
        with torch.enable_grad():
            h, logits, gap, _, weights, _ = self.predict()
            times = torch.stack([self.t[-1], time])[None]
            types = torch.stack([self.k[-1], mark])[None]
            loss = causal_nll(self.model, h, times, types).sum()
            grad, = torch.autograd.grad(loss, self.memory.C_wm)
        if not loss.isfinite() or not grad.isfinite().all():
            raise ValueError('Non-finite event loss or gradient.')
        self.steps += 1
        self.clock.add_(1)
        size = self.window + 2 * self.validation + 1
        self.t = torch.cat([self.t, time[None]])[-size:]
        self.k = torch.cat([self.k, mark[None]])[-size:]
        gate, rho = self._adapt(loss.detach(), grad, weights.detach())
        winner = int(weights.argmax())
        if winner:
            self.last[winner-1] = self.clock
        result = dict(nll=loss.detach(), logits=logits.detach(), gap=gap.detach(),
                      weights=weights.detach(), gate=gate, retention=rho, action=None)
        if self.pending is not None:
            age = self.steps - self.pending[0]
            if age in (self.validation, 2 * self.validation):
                result.update(self.verify(age))
        if len(self.count) and self.pending is None and self.steps % self.window == 0:
            t, k = self.t[-self.window-1:], self.k[-self.window-1:]
            self.pending = (self.steps, *self.proposal(t, k, self.memory.C_wm, self.grad_ema))
        return result
