"""Event-wise Wake updates for a calibrated THP, one stream at a time."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from Utils import causal_nll


def entmax15(scores):
    """Exact 1.5-entmax for a vector of active scores, including the null slot."""
    x = (scores - scores.max()) / 2
    z = x.sort(descending=True).values
    n = torch.arange(1, len(z) + 1, device=z.device, dtype=z.dtype)
    mean = z.cumsum(0) / n
    variance = z.square().cumsum(0) / n - mean.square()
    delta = 1 / n - variance
    size = (z >= mean - delta.clamp_min(0).sqrt()).sum()
    tau = mean[size - 1] - delta[size - 1].clamp_min(0).sqrt()
    return (x - tau).relu().square()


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

    def query(self, t, k, ema=None):
        with torch.no_grad():
            h = self._run(t, k, torch.zeros_like(self.memory.C_wm))[0][0, -1]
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
        q = self.query(t, k, ema)
        node = self.route(q)
        weights = self.retrieve(q, node)
        m = self.memory
        retrieved = torch.einsum('i,ijk->jk', weights[1:], m.C_epi)
        h, (logits, gap) = self._run(t, k, m.C_sem + self.offset(node) + retrieved + working)
        return h[:, -1:], logits[0, -1], gap[0, -1, 0], q, weights, retrieved

    def transition(self, working, loss, grad, weights, mean, var):
        """Functional inner update. Keep the gate-to-future-loss path differentiable."""
        delta = loss - mean if mean is not None else loss.new_zeros(())
        surprise = delta / (var ** .5 + 1e-6)
        mean = loss if mean is None else mean + .1 * delta
        var = .9 * (var + .1 * delta.square())
        entropy = -(weights * weights.clamp_min(1e-9).log()).sum()
        x = torch.stack([surprise, grad.norm().log1p(), working.norm(), entropy])
        gate, keep = self.adapt(x).sigmoid()
        low, high = self.retention
        rho = low + (high - low) * keep
        updated = rho * working - self.lr * gate * grad / grad.norm().clamp_min(1)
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

    @torch.enable_grad()
    def candidate(self, t, k, steps=4, penalty=.01, node=0, working=None):
        """Fit against semantic memory alone, initialized from detached WM."""
        core = (self.memory.C_wm if working is None else working).detach().clone()
        offset = self.offset(node)
        for _ in range(steps):
            core.requires_grad_()
            loss = self._loss(t, k, offset + core).mean() + penalty * core.square().sum()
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
            if self._loss(a, b, offset + core).mean() > self._loss(a, b, offset + m.C_epi[j]).mean() + 1e-6:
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
        def score(c):
            return self._loss(t, k, offset + c)[-age:].mean()
        candidate_loss = score(core)
        absolute = score(torch.zeros_like(core)) - candidate_loss
        marginal = score(retrieved) - candidate_loss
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
        if action != 'defer':
            self.pending = None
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
