"""Replay-verified consolidation in the shared FFN memory coordinates."""
from collections import Counter

import torch
import torch.nn as nn
import torch.nn.functional as F


@torch.no_grad()
def admit_batch(wake, state, rows, ends, cores, queries, coherence, gains):
    """Resolve independent candidate queues by stream index, then by window."""
    actions = Counter()
    lengths = state.steps.tolist()
    busy_until = [0] * len(lengths)
    for j, (row, end) in enumerate(zip(rows.tolist(), ends.tolist())):
        # A deferred proposal blocks the next one for this stream only.
        if end < busy_until[row]:
            continue
        q, core = queries[j], cores[j]
        node = wake.route(q)
        for age in (wake.validation, 2*wake.validation):
            busy_until[row] = end + age
            if end + age > lengths[row]:
                break
            absolute, marginal = gains[age]
            features, target = wake.admission_features(
                core, q, coherence[j], absolute[j], marginal[j], node)
            window = slice(end-wake.window, end+age+1)
            result = wake.admit(core, q, features, target, state.t[row, window],
                                state.k[row, window], age)
            actions[result['action']] += 1
            if result['action'] != 'defer':
                break
    return actions


def _center(cores, utility, temperature=1.):
    weights = (utility / temperature).softmax(0)
    center = torch.einsum('i,ijk->jk', weights, cores)
    scale = weights @ cores.flatten(1).norm(dim=1)
    return center, (center.norm() / scale.clamp_min(1e-8)).clamp(max=1.)


class LightSleep(nn.Module):
    """One pass proposes a semantic shift per group and commits at most one."""

    def __init__(self, eta=.25, temperature=1., similarity=.5, eps_ret=1e-3,
                 eps_forget=1e-3, retries=3, penalty=1e-4):
        super().__init__()
        if eta <= 0 or temperature <= 0 or not -1 <= similarity <= 1:
            raise ValueError('Expected positive step and temperature, similarity in [-1, 1].')
        if min(eps_ret, eps_forget, retries, penalty) < 0:
            raise ValueError('Tolerances, retries and penalty must be nonnegative.')
        self.eta, self.temperature, self.similarity = eta, temperature, similarity
        self.eps_ret, self.eps_forget = eps_ret, eps_forget
        self.retries, self.penalty = retries, penalty
        self.gate = nn.Linear(5, 1)
        with torch.no_grad():
            self.gate.weight.copy_(torch.tensor([[2., .5, 1., .5, -.1]]))
            self.gate.bias.fill_(-2.)

    def groups(self, wake):
        """Average-link agglomeration on joint key and residual cosine similarity."""
        groups = [[i] for i in (wake.count > 0).nonzero().flatten().tolist()]
        cores = F.normalize(wake.memory.C_epi.flatten(1), dim=1)
        keys = F.normalize(wake.keys, dim=1)
        sim = ((keys @ keys.T + cores @ cores.T) / 2).clamp(-1, 1).cpu()
        while len(groups) > 1:
            score, i, j = max((float(sim[g][:, h].mean()), i, j)
                              for i, g in enumerate(groups) for j, h in enumerate(groups[:i]))
            if score < self.similarity:
                break
            groups[j].extend(groups.pop(i))
        return groups

    def propose(self, wake, group):
        cores, utility = wake.memory.C_epi[group], wake.utility[group]
        center, coherence = _center(cores, utility, self.temperature)
        recurrence = wake.count[group].log1p().mean()
        diversity = 1 - wake.keys[group].mean(0).square().sum()
        x = torch.stack([coherence, recurrence, utility.mean(), diversity, center.norm()])
        gate = self.gate(x).sigmoid().squeeze()
        return self.eta * gate * center, coherence, gate

    @torch.no_grad()
    def forward(self, wake):
        return self._evaluate(wake, learn=False)

    def objective(self, wake):
        """Differentiate the replay objective without committing a proposal."""
        return self._evaluate(wake, learn=True)

    def _evaluate(self, wake, learn):
        if wake.pending is not None:
            return None if learn else dict(status='pending')
        ids = (wake.count > 0).nonzero().flatten()
        if not len(ids):
            return None if learn else dict(status='empty')
        m = wake.memory
        self.gate.to(m.C_sem)
        groups = self.groups(wake)
        times, marks = wake.anchor_t[ids], wake.anchor_k[ids]
        anchors = [(torch.as_tensor(t, device=m.U.device, dtype=m.U.dtype),
                    torch.as_tensor(k, device=m.U.device, dtype=torch.long))
                   for t, k in wake.semantic_anchors]
        if any(t.ndim != 1 or t.shape != k.shape or len(t) < 2 for t, k in anchors):
            raise ValueError('Each semantic anchor needs two matching 1-D sequences of length >= 2.')
        # Prefer held-out semantic windows, otherwise use the full episodic bank.
        evaluation = slice(len(ids), None) if anchors else slice(None)
        # Freeze routing for paired replay. Working memory is excluded on both sides.
        offsets = torch.stack([wake.offset(node) for node in wake.owner[ids].tolist()])
        nodes, _ = wake.route_batch(wake.keys[ids], wake.parents.tolist())
        alpha = wake.retrieve_batch(wake.keys[ids], nodes).detach()
        retrieved = torch.einsum('ij,jkl->ikl', alpha[:, 1:], m.C_epi)
        bank_loss = wake.prepare_replay(times, marks)
        anchor_losses = [wake.prepare_replay(t, k) for t, k in anchors]

        def replay(shift):
            # After global rebasing only the null mass scales the effective change.
            mixed = offsets + retrieved + alpha[:, 0, None, None] * shift
            ret = bank_loss(mixed).mean()
            sem = bank_loss(offsets + shift).mean(-1)
            if anchors:
                extra = torch.stack([loss(shift).mean() for loss in anchor_losses])
                sem = torch.cat([sem, extra])
            return ret, sem

        old_ret, old_sem = replay(torch.zeros_like(m.C_sem))
        best, best_cost, reports = None, float('inf'), []
        for group in groups:
            shift, coherence, gate = self.propose(wake, group)
            for attempt in range(self.retries + 1):
                ret, sem = replay(shift)
                d_ret, d_max = ret - old_ret, (sem - old_sem).max()
                gain = (old_sem - sem)[evaluation].mean()
                cost = sem[evaluation].mean() + self.penalty * shift.square().sum()
                cost += (d_ret - self.eps_ret).relu() + (d_max - self.eps_forget).relu()
                if learn:
                    reports.append(cost)
                    break
                ok = bool(cost.isfinite() and gain > 0 and d_ret <= self.eps_ret
                          and d_max <= self.eps_forget)
                if ok or attempt == self.retries:
                    break
                shift = shift * .5
            if learn:
                continue
            reports.append(dict(group=group, coherence=float(coherence), gate=float(gate),
                                step=self.eta / 2**attempt, D_ret=float(d_ret), G_sem=float(gain),
                                D_max=float(d_max), cost=float(cost), passed=ok))
            if ok and cost < best_cost:
                best, best_cost = (group, shift), float(cost)

        if learn:
            return torch.stack(reports).mean()
        if best is None:
            return dict(status='rejected', trials=reports)
        group, shift = best
        # Trial scoring never changes live memory. Rebase every occupied slot on commit.
        m.C_sem.add_(shift)
        m.C_epi[ids] -= shift
        return dict(status='committed', group=group, shift=shift, trials=reports)


class DeepSleep:
    """Optional binary specialization of a leaf. Topology changes are discrete."""

    def __init__(self, complexity=1e-5, max_coherence=.5, min_group=2, eps_ret=1e-3):
        if complexity < 0 or not 0 <= max_coherence <= 1 or min_group < 1 or eps_ret < 0:
            raise ValueError('Invalid split constraints.')
        self.complexity, self.max_coherence = complexity, max_coherence
        self.min_group, self.eps_ret = min_group, eps_ret

    @torch.no_grad()
    def __call__(self, wake):
        if wake.pending is not None:
            return dict(status='pending')
        free = (wake.parents < 0).nonzero().flatten()
        if not len(free):
            return dict(status='full')
        m = wake.memory
        best, best_gain = None, 0.
        for node in wake.owner[wake.count > 0].unique().tolist():
            ids = ((wake.count > 0) & (wake.owner == node)).nonzero().flatten()
            if len(ids) < 2 * self.min_group:
                continue
            cores, utility = m.C_epi[ids], wake.utility[ids]
            _, coherence = _center(cores, utility)
            if coherence > self.max_coherence:
                continue
            # Seed from opposing residuals. Routing must be reproducible from keys alone.
            x = F.normalize(cores.flatten(1), dim=1)
            seeds = divmod(int((x @ x.T).argmin()), len(ids))
            labels = (x @ x[list(seeds)].T).argmax(1)
            keys = wake.keys[ids]
            if labels.unique().numel() < 2:
                continue
            centers = F.normalize(torch.stack([keys[labels == j].mean(0) for j in range(2)]), dim=1)
            labels = (keys @ centers.T).argmax(1)
            parts = [labels == j for j in range(2)]
            if any(p.sum() < self.min_group or utility[p].mean() <= 0 for p in parts):
                continue
            children = [_center(cores[p], utility[p]) for p in parts]
            if any(c <= coherence for _, c in children):
                continue
            delta = torch.stack([d for d, _ in children])
            offset = wake.offset(node)
            t, k = wake.anchor_t[ids], wake.anchor_k[ids]
            bank_loss = wake.prepare_replay(t, k)
            parent = bank_loss(offset).mean(-1)
            child = bank_loss(offset + delta[labels]).mean(-1)
            gain = (parent - child).mean() - self.complexity * (centers.numel() + delta.numel())
            if not gain.isfinite() or gain <= best_gain or any(child[p].mean() >= parent[p].mean() for p in parts):
                continue

            # Replay with child-local routing and rebased residuals before touching the tree.
            mask = torch.zeros(len(ids), len(wake.count), dtype=torch.bool, device=keys.device)
            mask[:, ids] = labels[:, None] == labels[None, :]
            nodes = wake.owner[ids]
            old = wake.retrieve_batch(keys, nodes)[:, 1:][:, ids]
            new = wake.retrieve_batch(keys, nodes, mask)[:, 1:][:, ids]
            before = torch.einsum('bm,mij->bij', old, cores)
            after = delta[labels] + torch.einsum('bm,mij->bij', new, cores - delta[labels])
            drift = (bank_loss(offset + after) - bank_loss(offset + before)).mean()
            if drift.isfinite() and drift <= self.eps_ret:
                best = node, ids, centers, labels, delta, drift
                best_gain = float(gain)
        if best is None:
            return dict(status='rejected')
        node, ids, centers, labels, delta, drift = best
        i = int(free[0])
        wake.parents[i], wake.centers[i], wake.branches[i] = node, centers, delta
        wake.owner[ids] = 2*i + 1 + labels
        m.C_epi[ids] -= delta[labels]
        m.alpha.zero_()
        return dict(status='split', parent=node, children=(2*i+1, 2*i+2),
                    gain=best_gain, D_ret=float(drift))
