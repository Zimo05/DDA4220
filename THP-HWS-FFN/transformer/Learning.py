"""Offline controller learning. Only training sequences may supply future targets."""
from copy import deepcopy

import torch
import torch.nn.functional as F

from Utils import causal_nll


@torch.no_grad()
def _write_target(wake, t, k, end, proposal, state, temperature):
    """Compare four actions over the same future. Defer gets a second validation block."""
    w, v = wake.window, wake.validation
    core, q, retrieved, coherence = proposal
    hist_t, hist_k = t[end-w-v:end+1], k[end-w-v:end+1]
    x, j = wake.write_features(*proposal, hist_t, hist_k, v)
    costs = []
    # Share immutable weights. Each trial owns its working core, history and bank.
    frozen = {id(p): p for p in wake.parameters() if p is not wake.memory.C_wm}
    for action in ('create', 'merge', 'defer', 'discard'):
        if action == 'merge' and j is None:
            costs.append(t.new_tensor(float('inf')))
            continue
        trial = deepcopy(wake, frozen.copy())
        trial.reset_stream()
        trial.steps = end
        trial.clock.add_(end)
        trial.t, trial.k = hist_t, hist_k
        working, ema, trial.mean, trial.var = state
        trial.memory.C_wm.copy_(working)
        trial.grad_ema.copy_(ema)
        if action == 'defer':
            trial.pending = (end-v, core, q, retrieved, coherence)
        else:
            trial._commit(action, j, core, q, x[0], hist_t, hist_k)
        future = [trial.step(t[i], k[i])['nll'] for i in range(end+1, end+1+2*v)]
        costs.append(torch.stack(future).mean())
    return x, (-torch.stack(costs) / temperature).softmax(0)


def controller_losses(wake, sleep, times, marks, horizon=8, temperature=.01):
    """Truncated first-order unroll on one unpadded sequence, without live memory writes."""
    m = wake.memory
    t = torch.as_tensor(times, device=m.U.device, dtype=m.U.dtype)
    k = torch.as_tensor(marks, device=t.device, dtype=torch.long)
    if t.ndim != 1 or t.shape != k.shape or len(t) < 3 or horizon < 2 or temperature <= 0:
        raise ValueError('Need at least three events, horizon >= 2 and positive temperature.')
    if not t.isfinite().all() or t[0] < 0 or (t.diff() < 0).any() or k.min() < 1 or k.max() > wake.model.num_types:
        raise ValueError('Use ordered nonnegative times and 1-based, unpadded marks.')
    w, v = wake.window, wake.validation
    working = torch.zeros_like(m.C_wm, requires_grad=True)
    ema, mean, var = torch.zeros_like(working), None, 1.
    losses, nll, write_losses, verify_at = {}, [], [], None
    for i in range(1, len(t)):
        h, _, _, _, weights, _ = wake._predict(t[:i], k[:i], working, ema)
        loss = causal_nll(wake.model, h, t[None, i-1:i+1], k[None, i-1:i+1]).sum()
        nll.append(loss)
        # Stop second derivatives through G, not the path from a gate to future NLL.
        grad, = torch.autograd.grad(loss, working, retain_graph=True)
        working, _, _, mean, var = wake.transition(working, loss.detach(), grad, weights, mean, var)
        ema = torch.lerp(ema, grad, .1)
        if i % horizon == 0:
            working = working.detach().requires_grad_()

        # Disjoint support, verification and action-scoring intervals.
        if len(wake.count) and i >= w and (i-w) % (w+3*v) == 0 and i+3*v < len(t):
            proposal = wake.proposal(t[i-w:i+1], k[i-w:i+1], working, ema)
            verify_at = i + v
        if i == verify_at:
            state = working.detach(), ema, mean, var
            x, target = _write_target(wake, t, k, i, proposal, state, temperature)
            write_losses.append(F.cross_entropy(wake.write(x), target))

    losses['future'] = torch.stack(nll).mean()
    if write_losses:
        losses['write'] = torch.stack(write_losses).mean()
    consolidation = sleep.objective(wake)
    if consolidation is not None:
        losses['sleep'] = consolidation
    return losses


def train_controllers(wake, sleep, streams, lr=1e-3, horizon=8, temperature=.01):
    """One offline pass over (times, marks) pairs. Freeze policies for evaluation."""
    policies = [wake.context, wake.adapt, wake.write, sleep.gate]
    sleep.to(wake.memory.U)
    params = [wake.retrieval] + [p for layer in policies for p in layer.parameters()]
    for p in params:
        p.requires_grad_(True)
    optimizer = torch.optim.Adam(params, lr=lr)
    history = []
    try:
        for t, k in streams:
            optimizer.zero_grad(set_to_none=True)
            losses = controller_losses(wake, sleep, t, k, horizon, temperature)
            sum(losses.values()).backward()
            torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
            optimizer.step()
            history.append({key: float(value.detach()) for key, value in losses.items()})
    finally:
        optimizer.zero_grad(set_to_none=True)
        for p in params:
            p.requires_grad_(False)
    return history
