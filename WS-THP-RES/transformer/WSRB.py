"""Last-layer Wake-Sleep Residual Block for the post-LN THP encoder."""
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from transformer.SubLayers import PositionwiseFeedForward


@dataclass
class MemoryRead:
    query: torch.Tensor           # B x T x d
    weights: torch.Tensor         # B x T x (M+1), fallback first
    active: torch.Tensor          # B x T, -1 for padding
    features: torch.Tensor        # B x T x r, shared v
    semantic: torch.Tensor        # includes the original FFN projection
    episodic: torch.Tensor
    working: torch.Tensor         # same soft weights as episodic
    last_ema: torch.Tensor        # unnormalized EMA, for contiguous FFN chunks


class WorkingMemory:
    """External, per-stream P cache. Read all slots, write only the winner.

    Start a fresh cache when batch rows denote new streams. Writes are explicit
    so evaluation and unrelated forward calls cannot contaminate each other.
    """

    def __init__(self, block, batch_size):
        self.adapters = block.S.new_zeros(batch_size, *block.E.shape)

    @torch.no_grad()
    def write(self, active, values):
        """Replace P for each row's active slot after observing feedback."""
        batch, slots, d, rank = self.adapters.shape
        if active.shape != (batch,) or values.shape != (batch, d, rank):
            raise ValueError("Expected slot ids [B] and working matrices [B,d,r]")
        if ((active < -1) | (active >= slots)).any():
            raise ValueError("Working slot out of range")
        rows = torch.where(active >= 0)[0]
        self.adapters[rows, active[rows]] = values[rows]

    def read(self, weights, v, *, override=None, row=None):
        """Mix all P_m v with the E router, optionally differentiating one active P."""
        bank = self.adapters if row is None else self.adapters[row:row+1]
        batch, slots, dim, rank = bank.shape
        if v.ndim != 3 or batch != v.size(0) or rank != v.size(-1):
            raise ValueError("Working memory must match the stream batch and rank")
        if weights.shape != (*v.shape[:2], slots):
            raise ValueError("Expected the full [batch, time, slots] probability tensor")
        projected = torch.bmm(v, bank.flatten(1, 2).transpose(1, 2))
        projected = projected.unflatten(-1, (slots, dim))
        if override is not None and isinstance(override[0], int):
            # Keep the single-stream projection identical to the KV implementation.
            slot, p = override
            projected[:, :, slot, :] = F.linear(v, p)
            override = None
        work = torch.einsum("btm,btmd->btd", weights, projected)
        if override is None:
            return work
        active, p = override
        if active.shape != (batch,) or p.shape != (batch, dim, rank):
            raise ValueError("Expected slot ids [B] and working matrices [B,d,r]")
        # A closed row has no winner. Never use -1 to index the last slot.
        valid = active.ge(0)
        safe = active.clamp_min(0)
        old = bank[torch.arange(batch, device=v.device), safe]
        delta = torch.bmm(v, (p - old).transpose(1, 2))
        weight = weights.gather(-1, safe[:, None, None].expand(-1, v.size(1), 1))
        return work + (weight * delta).masked_fill(~valid[:, None, None], 0.)


class WakeSleepResidualBlock(PositionwiseFeedForward):
    """Reuse W1, W2 and post-LN. A is shared by all three corrections."""

    def __init__(self, d_in, d_hid, dropout=0.1, *, rank=16, slots=8,
                 rho=0.9, temperature=0.1, fallback_logit=0.0):
        super().__init__(d_in, d_hid, dropout, normalize_before=False)
        if not 1 <= rank <= min(d_in, d_hid) or slots < 1:
            raise ValueError("Expected 1 <= rank <= min(d, d_inner) and slots >= 1")
        if not 0 <= rho < 1 or temperature <= 0:
            raise ValueError("Expected 0 <= rho < 1 and positive temperature")
        self.register_buffer("rho", torch.tensor(float(rho)))
        self.register_buffer("temperature", torch.tensor(float(temperature)))
        self.A = nn.Linear(d_hid, rank, bias=False)
        self.S = nn.Parameter(torch.zeros(d_in, rank))
        self.E = nn.Parameter(torch.zeros(slots + 1, d_in, rank))
        self.register_buffer("keys", F.normalize(torch.randn(slots, d_in), dim=-1))
        self.register_buffer("counts", torch.zeros(slots + 1, dtype=torch.long))
        self.fallback_logit = nn.Parameter(torch.tensor(float(fallback_logit)))

    def context_query(self, x, valid, ema=None):
        """Causal EMA over post-attention vectors. Never smooth padding."""
        if ema is None:
            ema = x.new_zeros(x.size(0), x.size(-1))
        states = []
        for xi, keep in zip(x.unbind(1), valid.unbind(1)):
            ema = torch.where(keep[:, None], torch.lerp(xi, ema, self.rho), ema)
            states.append(ema)
        query = F.normalize(torch.stack(states, dim=1), dim=-1)
        return query.masked_fill(~valid[..., None], 0), ema

    @torch.no_grad()
    def fit_keys(self, queries, iterations=20):
        """Spherical K-means on valid offline training queries, without labels."""
        k, d = self.keys.shape
        if queries.ndim != 2 or queries.size(1) != d or iterations < 1:
            raise ValueError("Expected [N,d] context queries and positive iterations")
        q = queries.detach().to(self.keys)
        if not torch.isfinite(q).all():
            raise ValueError("Nonfinite context")
        q = F.normalize(q[q.norm(dim=-1) > 0], dim=-1)
        if len(q) < k:
            raise ValueError("Need at least one nonzero training query per key")
        # Farthest-first seeding avoids coincident centers on repeated contexts.
        centers = q[:1]
        closest = q @ centers[0]
        for _ in range(1, k):
            if closest.min() >= 1 - 1e-6:
                raise ValueError("Not enough distinct contexts. Reduce slots or sample more training streams.")
            center = q[closest.argmin()]
            centers = torch.cat((centers, center[None]))
            closest = torch.maximum(closest, q @ center)
        for _ in range(iterations):
            labels = (q @ centers.T).argmax(-1)
            sums = torch.zeros_like(centers).index_add_(0, labels, q)
            updated = torch.where(sums.norm(dim=-1, keepdim=True) > 0,
                                  F.normalize(sums, dim=-1), centers)
            if torch.allclose(updated, centers):
                break
            centers = updated
        self.keys.copy_(centers)
        self.counts.zero_()
        self.counts[1:] = torch.bincount((q @ centers.T).argmax(-1), minlength=k)

    @torch.no_grad()
    def record_usage(self, active):
        """Count hard assignments only when the caller commits the observations."""
        self.counts.add_(torch.bincount(active[active >= 0], minlength=len(self.counts)))

    def retrieve(self, query, valid):
        logits = F.linear(query, F.normalize(self.keys, dim=-1)) / self.temperature
        fallback = self.fallback_logit.expand(*query.shape[:-1], 1)
        weights = torch.cat((fallback, logits), dim=-1).softmax(-1)
        weights = weights.masked_fill(~valid[..., None], 0)
        active = weights.argmax(-1).masked_fill(~valid, -1)
        return weights, active

    def features(self, x):
        u = self.dropout(F.gelu(self.w_1(x)))
        return self.w_2(u), self.A(u)

    def episodic(self, v, weights):
        per_slot = F.linear(v, self.E.flatten(0, 1)).unflatten(-1, self.E.shape[:2])
        return torch.einsum("btm,btmd->btd", weights, per_slot)

    def finish(self, x, semantic, episodic=0., plastic=0.):
        return self.layer_norm(x + self.dropout(semantic + episodic + plastic))

    def forward(self, x, non_pad_mask=None, *, working=None, ema=None, return_memory=False,
                semantic_only=False):
        valid = (torch.ones(x.shape[:2], device=x.device, dtype=torch.bool)
                 if non_pad_mask is None else non_pad_mask.reshape(x.shape[:2]).bool())
        base, v = self.features(x)
        v = v.masked_fill(~valid[..., None], 0)
        semantic = base + F.linear(v, self.S)
        if semantic_only:
            if working is not None or return_memory:
                raise ValueError("Semantic-only mode bypasses routing and working memory")
            return self.finish(x, semantic).masked_fill(~valid[..., None], 0)
        query, last_ema = self.context_query(x, valid, ema)
        weights, active = self.retrieve(query, valid)
        episodic = self.episodic(v, weights)
        plastic = torch.zeros_like(semantic)
        if working is not None:
            if working.adapters.shape[1:] != self.E.shape:
                raise ValueError("Working memory must match the block's slot count and dimensions")
            plastic = working.read(weights, v)
        h = self.finish(x, semantic, episodic, plastic)
        h = h.masked_fill(~valid[..., None], 0)
        if not return_memory:
            return h
        return h, MemoryRead(query, weights, active, v, semantic.masked_fill(~valid[..., None], 0),
                             episodic, plastic, last_ema)
