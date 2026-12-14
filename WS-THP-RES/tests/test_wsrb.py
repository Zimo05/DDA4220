import unittest

import torch
import torch.nn.functional as F

import Utils
from transformer.Models import Transformer
from transformer.WSRB import WakeSleepResidualBlock, WorkingMemory


def model(**kwargs):
    return Transformer(3, d_model=12, d_inner=24, n_layers=2, n_head=2, d_k=6,
                       d_v=6, d_rnn=kwargs.pop('d_rnn', 0), dropout=0.0,
                       rank=3, slots=2, **kwargs)


class ResidualTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(11)
        self.marks = torch.tensor([[1, 2, 3, 2], [2, 3, 0, 0]])
        self.times = torch.tensor([[0., 1., 1.2, 1.8], [0., 0.7, 0., 0.]])

    def test_last_ffn_only_and_zero_initialization(self):
        for recurrent in (0, 8):
            m = model(wsrb=False, d_rnn=recurrent).eval()
            before = dict(m.named_parameters())
            h, (y, t) = m(self.marks, self.times)
            b = m.enable_wsrb(rank=3, slots=2, freeze_backbone=True)
            self.assertFalse(isinstance(m.encoder.layer_stack[0].pos_ffn, WakeSleepResidualBlock))
            self.assertIs(b, m.encoder.layer_stack[-1].pos_ffn)
            self.assertFalse(b.training)
            for name, param in before.items():
                self.assertIs(dict(m.named_parameters())[name], param)
                self.assertFalse(param.requires_grad)
            h2, (y2, t2) = m(self.marks, self.times)
            for old, new in zip((h, y, t), (h2, y2, t2)):
                self.assertTrue(torch.equal(old, new))
            self.assertEqual(h2[1, 2:].count_nonzero(), 0)

    def test_full_formula_against_explicit_matrix(self):
        b = WakeSleepResidualBlock(6, 12, 0, rank=2, slots=3, rho=0.5,
                                   temperature=0.7, fallback_logit=0.2)
        w = WorkingMemory(b, 2)
        with torch.no_grad():
            b.S.normal_()
            b.E.normal_()
            w.adapters.normal_()
        x = torch.randn(2, 4, 6)
        h, read = b(x, working=w, return_memory=True)
        for row in range(2):
            ema = torch.zeros(6)
            for j, xi in enumerate(x[row]):
                ema = 0.5 * (ema + xi)
                logits = b.keys @ (ema / ema.norm()) / 0.7
                prob = torch.cat([torch.tensor([0.2]), logits]).softmax(0)
                a = int(prob.argmax())
                torch.testing.assert_close(read.weights[row, j], prob)
                self.assertEqual(read.active[row, j], a)
                u = F.gelu(b.w_1(xi))
                correction = b.S + sum(p * (e + adapter)
                                       for p, e, adapter in zip(prob, b.E, w.adapters[row]))
                expected = b.layer_norm(xi + b.w_2(u) + correction @ b.A.weight @ u)
                torch.testing.assert_close(h[row, j], expected)

    def test_slot_switch_keeps_soft_contributions_and_isolates_rows(self):
        b = WakeSleepResidualBlock(2, 4, 0, rank=1, slots=2, rho=0, fallback_logit=1)
        with torch.no_grad():
            b.keys.copy_(torch.eye(2))
        w = WorkingMemory(b, 2)
        w.write(torch.tensor([1, -1]), torch.ones(2, 2, 1))
        x = torch.tensor([[[1., 0.], [0., 1.], [1., 0.], [-1., -1.]]]).repeat(2, 1, 1)
        _, r = b(x, working=w, return_memory=True)
        self.assertEqual(r.active.tolist(), [[1, 2, 1, 0]] * 2)
        self.assertGreater(r.working[0, 0].abs().sum(), 0)
        torch.testing.assert_close(r.working[0, 2], r.working[0, 0])
        expected = r.weights[0, :, 1:2] * r.features[0]
        torch.testing.assert_close(r.working[0], expected.expand(-1, 2))
        self.assertGreater(r.working[0, [1, 3]].abs().sum(), 0)
        self.assertEqual(r.working[1].count_nonzero(), 0)
        self.assertEqual(b(x, return_memory=True)[1].working.count_nonzero(), 0)

    def test_ema_chunks_and_padding(self):
        b = WakeSleepResidualBlock(4, 8, 0, rank=2, slots=2)
        x = torch.randn(2, 5, 4)
        mask = torch.tensor([[1, 1, 1, 1, 1], [1, 0, 1, 0, 0]], dtype=torch.bool)
        h, read = b(x, mask, return_memory=True)
        _, left = b(x[:, :2], mask[:, :2], return_memory=True)
        _, right = b(x[:, 2:], mask[:, 2:], ema=left.last_ema, return_memory=True)
        torch.testing.assert_close(read.query[:, 2:], right.query)
        torch.testing.assert_close(read.last_ema[1], 0.1 * (0.9*x[1, 0] + x[1, 2]))
        self.assertEqual(h[~mask].count_nonzero(), 0)
        self.assertEqual(read.weights[~mask].count_nonzero(), 0)
        self.assertTrue((read.active[~mask] == -1).all())
        torch.testing.assert_close(read.weights.sum(-1), mask.float())

    def test_causality_with_nonzero_corrections(self):
        m = model(d_rnn=5).eval()
        block = m.encoder.layer_stack[-1].pos_ffn
        with torch.no_grad():
            block.S.normal_()
            block.E.normal_()
        h, (y, t), read = m(self.marks, self.times, return_memory=True)
        changed = self.marks.clone()
        changed[0, 2:] = torch.tensor([1, 1])
        times = self.times.clone()
        times[:, 2:] += 200.
        hh, (yy, tt), rr = m(changed, times, return_memory=True)
        for first, second in zip((h, y, t, read.weights), (hh, yy, tt, rr.weights)):
            torch.testing.assert_close(first[:, :2], second[:, :2])
        self.assertEqual(block.counts.sum(), 0)

    def test_calibration_and_checkpoint(self):
        m = model(rho=0.7, temperature=0.35).train()
        b = m.encoder.layer_stack[-1].pos_ffn
        m.initialize_keys([(self.times, None, self.marks)])
        self.assertTrue(m.training)
        self.assertEqual(b.counts.sum(), 6)
        torch.testing.assert_close(b.keys.norm(dim=1), torch.ones(2))
        _, _, read = m(self.marks, self.times, return_memory=True)
        b.record_usage(read.active)
        self.assertEqual(b.counts.sum(), 12)
        restored = model()
        restored.load_state_dict(m.state_dict(), strict=True)
        _, _, new = restored(self.marks, self.times, return_memory=True)
        torch.testing.assert_close(new.weights, read.weights)
        self.assertEqual(restored.encoder.layer_stack[-1].pos_ffn.counts.sum(), 12)

    def test_kmeans_distinct_groups_and_empty_slots(self):
        b = WakeSleepResidualBlock(2, 4, rank=1, slots=2)
        q = torch.tensor([[1., 0.], [1., 0.], [0., 1.], [0., 0.]])
        b.fit_keys(q)
        torch.testing.assert_close(b.keys, torch.eye(2))
        self.assertEqual(b.counts.tolist(), [0, 2, 1])
        with self.assertRaisesRegex(ValueError, "distinct"):
            b.fit_keys(q[:2])

    def test_gradients_reach_all_trainable_branches(self):
        m = model(wsrb=False)
        b = m.enable_wsrb(freeze_backbone=True, rank=3, slots=2, temperature=1.0)
        # SGD keeps the slot-dependent scale of the very first gradient.
        optimizer = torch.optim.SGD(m.parameters(), lr=1e-3)
        for step in range(2):
            optimizer.zero_grad()
            h, (y, t) = m(self.marks, self.times)
            nll = Utils.causal_nll(m, h[:, :-1], self.times, self.marks).sum()
            ce, _ = Utils.type_loss(y, self.marks, torch.nn.CrossEntropyLoss(ignore_index=-1))
            (nll + ce + Utils.time_loss(t, self.times, self.marks)).backward()
            if step == 0:
                # Equal zero E matrices make the routing gradient exactly zero.
                self.assertEqual(b.fallback_logit.grad.item(), 0)
                self.assertEqual(b.A.weight.grad.count_nonzero(), 0)
            optimizer.step()
        for param in (b.S, b.E, b.A.weight, b.fallback_logit):
            self.assertTrue(param.grad.isfinite().all())
            self.assertGreater(param.grad.abs().sum(), 0)
        self.assertTrue(all(p.grad is None for p in m.parameters() if not p.requires_grad))


if __name__ == '__main__':
    unittest.main()
