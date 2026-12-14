import copy
import unittest
from unittest.mock import patch

import torch

from Online import run_stream
from transformer.Batch import prepare_batch, run_batch
from transformer.Models import Transformer
from transformer.Sleep import DeepSleep, LightSleep
from transformer.Wake import WakeController
from transformer.WSRB import WorkingMemory


class BatchTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(57)
        self.model = Transformer(4, d_model=16, d_inner=32, n_layers=2,
                                 n_head=2, d_k=8, d_v=8, slots=3, rank=4).eval()
        self.block = self.model.encoder.layer_stack[-1].pos_ffn
        with torch.no_grad():
            self.block.S.normal_(std=.04)
            self.block.E.normal_(std=.07)
        self.t = torch.tensor([[0., .2, .3, 1., 2., 2.3, 3.],
                               [.1, .3, 1., 0., 0., 0., 0.],
                               [0., .1, .8, .9, 4., 0., 0.]])
        self.k = torch.tensor([[1, 2, 3, 4, 2, 1, 3],
                               [2, 3, 2, 0, 0, 0, 0],
                               [3, 4, 1, 1, 2, 0, 0]])

    def test_soft_read_row_specific_override_and_gradient(self):
        mem = WorkingMemory(self.block, 3)
        mem.adapters.normal_()
        slots = torch.tensor([0, 2, -1])
        p = torch.randn(3, 16, 4, requires_grad=True)
        v = torch.randn(3, 5, 4)
        weights = torch.randn(3, 5, 4).softmax(-1)
        work = mem.read(weights, v, override=(slots, p))
        expected = mem.adapters.clone()
        expected[0, 0], expected[1, 2] = p[0], p[1]
        ref = torch.einsum('btm,bmdr,btr->btd', weights, expected, v)
        torch.testing.assert_close(work, ref)
        grad, = torch.autograd.grad(work.sum(), p)
        ref_grad, = torch.autograd.grad(ref.sum(), p)
        torch.testing.assert_close(grad, ref_grad)
        self.assertEqual(grad[2].count_nonzero(), 0)
        mem.write(slots, p)
        torch.testing.assert_close(mem.adapters, expected)

    def test_frozen_features_match_kv_and_ignore_future(self):
        wake = WakeController(self.model)
        batch = prepare_batch(wake, self.t, self.k)
        for row in range(len(self.k)):
            wake.reset_stream()
            for i in range(self.k[row].count_nonzero()-1):
                ctx = wake._context(self.t[row, i], self.k[row, i])
                for key in ('x', 'base', 'v', 'weights'):
                    torch.testing.assert_close(getattr(batch, key)[row, i],
                                               getattr(ctx, key)[0, 0], atol=2e-6, rtol=1e-5)
                self.assertEqual(batch.active[row, i], ctx.slot)
        self.assertEqual(batch.x[self.k == 0].count_nonzero(), 0)
        self.assertTrue(batch.active[1, 2:].eq(-1).all())
        t, k = self.t.clone(), self.k.clone()
        t[0, 3:] *= 7
        k[0, 3:] = 1
        other = prepare_batch(wake, t, k)
        for key in ('x', 'base', 'v', 'weights', 'active'):
            torch.testing.assert_close(getattr(batch, key)[:, :3], getattr(other, key)[:, :3])

    def test_parallel_gradients_and_closed_rows_match_independent_streams(self):
        options = dict(lr=.2, clip=.05, l2=.01, decay=.6, bias=.2)
        wake = WakeController(self.model, **options)
        batch = prepare_batch(wake, self.t, self.k)
        with patch('torch.autograd.grad', wraps=torch.autograd.grad) as grad:
            result = run_batch(wake, batch)
        self.assertEqual(grad.call_count, self.k.size(1)-1)
        self.assertEqual(wake.transitions.tolist(), [6, 2, 4])
        self.assertEqual(result['transitions'], 12)
        expected_usage = torch.zeros_like(wake.usage)
        nll = 0.
        for row, length in enumerate((7, 3, 5)):
            ref = WakeController(self.model, **options)
            report = run_stream(ref, self.t[row, :length], self.k[row, :length])
            nll += report['nll_sum']
            expected_usage += ref.usage
            torch.testing.assert_close(wake.working.adapters[row], ref.working.adapters[0],
                                       atol=2e-6, rtol=1e-5)
            self.assertAlmostEqual(wake.mean[row].item(), ref.mean, places=5)
            self.assertAlmostEqual(wake.variance[row].item(), ref.variance, delta=2e-5)
        self.assertAlmostEqual(result['nll_sum'], nll, places=5)
        torch.testing.assert_close(wake.usage, expected_usage)
        self.assertFalse(wake.working.adapters.requires_grad)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_one_row_sleep_matches_online_and_reuses_features(self):
        self.block.fallback_logit.data.fill_(25.)
        options = dict(sleep=LightSleep(interval=2, require_gain=False, max_forgetting=10.),
                       replay_size=2)
        ref = WakeController(copy.deepcopy(self.model), **options)
        expected = run_stream(ref, self.t[0], self.k[0], DeepSleep())
        wake = WakeController(self.model, **options)
        enc = self.model.encoder
        with patch.object(enc, 'frozen_context', wraps=enc.frozen_context) as encode, \
                patch.object(enc.layer_stack[0].slf_attn, 'step', side_effect=AssertionError):
            batch = prepare_batch(wake, self.t[:1], self.k[:1])
            actual = run_batch(wake, batch, DeepSleep())
            self.assertEqual(encode.call_count, 1)
        self.assertGreater(actual['light_writes'], 0)
        for key in ('transitions', 'light_writes', 'light_rejections'):
            self.assertEqual(actual[key], expected[key])
        self.assertAlmostEqual(actual['nll_sum'], expected['nll_sum'], places=5)
        for key in ('S', 'E'):
            torch.testing.assert_close(getattr(self.block, key), getattr(ref.block, key))
        torch.testing.assert_close(wake.working.adapters, ref.working.adapters)

    def test_shared_writes_and_bounded_replay(self):
        class LogSleep(LightSleep):
            def __call__(self, wake, slot, reason, *, row, records):
                before = wake.working.adapters.clone()
                result = super().__call__(wake, slot, reason, row=row, records=records)
                before[row, slot] = wake.working.adapters[row, slot]
                torch.testing.assert_close(wake.working.adapters, before)
                order.append((row, reason))
                return result

        order = []
        self.block.fallback_logit.data.fill_(25.)
        wake = WakeController(self.model, sleep=LogSleep(interval=3, require_gain=False,
                                                        max_forgetting=10.), replay_size=2)
        result = run_batch(wake, prepare_batch(wake, self.t, self.k), DeepSleep())
        self.assertEqual(order, [(1, 'end'), (0, 'periodic'), (2, 'periodic'),
                                 (2, 'end'), (0, 'end')])
        self.assertEqual(len(wake.anchors[0]), 2)
        self.assertTrue(all(o.mark > 0 and o.p_before is None for o in wake.anchors[0]))
        self.assertEqual(result['light_writes'] + result['light_rejections'], len(order))
        self.assertEqual(wake.usage.tolist(), [12, 0, 0, 0])


if __name__ == '__main__':
    unittest.main()
