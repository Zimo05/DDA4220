import copy
import io
import json
import math
import tempfile
import unittest
from pathlib import Path

import torch
import torch.nn.functional as F

import Utils
from Online import evaluate, load_model, run_stream
from transformer.Models import Transformer
from transformer.Sleep import DeepSleep, LightSleep
from transformer.Wake import WakeController


def small_model(rnn=0, wsrb=True):
    m = Transformer(3, d_model=12, d_inner=24, d_rnn=rnn, n_layers=2,
                    n_head=2, d_k=5, d_v=4, dropout=.2, rank=3, slots=3, wsrb=wsrb)
    if wsrb:
        with torch.no_grad():
            b = m.encoder.layer_stack[-1].pos_ffn
            b.S.normal_(std=.05)
            b.E.normal_(std=.1)
    return m.eval()


class OnlineTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(13)
        self.times = [0., .2, .4, 1., 1.3, 3.1, 3.2]
        self.marks = [2, 1, 3, 3, 1, 2, 3]

    def test_causal_integral_all_types_and_right_padding(self):
        m = small_model()
        with torch.no_grad():
            m.linear.weight.zero_()
            m.linear.bias.copy_(torch.tensor([1., 2., -1.]))
            m.alpha.zero_()
        rates = F.softplus(m.linear.bias)
        times = torch.tensor([[0., 2., 5., 0.]])
        marks = torch.tensor([[1, 3, 2, 0]])
        h, _ = m(marks, times)
        expected = torch.tensor([2*rates.sum()-rates[2].log(), 3*rates.sum()-rates[1].log(), 0.])
        loss = Utils.causal_nll(m, h[:, :-1], times, marks)
        torch.testing.assert_close(loss[0], expected)
        events, integrals = Utils.log_likelihood(m, h, times, marks)
        torch.testing.assert_close(integrals-events, loss.sum(-1))

    def test_cached_forecasts_equal_batch_conditionals(self):
        for rnn in (0, 7):
            m = small_model(rnn)
            t, k = torch.tensor([self.times]), torch.tensor([self.marks])
            h, (types, gaps), read = m(k, t, return_memory=True)
            reference = Utils.causal_nll(m, h[:, :-1], t, k)
            w = WakeController(m, lr=0.)
            with torch.no_grad():
                for i, (time, mark) in enumerate(zip(self.times, self.marks)):
                    scored = w.step(time, mark, end=i==len(self.marks)-1)
                    if i == 0:
                        self.assertIsNone(scored)
                        continue
                    torch.testing.assert_close(scored['logits'], m.linear(h[0,i-1]))
                    torch.testing.assert_close(scored['weights'], read.weights[0,i-1])
                    torch.testing.assert_close(scored['type_logits'], types[0,i-1])
                    self.assertAlmostEqual(scored['gap'], gaps[0,i-1,0].item(), places=5)
                    self.assertAlmostEqual(scored['nll'], reference[0,i-1].item(), places=5)

    def test_only_previous_slot_changes_gate_and_clipping(self):
        m = small_model()
        before = copy.deepcopy(m.state_dict())
        w = WakeController(m, lr=.2, clip=.001, gamma=2., bias=-.25)
        w.step(0., 1)
        issued = w.predict()
        slot = issued['slot']
        first = w.step(2., 2)
        torch.testing.assert_close(first['logits'], issued['logits'], rtol=0, atol=0)
        self.assertEqual(first['surprise'], 0)
        self.assertAlmostEqual(first['gate'], 1/(1+math.exp(.25)))
        self.assertGreater(first['grad_norm'], w.clip)
        self.assertAlmostEqual(first['update_norm'], w.lr*w.clip*first['gate'], places=8)
        changed = w.working.adapters[0].flatten(1).norm(dim=1).nonzero().flatten()
        self.assertEqual(changed.tolist(), [slot])
        second = w.step(2.1, 3, end=True)
        z = (second['nll']-first['nll'])/(1+1e-6)
        self.assertAlmostEqual(second['surprise'], z)
        self.assertAlmostEqual(second['gate'], 1/(1+math.exp(.25-2*z)), places=6)
        self.assertTrue(all(not p.requires_grad and p.grad is None for p in m.parameters()))
        self.assertTrue(all(torch.equal(v, m.state_dict()[key]) for key, v in before.items()))
        self.assertFalse(w.working.adapters.requires_grad)

    def test_future_observation_cannot_change_issued_prediction(self):
        m = small_model()
        a, b = WakeController(m), WakeController(copy.deepcopy(m))
        for t, k in zip(self.times[:3], self.marks[:3]):
            a.step(t, k)
            b.step(t, k)
        left, right = a.step(.5, 1), b.step(10., 3)
        for key in ('logits', 'weights', 'type_logits'):
            torch.testing.assert_close(left[key], right[key], rtol=0, atol=0)
        self.assertNotEqual(left['nll'], right['nll'])
        self.assertFalse(torch.equal(a.working.adapters, b.working.adapters))

    def test_light_formula_fallback_and_rollback(self):
        for fraction in (0., .35, 1.):
            w = WakeController(small_model(), lr=.5)
            w.block.fallback_logit.fill_(20.)
            w.step(0., 1)
            w.step(1., 2, end=True)
            e, p = w.block.E.clone(), w.working.adapters[0].clone()
            self.assertGreater(p[0].norm(), 0)
            # Explicit in-sample ablation exercises the original transfer formula.
            report = LightSleep(fraction, validation_size=0)(w, 0)
            torch.testing.assert_close(w.block.E[0], e[0] + fraction * p[0])
            torch.testing.assert_close(w.working.adapters[0,0], (1-fraction) * p[0])
            self.assertTrue(torch.equal(e[1:], w.block.E[1:]))
            self.assertLess(report['max_logit_error'], 2e-6)
        w = WakeController(small_model())
        w.step(0., 1)
        slot = w.step(.5, 2, end=True)['slot']
        e, p = w.block.E.clone(), w.working.adapters.clone()
        report = LightSleep(0., require_gain=True)(w, slot)
        self.assertEqual(report['status'], 'rejected')
        self.assertTrue(torch.equal(e, w.block.E))
        self.assertTrue(torch.equal(p, w.working.adapters))

    def test_light_switch_targets_outgoing_slot_and_periodic_end(self):
        w = WakeController(small_model(), sleep=LightSleep(fraction=1., interval=2))
        w.block.fallback_logit.fill_(20.)
        w.step(0., 1)
        before = w.block.E.clone()
        # Force a switch only for the incoming context.
        w.block.fallback_logit.fill_(-20.)
        scored = w.step(.5, 2)
        self.assertNotEqual(w.predict()['slot'], 0)
        self.assertEqual(scored['light']['reason'], 'switch')
        self.assertEqual(scored['light']['slot'], 0)
        self.assertEqual(scored['light']['decision'], 'no_candidate')
        self.assertTrue(torch.equal(before, w.block.E))
        self.assertGreater(w.working.adapters[0, 0].norm(), 0.)
        w.reset_stream()
        w.block.fallback_logit.fill_(20.)
        w.step(0., 1)
        self.assertIsNone(w.step(.1, 2)['light'])
        self.assertEqual(w.step(.3, 2)['light']['reason'], 'periodic')
        self.assertEqual(w.step(.5, 2, end=True)['light']['reason'], 'end')
        self.assertIsNone(w.end_stream())

    def test_validation_feedback_changes_decision_but_not_candidate(self):
        model = small_model()
        costs = []
        for mark, penalty, expected in ((1, 1e-4, 'written'), (2, 1e-4, 'rejected'),
                                        (1, 100., 'rejected')):
            w = WakeController(copy.deepcopy(model), lr=.5)
            w.block.fallback_logit.fill_(20.)
            w.step(0., 1)
            w.step(1., 1)
            proposal = .5 * w.working.adapters[0, 0].clone()
            w.step(2., mark, end=True)
            e, p = w.block.E.clone(), w.working.adapters.clone()
            validation = w.replay[0][-1]
            baseline = w.replay_scores([validation])[2].item()
            report = LightSleep(lambda_write=penalty)(w, 0)
            costs.append(report['write_cost'])
            self.assertAlmostEqual(report['episodic_nll_before'], baseline, places=5)
            self.assertAlmostEqual(report['utility'], report['local_gain'] - penalty * costs[-1])
            self.assertEqual(report['status'], expected)
            self.assertTrue(all(obs.p_before is None for obs in w.anchors[0]))
            if expected == 'written':
                torch.testing.assert_close(w.block.E[0], e[0] + proposal)
                torch.testing.assert_close(w.working.adapters[0, 0], p[0, 0] - proposal)
                torch.testing.assert_close(w.block.E + w.working.adapters[0], e + p[0])
            else:
                self.assertEqual(report['decision'], 'nonpositive_utility')
                self.assertEqual(report['local_gain'] > 0, penalty == 100.)
                self.assertTrue(torch.equal(w.block.E, e))
                self.assertTrue(torch.equal(w.working.adapters, p))
                self.assertEqual(report['episodic_nll_before'], report['episodic_nll_after'])
        self.assertEqual(len(set(costs)), 1)

    def test_invalid_admission_parameters(self):
        for options in (dict(validation_size=-1), dict(validation_size=.5),
                        dict(lambda_interf=-1.), dict(lambda_write=float('nan')),
                        dict(max_forgetting=float('inf'))):
            with self.assertRaises(ValueError):
                LightSleep(**options)

    def test_deep_weighted_center_includes_every_slot(self):
        for rnn in (0, 5):
            w = WakeController(small_model(rnn))
            self.assertEqual(DeepSleep()(w)['status'], 'empty')
            w.usage.copy_(torch.tensor([1, 2, 0, 3]))
            w.working.adapters.normal_()
            b = w.block
            s, e, p, keys = b.S.clone(), b.E.clone(), w.working.adapters.clone(), b.keys.clone()
            c = (e[0]+2*e[1]+3*e[3])/6
            report = DeepSleep(.6)(w, (self.times, self.marks))
            torch.testing.assert_close(b.S, s+.6*c)
            torch.testing.assert_close(b.E, e-.6*c)
            self.assertTrue(torch.equal(w.working.adapters, p))
            self.assertTrue(torch.equal(b.keys, keys))
            self.assertLess(report['max_logit_error'], 2e-6)
            self.assertAlmostEqual(report['full_nll_before'], report['full_nll_after'], places=5)
            self.assertTrue(math.isfinite(report['semantic_gain']))
            DeepSleep(1.)(w)
            torch.testing.assert_close((b.E[0]+2*b.E[1]+3*b.E[3])/6, torch.zeros_like(s))

    def test_semantic_only_bypasses_episodic_and_working(self):
        m = small_model(6)
        t, k = torch.tensor([self.times]), torch.tensor([self.marks])
        semantic, _ = m(k, t, semantic_only=True)
        full, _ = m(k, t)
        self.assertFalse(torch.equal(full, semantic))
        with torch.no_grad():
            m.encoder.layer_stack[-1].pos_ffn.E.zero_()
        torch.testing.assert_close(m(k, t)[0], semantic)

    def test_open_interval_guards_and_reset(self):
        w = WakeController(small_model())
        w.step(.4, 1)
        with self.assertRaises(RuntimeError):
            DeepSleep()(w)
        with self.assertRaises(RuntimeError):
            LightSleep()(w, 0)
        for t, k in ((.3, 2), (.6, 0), (.7, 4), (float('nan'), 2)):
            with self.assertRaises(ValueError):
                w.step(t, k)
        self.assertEqual(w.transitions, 0)
        w.step(.4, 2, end=True)
        w.reset_stream()
        self.assertEqual(w.usage.sum(), 1)
        self.assertEqual(w.working.adapters.count_nonzero(), 0)
        self.assertIsNone(w.mean)
        self.assertIsNone(w.ema)
        self.assertTrue(all(kv is None for kv in w.cache))

    def test_full_cycle_trace_checkpoint_and_baseline(self):
        seq = [dict(time_since_start=t, type_event=k-1) for t,k in zip(self.times,self.marks)]
        for mode in ('frozen', 'wake', 'light', 'full'):
            m = small_model(5, wsrb=mode != 'frozen')
            log = io.StringIO()
            w, stats = evaluate(m, [seq, seq], log=log, mode=mode)
            rows = [json.loads(line) for line in log.getvalue().splitlines()]
            self.assertEqual(stats['transitions'], 12)
            self.assertEqual(stats['deep_sleeps'], 2 if mode=='full' else 0)
            attempts = [row['light'] for row in rows if row.get('light')]
            self.assertEqual(bool(attempts), mode in ('light', 'full'))
            self.assertEqual(stats['light_writes'], sum(a['status']=='written' for a in attempts))
            self.assertEqual(stats['light_rejections'], sum(a['status']=='rejected' for a in attempts))
            for attempt in attempts:
                if attempt['status'] == 'written':
                    self.assertGreater(attempt['utility'], 0.)
            self.assertAlmostEqual(stats['nll'], sum(r.get('nll',0) for r in rows)/12)
            self.assertTrue(w.closed)
            with tempfile.TemporaryDirectory() as temp:
                path = Path(temp)/'end.pt'
                torch.save(m.state_dict(), path)
                restored = load_model(path, heads=2)
                for key, value in m.state_dict().items():
                    self.assertTrue(torch.equal(value, restored.state_dict()[key]))

    def test_end_to_end_default_16_transition_schedule(self):
        w = WakeController(small_model(), sleep=LightSleep())
        w.block.fallback_logit.fill_(20.)
        events = []
        summary = run_stream(w, list(range(19)), [1]*19, DeepSleep(), events.append)
        self.assertEqual(summary['transitions'], 18)
        self.assertEqual([row['event'] for row in events if row['light']], [16,18])
        first = events[15]['light']
        self.assertEqual((first['construction_count'], first['validation_count']), (12, 4))
        self.assertEqual(first['status'], 'written')
        self.assertGreater(first['utility'], 0.)
        self.assertEqual(summary['deep']['status'], 'consolidated')
        self.assertEqual(w.usage.sum(), 18)


if __name__ == '__main__':
    unittest.main()
