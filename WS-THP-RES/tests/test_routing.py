"""Regression tests for E/P routing during and after a Light Sleep transfer."""
from dataclasses import replace
import copy
import unittest

import torch

from transformer.Models import Transformer
from transformer.Sleep import LightSleep
from transformer.Wake import Observation, WakeController
from transformer.WSRB import WakeSleepResidualBlock, WorkingMemory


def controller(rnn=0):
    model = Transformer(3, d_model=12, d_inner=24, d_rnn=rnn, n_layers=2,
                        n_head=2, d_k=5, d_v=4, rank=3, slots=2, temperature=1.)
    return WakeController(model, replay_size=3)


class RoutingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(20)

    @torch.no_grad()
    def test_nonwinning_and_fallback_contexts_survive_transfer(self):
        b = WakeSleepResidualBlock(3, 6, 0, rank=2, slots=2, rho=0, temperature=1.).eval()
        b.keys.copy_(torch.eye(3)[:2])
        w = WorkingMemory(b, 1)
        w.adapters.normal_()
        x = torch.tensor([[[1., 0., 0.], [0., 1., 0.], [-1., -1., 0.]]])
        h, r = b(x, working=w, return_memory=True)
        self.assertEqual(r.active.tolist(), [[1, 2, 0]])
        for slot in (1, 0, 2):
            p = w.adapters[0, slot]
            b.E[slot].add_(p, alpha=.5)
            p.mul_(.5)
            after, read = b(x, working=w, return_memory=True)
            torch.testing.assert_close(read.episodic + read.working, r.episodic + r.working)
            torch.testing.assert_close(h, after, rtol=0, atol=1e-6)

    def test_streaming_reads_every_slot_but_updates_only_the_winner(self):
        for rnn in (0, 5):
            wake = controller(rnn)
            wake.working.adapters.normal_(std=.3)
            before = wake.working.adapters.clone()
            marks = torch.tensor([[2, 3, 1, 2]])
            times = torch.tensor([[0., .9, 1.4, 2.]])
            hidden, _ = wake.model(marks, times, working=wake.working)
            wake.lr = 0.
            for i in range(4):
                wake.step(times[0, i], marks[0, i])
                torch.testing.assert_close(wake.predict()['logits'], wake.model.linear(hidden[0, i]))
            a = wake.predict()['slot']
            wake.lr = .01
            wake.step(3., 1, end=True)
            changed = (wake.working.adapters - before).flatten(2).norm(dim=-1)
            self.assertEqual(torch.where(changed[0] > 0)[0].tolist(), [a])

    def test_replay_matches_individual_projections_including_lstm(self):
        for rnn in (0, 5):
            wake = controller(rnn)
            wake.working.adapters.normal_()
            observations = []
            for i in range(5):
                record = wake.step(float(i), (i % 3) + 1, end=i == 4)
                if record:
                    observations.append(wake.replay[record['slot']][-1])
            hidden, logits, loss = wake.replay_scores(observations)
            for i, obs in enumerate(observations):
                ctx = obs.context
                ref, _ = wake.project(ctx, wake.working.adapters[0, ctx.slot])
                persistent, _ = wake.project(ctx)
                torch.testing.assert_close(hidden[i], ref)
                torch.testing.assert_close(logits[i], wake.model.linear(ref))
                torch.testing.assert_close(loss[i], wake.interval_nll(wake.model.linear(persistent), obs))

    def test_reject_write_that_improves_a_but_harms_b_after_reset(self):
        wake = controller()
        # Store a past B-winner example across a sequence boundary.
        context = wake._context(torch.tensor(0.), torch.tensor(1))
        b = replace(context, weights=torch.tensor([[[.1, .35, .55]]]), slot=2)
        past = Observation(b, torch.tensor(1.), torch.tensor(2))
        wake.anchors[2].append(past)
        wake.reset_stream()
        a = replace(context, weights=torch.tensor([[[.1, .55, .35]]]), slot=1)
        current = Observation(a, torch.tensor(.2), torch.tensor(1))

        # Opposite directional derivatives guarantee a genuine conflicting candidate.
        def unit_gradient(obs):
            wake.block.E.requires_grad_(True)
            hidden, _ = wake.project(obs.context)
            loss = wake.interval_nll(wake.model.linear(hidden), obs)
            grad, = torch.autograd.grad(loss, wake.block.E)
            wake.block.E.requires_grad_(False)
            return grad[1] / grad[1].norm()

        p = .02 * (unit_gradient(past) - unit_gradient(current))
        wake.replay[1].append(replace(current, p_before=p))
        wake.working.adapters[0, 1].copy_(p)
        old_e, old_p = wake.block.E.clone(), wake.working.adapters.clone()
        # With the hard limit relaxed, only the soft interference penalty differs.
        free = LightSleep(max_forgetting=1., lambda_interf=0.)(copy.deepcopy(wake), 1)
        costly = LightSleep(max_forgetting=1., lambda_interf=1e4)(copy.deepcopy(wake), 1)
        self.assertEqual(free['status'], 'written')
        self.assertEqual(costly['decision'], 'nonpositive_utility')
        self.assertAlmostEqual(free['utility'] - costly['utility'], 1e4 * costly['interference'])
        report = LightSleep(max_forgetting=0.)(wake, 1)
        self.assertLess(report['candidate_nll'], report['episodic_nll_before'])
        self.assertGreater(report['anchor_nll_delta'][2], 0.)
        self.assertEqual(report['interference'], report['anchor_nll_delta'][2])
        self.assertEqual(report['decision'], 'forgetting_limit')
        self.assertEqual(report['status'], 'rejected')
        self.assertEqual(report['checked_contexts'], 2)
        self.assertTrue(torch.equal(wake.block.E, old_e))
        self.assertTrue(torch.equal(wake.working.adapters, old_p))

    def test_partial_transfer_with_shared_weights_and_bounded_anchors(self):
        wake = controller(4)
        sleep = LightSleep(fraction=.4, require_gain=False, max_forgetting=1.)
        wake.working.adapters.normal_(std=.1)
        ctx = wake._context(torch.tensor(0.), torch.tensor(1))
        # Include a different winner and fallback in the cross-context replay.
        for slot in (0, 2):
            probs = torch.full((1, 1, 3), .25)
            probs[0, 0, slot] = .5
            obs = Observation(replace(ctx, weights=probs, slot=slot), torch.tensor(.3), torch.tensor(3))
            wake.anchors[slot].append(obs)
        ctx = replace(ctx, slot=1, weights=torch.tensor([[[.2, .6, .2]]]))
        obs = Observation(ctx, torch.tensor(.2), torch.tensor(1))
        before = wake.block.E + wake.working.adapters[0]
        for _ in range(5):
            wake.replay[1].append(replace(obs, p_before=wake.working.adapters[0, 1].clone()))
            report = sleep(wake, 1)
            self.assertEqual(report['status'], 'written')
            self.assertIn(0, report['anchor_nll_delta'])
            self.assertIn(2, report['anchor_nll_delta'])
            self.assertLess(report['max_logit_error'], 1e-6)
        self.assertEqual(len(wake.anchors[1]), wake.replay_size)
        torch.testing.assert_close(wake.block.E + wake.working.adapters[0], before)


if __name__ == '__main__':
    unittest.main()
