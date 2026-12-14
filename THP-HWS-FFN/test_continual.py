import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from Continual import Benchmark, online_pass, pair, parser, read_sequences, restore, run, score
from transformer.Batch import batches, train_batch
from transformer.Models import ProjectionFeatures
from transformer.Sleep import admit_batch
from Utils import causal_nll


class ContinualTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        tasks = []
        for task in range(2):
            folder = self.root / f'task_{task:02d}'
            folder.mkdir()
            splits = {}
            for split in ('train', 'validation', 'test'):
                path = folder / f'{split}.csv'
                splits[split] = str(path.relative_to(self.root))
                with path.open('w', newline='') as handle:
                    writer = csv.writer(handle)
                    writer.writerow(['event_times', 'event_types'])
                    for n in (12, 9):
                        writer.writerow([json.dumps([i/3 for i in range(n)]),
                                         json.dumps([(i+task) % 3 for i in range(n)])])
            tasks.append(dict(task_id=task, stage_label=str(task), splits=splits))
        manifest = dict(benchmark_id='CL-core-v2', num_tasks=2, tasks=tasks, event_dim=3,
                        first_seen={'A': 0}, anchors=[dict(regime_id='A',
                            evaluation_scope='persistent', path=tasks[0]['splits']['test'])])
        self.manifest = self.root / 'benchmark_manifest.json'
        self.manifest.write_text(json.dumps(manifest))

    def execute(self, name, *flags):
        args = parser().parse_args(['--device', 'cpu', '--data', str(self.root),
                                    '--out', str(self.root/name), '--epochs', '1',
                                    '--width', '8', '--layers', '1', '--rank', '2',
                                    '--slots', '4', '--window', '4', '--validation-size', '1',
                                    '--passes', '2', *flags])
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            return run(args)

    def test_full_rank_sweep_uses_one_backbone_width(self):
        for rank in (2, 4, 6, 8, 16):
            with self.subTest(rank=rank):
                args = parser().parse_args(['--data', str(self.root), '--device', 'cpu',
                                            '--out', str(self.root / f'rank_{rank}'),
                                            '--rank', str(rank), '--epochs', '1', '--until', '0'])
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    run(args)
                state = torch.load(args.out/'checkpoint/task_00_best.pt', weights_only=True)
                projection = 'model.encoder.layer_stack.3.pos_ffn.w_2.'
                self.assertEqual(state['wake'][projection+'U'].shape, (128, rank))
                self.assertEqual(state['wake'][projection+'V'].shape, (512, rank))

    def test_projector_rank(self):
        self.execute('rank3', '--projector-rank', '3', '--until', '0')
        path = self.root/'rank3'/'checkpoint'/'task_00_best.pt'
        state = torch.load(path, weights_only=True)
        self.assertEqual(state['config']['rank'], 3)
        mem = 'model.encoder.layer_stack.0.pos_ffn.w_2.'
        self.assertEqual(state['wake'][mem+'U'].shape, (8, 3))
        self.assertEqual(state['wake'][mem+'V'].shape, (32, 3))
        self.assertEqual(state['wake'][mem+'C_wm'].shape, (3, 3))
        with self.assertRaisesRegex(ValueError, 'Checkpoint projector rank'):
            self.execute('mismatch', '--resume', str(path), '--rank', '2')
        with self.assertRaisesRegex(ValueError, 'Checkpoint d_model'):
            self.execute('wrong_width', '--resume', str(path), '--rank', '3', '--width', '128')
        with self.assertRaisesRegex(ValueError, 'Output folder'):
            self.execute('dmodel_128/rank_2')

    def test_csv(self):
        data = Benchmark(self.root)
        self.assertEqual(pair(data.split(0, 'train')[0])[1][:3], [1, 2, 3])
        path = self.root / 'bad.csv'
        for times, marks in [('[1,0]', '[1,2]'), ('[0,1]', '[0,3]'), ('[0,1]', '[1]')]:
            with path.open('w', newline='') as handle:
                csv.writer(handle).writerows([['event_times', 'event_types'], [times, marks]])
            with self.assertRaisesRegex(ValueError, 'bad.csv:2'):
                read_sequences(path, 3)

    def _initial(self):
        self.execute('initial', '--until', '0')
        state = torch.load(self.root/'initial/checkpoint/task_00_best.pt', weights_only=True)
        return state, SimpleNamespace(**state['config']), Benchmark(self.root).split(1, 'train')

    def test_parallel_scoring_matches_scalar_windows(self):
        state, cfg, streams = self._initial()
        wake, _ = restore(state, 3, cfg, 'cpu')
        # Include a hierarchy, empty slots, short prefixes and a partial last batch.
        wake.parents[0] = 0
        wake.centers[0].normal_()
        wake.branches[0].normal_(std=.03)
        wake.owner[:2] = torch.tensor([1, 2])
        wake.count[:2] = 1
        wake.memory.C_epi[:2].normal_(std=.05)
        streams = streams + [streams[0][:2]]
        zero = torch.zeros_like(wake.memory.C_wm)
        losses, errors, hits = [], [], []
        with torch.no_grad():
            for stream in streams:
                t, k = map(torch.tensor, pair(stream))
                for i in range(1, len(t)):
                    h, logits, gap, *_ = wake._predict(t[:i], k[:i], zero, zero)
                    losses.append(causal_nll(wake.model, h, t[None, i-1:i+1], k[None, i-1:i+1]).item())
                    errors.append((gap - (t[i] - t[i-1])).item())
                    hits.append(int(logits.argmax() == k[i]-1))
        stats = score(wake, streams, batch_size=2)
        self.assertEqual(stats['transitions'], len(losses))
        self.assertAlmostEqual(stats['nll'], sum(losses)/len(losses), places=5)
        self.assertAlmostEqual(stats['mae'], sum(map(abs, errors))/len(errors), places=5)
        self.assertAlmostEqual(stats['accuracy'], sum(hits)/len(hits))

    def test_independent_fast_weights_and_padding(self):
        state, cfg, streams = self._initial()
        # Before the first candidate, the batched loss must match independent
        # single-stream Wake runs starting from the same persistent memory.
        short = [streams[0][:4], streams[1][:2]]
        expected = 0.
        for stream in short:
            single, _ = restore(state, 3, cfg, 'cpu')
            for t, k in zip(*pair(stream)):
                result = single.step(t, k)
                if result is not None:
                    expected += result['nll'].item()
        wake, sleep = restore(state, 3, cfg, 'cpu')
        before = wake.clock.item()
        loss, n, writes = train_batch(wake, *next(batches(wake, short, 2)))
        self.assertEqual(n, 4)
        self.assertAlmostEqual(loss.item(), expected, places=5)
        self.assertFalse(writes)
        self.assertEqual(wake.clock.item() - before, n)
        stats = online_pass(wake, sleep, streams + short[:1], batch_size=2)
        self.assertEqual(stats['transitions'], 22)
        self.assertEqual(sum(stats['light'].values()), 2)
        self.assertEqual(sum(stats['deep'].values()), 2)
        serial = online_pass(wake, sleep, short, batch_size=1)
        self.assertEqual(sum(serial['deep'].values()), 2)

    def test_projection_and_gradient_match_full_forward(self):
        state, cfg, streams = self._initial()
        wake, _ = restore(state, 3, cfg, 'cpu')
        t, k, _ = next(batches(wake, streams, 2))
        features = wake.model.encode_before_projection(k[:, :-1], t[:, :-1])
        self.assertEqual(features.projected.shape, (2, 11, 2))
        core = torch.randn(2, 2, 2, requires_grad=True)
        h = wake.model.apply_memory(features, core)
        expected = wake._run(t[:, :-1], k[:, :-1], core)[0]
        torch.testing.assert_close(h, expected)
        grad, = torch.autograd.grad(causal_nll(wake.model, h, t, k).sum(), core)
        for i in range(len(t)):
            row = core[i].detach().requires_grad_()
            h0 = wake._run(t[i, :-1], k[i, :-1], row)[0]
            g, = torch.autograd.grad(causal_nll(wake.model, h0, t[i:i+1], k[i:i+1]).sum(), row)
            torch.testing.assert_close(grad[i], g)
        x = torch.randn(2, 7, cfg.width*4)
        torch.testing.assert_close(wake.memory(x, core),
                                   torch.stack([wake.memory(x[i], core[i]) for i in range(2)]))
        self.assertEqual(wake.memory.C_wm.shape, (2, 2))

    def test_padding_freezes_state_and_bank(self):
        state, cfg, streams = self._initial()
        wake, _ = restore(state, 3, cfg, 'cpu')
        t, k, cached = next(batches(wake, [streams[0][:4], streams[1][:2]], 2))
        valid, features, context = cached
        local = wake.new_batch(t, k)
        bank = {key: value.clone() for key, value in wake.state_dict().items()}
        for i in range(3):
            idx = torch.tensor([i, 3])
            step = ProjectionFeatures(*(x[idx] for x in features))
            loss, _ = wake.step_batch(local, i, step, context[idx])
            current = [getattr(local, attr)[1].clone() for attr in
                       ('C_wm', 'grad_ema', 'mean', 'var', 'steps', 'alpha')]
            if i == 0:
                saved = current
            else:
                self.assertEqual(loss[1].item(), 0.)
                self.assertTrue(all(torch.equal(a, b) for a, b in zip(current, saved)))
        self.assertTrue(torch.equal(local.steps, valid.sum(1)))
        self.assertTrue(all(torch.equal(wake.state_dict()[key], v) for key, v in bank.items()))

    def test_ordered_admission_uses_live_bank(self):
        state, cfg, streams = self._initial()
        wake, _ = restore(state, 3, cfg, 'cpu')
        t, k, _ = next(batches(wake, streams, 2))
        local = wake.new_batch(t, k)
        local.steps.copy_(k.ne(0).sum(1) - 1)
        wake.count.zero_()
        wake.write.weight.zero_()
        # First row creates the only slot. The second can now merge into it.
        wake.write.bias.copy_(torch.tensor([2., 3., 1., 0.]))
        q = torch.ones(2, wake.keys.size(1))
        gains = {cfg.validation_size: (torch.ones(2), torch.ones(2))}
        actions = admit_batch(wake, local, torch.arange(2), torch.tensor([4, 4]),
                              torch.zeros_like(local.C_wm), q, torch.ones(2), gains)
        self.assertEqual(actions, {'create': 1, 'merge': 1})
        self.assertEqual(wake.count[0], 2)

    def test_time_steps_parallel_and_reuse_frozen_features(self):
        state, cfg, streams = self._initial()
        wake, _ = restore(state, 3, cfg, 'cpu')
        short = [streams[i % 2][:4] for i in range(32)]
        with patch.object(wake.model, 'encode_before_projection',
                          wraps=wake.model.encode_before_projection) as encoder:
            batch = next(batches(wake, short, 32))
            self.assertEqual(encoder.call_count, 1)
            with patch.object(torch.autograd, 'grad', wraps=torch.autograd.grad) as grads:
                for _ in range(2):
                    _, count, _ = train_batch(wake, *batch)
                    self.assertEqual(count, 96)
                self.assertEqual(grads.call_count, 6)
            self.assertEqual(encoder.call_count, 1)

    def test_continual_resume_and_read_only(self):
        rows = self.execute('full')
        self.assertEqual([len(row['tests']) for row in rows], [1, 2])
        self.assertEqual(rows[1]['train']['transitions'], 19)
        self.assertEqual(sum(rows[1]['train']['deep'].values()), 1)
        self.assertEqual(sum(rows[1]['train']['light'].values()), 1)
        check = self.root/'full'/'checkpoint'
        source = str(check/'task_00_best.pt')
        self.assertEqual(rows, self.execute('second', '--resume', source))
        self.assertEqual(rows[0], self.execute('eval', '--resume', source, '--eval-only'))
        self.assertFalse((self.root/'eval').exists())
        best = torch.load(check/'task_01_best.pt', weights_only=True)
        last = torch.load(check/'task_01_last.pt', weights_only=True)
        self.assertLessEqual(best['validation']['nll'], last['validation']['nll'])
        wake, _ = restore(best, 3, SimpleNamespace(**best['config']), 'cpu')
        self.assertTrue(wake.memory.C_wm.requires_grad)
        self.assertFalse(wake.retrieval.requires_grad)
        data = Benchmark(self.root)
        self.assertEqual(score(wake, data.split(1, 'test')), rows[1]['tests'][1])
        self.assertEqual(score(wake, data.split(1, 'validation')), rows[1]['validation'])
        self.assertTrue(all(torch.equal(t, best['wake'][k]) for k,t in wake.state_dict().items()))
        with self.assertRaises(FileExistsError):
            self.execute('full', '--resume', source)
        self.manifest.write_text(self.manifest.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'manifest'):
            self.execute('bad', '--resume', source)


if __name__ == '__main__':
    unittest.main()
