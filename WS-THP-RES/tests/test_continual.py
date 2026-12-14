import contextlib
import csv
import io
import json
import pickle
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from Continual import Benchmark, parser, run, score
from Online import load_model, run_stream
from transformer.Batch import prepare_batch, run_batch
from preprocess.Dataset import get_dataloader, load_split, read_sequences


class ContinualTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.data = self.root / 'data'
        tasks = []
        for i in range(3):
            directory = self.data / f'task_{i:02d}'
            directory.mkdir(parents=True)
            splits = {}
            for split, name in [('train', 'train'), ('validation', 'val'), ('test', 'test')]:
                path = directory / f'{name}.csv'
                splits[split] = str(path.relative_to(self.data))
                with path.open('w', newline='') as f:
                    writer = csv.writer(f)
                    writer.writerow(['event_times', 'event_types'])
                    writer.writerow(['[0.2,0.5,1,2,3]', json.dumps([0, i, 2, i, 0])])
                    writer.writerow(['[1,1.2,1.6]', '[1,0,2]'])
            tasks.append(dict(task_id=i, stage_label=f'stage{i}', splits=splits))
        manifest = dict(benchmark_id='CL-core-v2', num_tasks=3, tasks=tasks, event_dim=3,
                        first_seen={'A': 0, 'X': 1},
                        anchors=[dict(regime_id='A', evaluation_scope='persistent',
                                      path=tasks[0]['splits']['test']),
                                 dict(regime_id='X', evaluation_scope='diagnostic_only',
                                      path=tasks[1]['splits']['test'])])
        self.manifest = self.data / 'benchmark_manifest.json'
        self.manifest.write_text(json.dumps(manifest))

    def execute(self, name, *extra):
        args = parser().parse_args(['--data', str(self.data), '--out', str(self.root/name),
                                    '--device', 'cpu', '--width', '12', '--heads', '2',
                                    '--layers', '1', '--rank', '3', '--slots', '2',
                                    '--epochs', '2', '--passes', '2', *extra])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return run(args)

    def test_batch_size_selects_wake_and_reuses_only_frozen_features(self):
        with patch('Continual.prepare_batch', wraps=prepare_batch) as prepare, \
                patch('Continual.run_batch', wraps=run_batch) as batched, \
                patch('Continual.run_stream', side_effect=AssertionError):
            history = self.execute('batched', '--until', '1')
        self.assertEqual(prepare.call_count, 1)
        self.assertEqual(batched.call_count, 2)
        self.assertEqual(history[1]['train']['transitions'], 6)
        ck = self.root/'batched/checkpoint/task_01_best.pt'
        self.assertEqual(torch.load(ck, weights_only=True)['config']['batch_size'], 16)
        with patch('Continual.run_stream', wraps=run_stream) as serial:
            self.execute('serial', '--resume', str(ck), '--batch-size', '1')
        self.assertEqual(serial.call_count, 4)

    def test_projector_rank(self):
        self.execute('rank5', '--projector-rank', '5', '--until', '0')
        path = self.root/'rank5'/'checkpoint'/'task_00_best.pt'
        state = torch.load(path, weights_only=True)
        self.assertEqual(state['config']['rank'], 5)
        block = 'encoder.layer_stack.0.pos_ffn.'
        self.assertEqual(state['model'][block+'A.weight'].shape, (5, 48))
        self.assertEqual(state['model'][block+'S'].shape, (12, 5))
        self.assertEqual(state['model'][block+'E'].shape, (3, 12, 5))
        with self.assertRaisesRegex(ValueError, 'Checkpoint projector rank'):
            self.execute('mismatch', '--resume', str(path), '--rank', '3')

    def test_zero_based_marks_padding_and_dev_mapping(self):
        seq, dim = load_split(self.data/'task_00', 'dev')
        self.assertEqual(dim, 3)
        _, gaps, marks = next(iter(get_dataloader(seq, 2, shuffle=False)))
        self.assertEqual(marks.tolist(), [[1, 1, 3, 1, 1], [2, 1, 3, 0, 0]])
        torch.testing.assert_close(gaps[0], torch.tensor([.2, .3, .5, 1., 1.]))
        with (self.root/'dev.pkl').open('wb') as f:
            pickle.dump(dict(dim_process=3, dev=seq), f)
        self.assertEqual(load_split(self.root, 'dev'), (seq, 3))

    def test_csv_validation(self):
        path = self.root/'bad.csv'
        for times, marks in [('[0,1]', '[1]'), ('[1,0]', '[0,1]'), ('[0,NaN]', '[0,1]'),
                             ('[0,1]', '[1,3]'), ('[0,1]', '[-1,2]'), ('[]', '[]')]:
            with path.open('w', newline='') as f:
                csv.writer(f).writerows([['event_times','event_types'], [times,marks]])
            with self.assertRaisesRegex(ValueError, 'bad.csv:2'):
                read_sequences(path, 3)

    def test_best_resume_and_read_only_scoring(self):
        full = self.execute('full')
        self.assertEqual([len(row['tests']) for row in full], [1, 2, 3])
        for row in full:
            self.assertEqual(row['seen_persistent_anchor_ll'], row['anchors']['A']['ll'])
        check = self.root/'full'/'checkpoint'
        for i in range(3):
            best, last = [torch.load(check/f'task_{i:02d}_{tag}.pt', weights_only=True,
                                     map_location='cpu') for tag in ('best', 'last')]
            self.assertLessEqual(best['validation']['nll'], last['validation']['nll'])
        self.assertTrue(any(best['replay']))
        source = str(check/'task_01_best.pt')
        resumed = self.execute('resumed', '--resume', source)
        self.assertEqual(full, resumed)
        loaded = torch.load(self.root/'resumed/checkpoint/task_02_best.pt', weights_only=True)
        for key, value in best['model'].items():
            self.assertTrue(torch.equal(loaded['model'][key], value), key)
        self.assertEqual(self.execute('eval', '--resume', source, '--eval-only'), full[1])
        self.assertFalse((self.root/'eval').exists())
        model = load_model(source)
        before = {k:v.clone() for k,v in model.state_dict().items()}
        score(model, Benchmark(self.data).split(0, 'test'), 2)
        self.assertTrue(all(torch.equal(t, before[k]) for k,t in model.state_dict().items()))
        with self.assertRaises(FileExistsError):
            self.execute('full')
        self.manifest.write_text(self.manifest.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'manifest'):
            self.execute('bad', '--resume', source)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda_online_and_offline(self):
        flags = ['--bf16'] if torch.cuda.is_bf16_supported() else []
        rows = self.execute('gpu', '--device', 'cuda', *flags)
        self.assertEqual(len(rows), 3)
        self.assertGreater(rows[1]['train']['transitions'], 0)


if __name__ == '__main__':
    unittest.main()
