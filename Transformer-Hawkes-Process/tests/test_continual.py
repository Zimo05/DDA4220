import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path

import torch

from Continual import Benchmark, build_model, online_pass, parser, run, score
from preprocess.Dataset import get_dataloader, read_sequences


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
                                    '--layers', '1', '--online-lr', '0.001',
                                    '--epochs', '2', '--passes', '2', *extra])
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            return run(args)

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
        self.assertEqual(best['train']['transitions'], 6)
        self.assertEqual(best['train']['online_nll'], full[2]['train']['online_nll'])
        self.assertAlmostEqual(full[1]['bwt_ll'], -full[1]['signed_forgetting_ll'])
        source = str(check/'task_01_best.pt')
        resumed = self.execute('resumed', '--resume', source)
        self.assertEqual(full, resumed)
        loaded = torch.load(self.root/'resumed/checkpoint/task_02_best.pt', weights_only=True)
        for key, value in best['model'].items():
            self.assertTrue(torch.equal(loaded['model'][key], value), key)
        self.assertEqual(self.execute('eval', '--resume', source, '--eval-only'), full[1])
        self.assertFalse((self.root/'eval').exists())
        model = build_model(3, best['config'], 'cpu')
        model.load_state_dict(best['model'])
        before = {k:v.clone() for k,v in model.state_dict().items()}
        score(model, Benchmark(self.data).split(0, 'test'), 2)
        self.assertTrue(all(torch.equal(t, before[k]) for k,t in model.state_dict().items()))
        with self.assertRaises(FileExistsError):
            self.execute('full')
        self.manifest.write_text(self.manifest.read_text() + '\n')
        with self.assertRaisesRegex(ValueError, 'manifest'):
            self.execute('bad', '--resume', source)

    def test_prequential_update_and_stream_reset(self):
        cfg = dict(width=12, heads=2, layers=1)
        model = build_model(3, cfg, 'cpu')
        seq = Benchmark(self.data).split(1, 'train')
        times, _, marks = next(iter(get_dataloader(seq, 2, shuffle=False, workers=0)))
        self.assertEqual(marks.tolist(), [[1, 2, 3, 2, 1], [2, 1, 3, 0, 0]])
        before = score(model, seq, 2)
        frozen = online_pass(model, seq, torch.optim.SGD(model.parameters(), lr=0))
        self.assertAlmostEqual(before['nll'], frozen['online_nll'], places=5)
        first = [seq[0][:2]]
        expected = score(model, first, 1)['nll']
        weight = model.encoder.event_emb.weight.detach().clone()
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
        observed = online_pass(model, first, optimizer)
        self.assertAlmostEqual(observed['online_nll'], expected, places=5)
        self.assertFalse(torch.equal(weight, model.encoder.event_emb.weight))
        lengths = []
        hook = model.register_forward_pre_hook(lambda _, inputs: lengths.append(inputs[0].size(1)))
        online_pass(model, seq, optimizer)
        hook.remove()
        self.assertEqual(lengths, [1, 2, 3, 4, 1, 2])

    def test_staged_resume_and_overwrite_guard(self):
        self.execute('part', '--until', '0')
        root = self.root / 'part' / 'checkpoint'
        source = str(root / 'task_00_best.pt')
        resumed = self.execute('part', '--resume', source)
        self.assertEqual(resumed, self.execute('all'))
        with self.assertRaises(FileExistsError):
            self.execute('part', '--resume', source)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA unavailable')
    def test_cuda(self):
        flags = ['--bf16'] if torch.cuda.is_bf16_supported() else []
        self.assertEqual(len(self.execute('gpu', '--device', 'cuda', *flags)), 3)


if __name__ == '__main__':
    unittest.main()
