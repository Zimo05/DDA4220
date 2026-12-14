import contextlib
import csv
import io
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from Continual import Benchmark, pair, parser, read_sequences, restore, run, score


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

    def test_csv(self):
        data = Benchmark(self.root)
        self.assertEqual(pair(data.split(0, 'train')[0])[1][:3], [1, 2, 3])
        path = self.root / 'bad.csv'
        for times, marks in [('[1,0]', '[1,2]'), ('[0,1]', '[0,3]'), ('[0,1]', '[1]')]:
            with path.open('w', newline='') as handle:
                csv.writer(handle).writerows([['event_times', 'event_types'], [times, marks]])
            with self.assertRaisesRegex(ValueError, 'bad.csv:2'):
                read_sequences(path, 3)

    def test_continual_resume_and_read_only(self):
        rows = self.execute('full')
        self.assertEqual([len(row['tests']) for row in rows], [1, 2])
        self.assertEqual(rows[1]['train']['transitions'], 19)
        self.assertEqual(sum(rows[1]['train']['deep'].values()), 2)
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
