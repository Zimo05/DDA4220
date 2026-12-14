"""Run THP-HWS-FFN on the ordered CL-core-v2 benchmark."""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import torch

import Utils
from Main import train_epoch, eval_epoch
from preprocess.Dataset import get_dataloader
from transformer.Batch import batches, score_batch, train_batch
from transformer.Learning import train_controllers
from transformer.Models import Transformer
from transformer.Sleep import DeepSleep, LightSleep
from transformer.SubLayers import WakeSleepProjection
from transformer.Wake import WakeController

DEFAULT_WIDTH = 128


def read_sequences(path, num_types):
    """CL-core-v2 CSV to the original THP event dictionaries, still zero-based."""
    sequences = []
    max_time = float(torch.finfo(torch.float32).max)
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = csv.DictReader(handle)
        if rows.fieldnames != ['event_times', 'event_types']:
            raise ValueError(f'{path}: expected event_times,event_types only')
        for line, row in enumerate(rows, 2):
            try:
                times, marks = (json.loads(row[key]) for key in rows.fieldnames)
                if (None in row or not isinstance(times, list) or not isinstance(marks, list)
                        or len(times) < 2 or len(times) != len(marks)):
                    raise ValueError('expected two equal-length arrays with at least two events')
                events, previous = [], 0.
                for t, k in zip(times, marks):
                    if type(t) not in (float, int) or not previous <= t <= max_time:
                        raise ValueError('invalid or decreasing time')
                    if type(k) is not int or not 0 <= k < num_types:
                        raise ValueError('type out of range')
                    events.append(dict(time_since_start=float(t), time_since_last_event=t-previous,
                                       type_event=k))
                    previous = float(t)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f'{path}:{line}: {exc}') from exc
            sequences.append(events)
    if not sequences:
        raise ValueError(f'{path}: empty split')
    return sequences


class Benchmark:
    def __init__(self, root, smoke=False):
        self.smoke = smoke
        self.root = root
        raw = (root / 'benchmark_manifest.json').read_bytes()
        manifest = json.loads(raw)
        self.digest = hashlib.sha256(raw).hexdigest()
        self.dim = manifest['event_dim']
        self.tasks = manifest['tasks']
        self.anchors = manifest['anchors']
        self.first_seen = manifest['first_seen']
        if (manifest['benchmark_id'] != 'CL-core-v2' or manifest['num_tasks'] != len(self.tasks)
                or [t['task_id'] for t in self.tasks] != list(range(len(self.tasks)))):
            raise ValueError('Expected an ordered CL-core-v2 schedule')
        self.cache = {}

    def read(self, relative):
        if relative not in self.cache:
            path = (self.root / relative).resolve()
            if not path.is_relative_to(self.root.resolve()):
                raise ValueError('Split path outside dataset')
            rows = read_sequences(path, self.dim)
            if self.smoke:
                rows = rows[:4 if path.name == 'train.csv' else 1]
            self.cache[relative] = rows
        return self.cache[relative]

    def split(self, task, name):
        return self.read(self.tasks[task]['splits'][name])


def pair(stream):
    return ([e['time_since_start'] for e in stream], [e['type_event'] + 1 for e in stream])


@torch.no_grad()
def score(wake, sequences, batch_size=16):
    """Score independent causal windows in batches, with no memory writes."""
    return score_batches(wake, batches(wake, sequences, batch_size))


def score_batches(wake, prepared):
    totals = wake.keys.new_zeros(5, dtype=torch.float64)
    for batch in prepared:
        totals += score_batch(wake, *batch)
    loss, ae, se, correct, n = totals.tolist()
    n = int(n)
    if not n or not all(map(math.isfinite, (loss, ae, se))):
        raise ValueError('Empty or nonfinite evaluation')
    return dict(transitions=n, nll=loss/n, ll=-loss/n, mae=ae/n,
                rmse=math.sqrt(se/n), accuracy=correct/n)


def report(wake, data, task, history, batch_size):
    tests = [score(wake, data.split(i, 'test'), batch_size) for i in range(task+1)]
    anchors = {a['regime_id']: score(wake, data.read(a['path']), batch_size)
               for a in data.anchors}
    persistent = [anchors[a['regime_id']]['ll'] for a in data.anchors
                  if a['evaluation_scope'] == 'persistent' and data.first_seen[a['regime_id']] <= task]
    row = dict(task=task, stage=data.tasks[task]['stage_label'], tests=tests, anchors=anchors,
               seen_persistent_anchor_ll=sum(persistent)/len(persistent), bwt_ll=None,
               signed_forgetting_ll=None)
    if task:
        row['bwt_ll'] = sum(tests[i]['ll'] - history[i]['tests'][i]['ll']
                            for i in range(task))/task
        row['signed_forgetting_ll'] = sum(
            max(history[j]['tests'][i]['ll'] for j in range(i, task)) - tests[i]['ll']
            for i in range(task))/task
    return row


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    if path.suffix == '.pt':
        torch.save(value, temp)
    else:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def backbone(dim, cfg, device):
    d, heads = cfg.width, cfg.heads
    return Transformer(dim, d_model=d, d_inner=4*d, d_rnn=0, n_layers=cfg.layers,
                       n_head=heads, d_k=d//heads, d_v=d//heads).to(device)


def controllers(model, cfg):
    wake = WakeController(model.eval(), window=cfg.window, validation=cfg.validation_size,
                          lr=cfg.wake_lr)
    sleep = LightSleep().to(wake.memory.U)
    # Only the working core needs gradients at inference time.
    wake.eval().requires_grad_(False)
    wake.memory.C_wm.requires_grad_(True)
    sleep.eval().requires_grad_(False)
    return wake, sleep


def restore(state, dim, cfg, device):
    model = backbone(dim, cfg, device)
    layer = model.encoder.layer_stack[-1].pos_ffn
    # Preserve the column-major eigenvector layout used during calibration.
    prefix = f'model.encoder.layer_stack.{cfg.layers-1}.pos_ffn.w_2.'
    u, v = (torch.empty_like(state['wake'][prefix + key], device=device) for key in ('U', 'V'))
    layer.w_2 = WakeSleepProjection(layer.w_2, u, v, cfg.slots)
    wake, sleep = controllers(model, cfg)
    wake.load_state_dict(state['wake'])
    sleep.load_state_dict(state['sleep'])
    wake.reset_stream()
    return wake, sleep


def bootstrap(data, cfg, device, checkpoint):
    streams = data.split(0, 'train')
    middle = len(streams) // 2
    if not middle or not any(len(s) >= 3 for s in streams[middle:]):
        raise ValueError('Task 00 needs separate warmup and controller streams (>=3 events)')
    train = get_dataloader(streams, cfg.batch_size)
    val = get_dataloader(data.split(0, 'validation'), cfg.batch_size, shuffle=False)
    model = backbone(data.dim, cfg, device)
    loss_fn = Utils.LabelSmoothingLoss(.1, data.dim, ignore_index=-1)
    opt = SimpleNamespace(device=device, causal=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 10, gamma=.5)
    best = math.inf
    for epoch in range(1, cfg.epochs+1):
        train_epoch(model, train, optimizer, loss_fn, opt)
        scheduler.step()
        ll, _, _ = eval_epoch(model, val, loss_fn, opt)
        if not math.isfinite(ll):
            raise ValueError('Nonfinite THP validation loss')
        if -ll < best:
            best, best_epoch = -ll, epoch
            save(checkpoint / 'thp_best.pt', model.state_dict())
        print(f'00 THP epoch {epoch} val NLL {-ll:.6f}', flush=True)

    model.load_state_dict(torch.load(checkpoint / 'thp_best.pt', map_location=device, weights_only=True))
    windows = get_dataloader(streams[:middle], cfg.batch_size, shuffle=False)
    Utils.calibrate_memory(model, windows, rank=cfg.rank, slots=cfg.slots, causal=True)
    wake, sleep = controllers(model, cfg)
    print(f'00 HWS calibration done, warming up on {middle} streams', flush=True)
    for stream in streams[:middle]:
        for t, k in zip(*pair(stream)):
            wake.step(t, k)
        wake.reset_stream()
    pairs = [pair(s) for s in streams[middle:] if len(s) >= 3]
    print(f'00 learning controllers on {len(pairs)} streams', flush=True)
    losses = train_controllers(wake, sleep, pairs, lr=cfg.controller_lr)
    info = dict(thp_epoch=best_epoch, thp_val_nll=best, warmup_streams=middle,
                controller_streams=len(pairs), controller_losses=losses)
    return wake, sleep, info


def _single_stream(wake, stream):
    """Reference online behavior for --batch-size 1."""
    actions = Counter()
    total = wake.keys.new_zeros((), dtype=torch.float64)
    for time, mark in zip(*pair(stream)):
        result = wake.step(time, mark)
        if result is not None:
            total += result['nll']
            if result['action']:
                actions[result['action']] += 1
    return total, len(stream) - 1, actions


def online_pass(wake, sleep, streams, batch_size=16, *, prepared=None):
    wake.reset_stream()
    deep = DeepSleep()
    actions, light_status, deep_status = Counter(), Counter(), Counter()
    total = wake.keys.new_zeros((), dtype=torch.float64)
    transitions = 0
    if batch_size == 1:
        updates = (_single_stream(wake, stream) for stream in streams)
    else:
        if prepared is None:
            prepared = batches(wake, streams, batch_size)
        updates = (train_batch(wake, *batch) for batch in prepared)
    for loss, count, writes in updates:
        total += loss
        transitions += count
        actions.update(writes)
        wake.reset_stream()
        light_status[sleep(wake)['status']] += 1
        deep_status[deep(wake)['status']] += 1
    return dict(transitions=transitions, online_nll=float(total)/transitions,
                batch_size=batch_size, batches=sum(light_status.values()),
                actions=dict(actions), light=dict(light_status), deep=dict(deep_status))


def evaluate(state, wake, data):
    row = report(wake, data, state['task'], state['history'], state['config']['batch_size'])
    row.update(epoch=state['epoch'], train=state['train'], validation=state['validation'],
               smoke=data.smoke, occupied_slots=int((wake.count > 0).sum()),
               splits=int((wake.parents >= 0).sum()))
    return row


def run(args):
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA unavailable. Use --device cpu')
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError('--batch-size must be positive')
    if args.eval_only and not args.resume:
        raise ValueError('--eval-only requires --resume')
    state = None
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        if state.get('format') != 'hws-cl-v1':
            raise ValueError('Expected a THP-HWS-FFN CL checkpoint')
        cfg = SimpleNamespace(**state['config'])
        expected_width = args.width
        if expected_width is None and not (args.eval_only or cfg.smoke):
            expected_width = DEFAULT_WIDTH
        if expected_width is not None and cfg.width != expected_width:
            raise ValueError(f'Checkpoint d_model is {cfg.width}, requested {expected_width}. '
                             'Use a matching checkpoint or start a new run.')
        if args.batch_size is not None:
            cfg.batch_size = args.batch_size
        if args.rank is not None and args.rank != cfg.rank:
            raise ValueError(f'Checkpoint projector rank is {cfg.rank}, requested {args.rank}. '
                             'Use a new run to change the projector rank.')
        if args.smoke and not cfg.smoke:
            raise ValueError('Cannot switch a full checkpoint to smoke mode')
    else:
        cfg = SimpleNamespace(**{k:v for k,v in vars(args).items()
                                if k not in ('data', 'out', 'device', 'resume', 'until', 'eval_only')})
        for name, full, quick in [('batch_size', 16, 16), ('epochs', 30, 2), ('width', DEFAULT_WIDTH, 32), ('layers', 4, 1),
                                  ('heads', 4, 2), ('rank', 8, 4), ('slots', 16, 4)]:
            if getattr(cfg, name) is None:
                setattr(cfg, name, quick if cfg.smoke else full)
        if min(cfg.epochs, cfg.passes, cfg.width, cfg.layers, cfg.heads, cfg.batch_size,
               cfg.rank, cfg.slots, cfg.window, cfg.validation_size) < 1:
            raise ValueError('Training sizes and dimensions must be positive')
        if cfg.width % cfg.heads:
            raise ValueError('Width must be divisible by heads')
        if cfg.rank > cfg.width:
            raise ValueError(f'Projector rank {cfg.rank} exceeds width {cfg.width}')
        if any(not math.isfinite(lr) or lr <= 0 for lr in (cfg.lr, cfg.wake_lr, cfg.controller_lr)):
            raise ValueError('Learning rates must be finite and positive')
    torch.manual_seed(cfg.seed)
    data = Benchmark(args.data, cfg.smoke)
    end = len(data.tasks)-1 if args.until is None else args.until
    if not 0 <= end < len(data.tasks):
        raise ValueError('Invalid final task')
    start, history = 0, []
    if state:
        if state['manifest_sha256'] != data.digest or len(state['history']) != state['task']:
            raise ValueError('Incompatible benchmark manifest or incomplete history')
        wake, sleep = restore(state, data.dim, cfg, device)
        if args.eval_only:
            row = evaluate(state, wake, data)
            print(json.dumps(row, indent=2, allow_nan=False))
            return row
        start = state['task'] + 1
        if args.resume.name != f'task_{start-1:02d}_best.pt' or start > end:
            raise ValueError('Resume from task_XX_best.pt with a later --until, or use --eval-only')
    root = Path('runs') / ('smoke' if cfg.smoke else f'dmodel_{cfg.width}')
    out = args.out or (args.resume.parent.parent if state else root / f'rank_{cfg.rank}')
    for part in out.parts:
        if part.startswith('dmodel_') and part[7:].isdigit() and int(part[7:]) != cfg.width:
            raise ValueError(f'Output folder {part} conflicts with d_model={cfg.width}')
    checkpoint = out / 'checkpoint'
    same_run = state and args.resume.resolve().parent == checkpoint.resolve()
    if same_run:
        if any(int(p.stem.split('_')[1]) >= start for p in checkpoint.glob('task_[0-9][0-9]_*.pt')):
            raise FileExistsError('Later tasks already exist. Choose another --out')
    elif any(checkpoint.glob('*.pt')) or (out/'metrics.json').exists():
        raise FileExistsError('Existing run. Use --resume or choose another --out')
    checkpoint.mkdir(parents=True, exist_ok=True)
    print(f'THP-HWS-FFN | {device} | tasks {start}–{end} | d_model={cfg.width} | '
          f'd_inner={4*cfg.width} | projector rank={cfg.rank} | '
          f'batch size={cfg.batch_size} | smoke={cfg.smoke} | {out}', flush=True)
    if state:
        history = state['history'] + [evaluate(state, wake, data)]
        save(out / 'metrics.json', history)
    for task in range(start, end+1):
        if task == 0:
            wake, sleep, train = bootstrap(data, cfg, device, checkpoint)
        # Cache only frozen features within this task. Reread the live memory
        # and recompute predictions, losses and gradients on every pass.
        prepared = None
        if task:
            streams = data.split(task, 'train')
            if cfg.batch_size > 1:
                prepared = list(batches(wake, streams, cfg.batch_size))
        validation = list(batches(wake, data.split(task, 'validation'), cfg.batch_size))
        passes = cfg.passes if task else 1
        best = math.inf
        name = checkpoint / f'task_{task:02d}_best.pt'
        for epoch in range(1, passes+1):
            if task:
                train = online_pass(wake, sleep, streams, cfg.batch_size, prepared=prepared)
            val = score_batches(wake, validation)
            state = dict(format='hws-cl-v1', config=vars(cfg), manifest_sha256=data.digest,
                         task=task, epoch=epoch, wake=wake.state_dict(), sleep=sleep.state_dict(),
                         train=train, validation=val, history=history)
            if epoch == passes:
                save(checkpoint / f'task_{task:02d}_last.pt', state)
            if val['nll'] < best:
                best = val['nll']
                save(name, state)
            print(f"{task:02d} pass {epoch} val NLL {val['nll']:.6f}", flush=True)
        state = torch.load(name, map_location=device, weights_only=True)
        # Use the same projection layout and frozen policies as an explicit resume.
        wake, sleep = restore(state, data.dim, cfg, device)
        row = evaluate(state, wake, data)
        history.append(row)
        save(out / 'metrics.json', history)
        print(f"{task:02d} {row['stage']} test NLL {row['tests'][-1]['nll']:.6f}", flush=True)
    return history


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/hm_continual_v2'))
    p.add_argument('--out', type=Path, help='Output directory (default runs/dmodel_<width>/rank_<r> or runs/smoke/rank_<r>)')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--resume', type=Path, help='Restore config and state from task_XX_best.pt')
    p.add_argument('--eval-only', action='store_true')
    p.add_argument('--until', type=int, help='Last task ID, inclusive')
    p.add_argument('--smoke', action='store_true', help='Small model, 4 training streams and 1 per eval split')
    p.add_argument('--epochs', type=int, help='THP pretraining epochs on task 00')
    p.add_argument('--passes', type=int, default=50, help='Epochs per task after task 00 (default: %(default)s)')
    p.add_argument('--batch-size', type=int,
                   help='Training and scoring streams per batch (default 16). Use 1 for serial Wake.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--width', type=int, help=f'THP d_model (default {DEFAULT_WIDTH}, smoke 32), d_inner = 4 * d_model')
    p.add_argument('--heads', type=int)
    p.add_argument('--layers', type=int)
    p.add_argument('--projector-rank', '--rank', dest='rank', type=int, metavar='R',
                   help='Rank of U and V, 1 <= R <= width (default 8, smoke 4)')
    p.add_argument('--slots', type=int)
    p.add_argument('--window', type=int, default=16)
    p.add_argument('--validation-size', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--controller-lr', type=float, default=1e-3)
    p.add_argument('--wake-lr', type=float, default=.1)
    return p


if __name__ == '__main__':
    run(parser().parse_args())
