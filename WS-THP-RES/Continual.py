"""CL-core-v2: task-00 offline initialization followed by ordered Wake/Sleep."""
import argparse
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import torch

import Utils
from Main import train_epoch
from Online import run_stream
from preprocess.Dataset import get_dataloader, read_sequences
from transformer.Batch import prepare_batch, run_batch
from transformer.Models import Transformer
from transformer.Sleep import DeepSleep, LightSleep
from transformer.Wake import Context, Observation, WakeController


class Benchmark:
    def __init__(self, root):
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
            self.cache[relative] = read_sequences(path, self.dim)
        return self.cache[relative]

    def split(self, task, name):
        return self.read(self.tasks[task]['splits'][name])


@torch.no_grad()
def score(model, sequences, batch_size):
    """Read only persistent weights, with P reset and no admission or usage updates."""
    model.eval()
    device = model.alpha.device
    totals = torch.zeros(5, device=device, dtype=torch.float64)
    for times, _, marks in get_dataloader(sequences, batch_size, shuffle=False,
                                          pin_memory=device.type == 'cuda'):
        times, marks = times.to(device, non_blocking=True), marks.to(device, non_blocking=True)
        h, (types, gaps) = model(marks, times)
        valid = marks[:, 1:].ne(0)
        nll = Utils.causal_nll(model, h[:, :-1], times, marks)
        error = (gaps[:, :-1, 0] - times.diff(dim=1)).masked_fill(~valid, 0.)
        correct = types[:, :-1].argmax(-1).eq(marks[:, 1:] - 1)
        totals += torch.stack((nll.sum(), error.abs().sum(), error.square().sum(),
                               correct.sum(), valid.sum()))
    loss, ae, se, correct, n = totals.tolist()
    if not n or not all(map(math.isfinite, (loss, ae, se))):
        raise ValueError('Empty or nonfinite evaluation')
    return dict(transitions=int(n), nll=loss/n, ll=-loss/n,
                mae=ae/n, rmse=math.sqrt(se/n), accuracy=correct/n)


def report(model, data, task, batch_size, history):
    tests = [score(model, data.split(i, 'test'), batch_size) for i in range(task+1)]
    anchors = {a['regime_id']: score(model, data.read(a['path']), batch_size)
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


def make_wake(model, cfg):
    light = LightSleep(interval=cfg['interval'], fraction=cfg['fraction'],
                       validation_size=cfg['validation_size'], lambda_interf=cfg['lambda_interf'],
                       lambda_write=cfg['lambda_write'], max_forgetting=cfg['max_forgetting'])
    return WakeController(model, lr=cfg['wake_lr'], sleep=light, replay_size=cfg['interval'])


def pack_history(wake):
    """Only tensors and primitive values for weights_only loading. No transient P or KV."""
    # Clone slices so torch.save never serializes the entire cached training batch.
    return [[dict(start=o.context.start.clone(), x=o.context.x.clone(), base=o.context.base.clone(),
                  v=o.context.v.clone(), weights=o.context.weights.clone(), recurrent=o.context.recurrent,
                  end=o.end.clone(), mark=o.mark.clone())
             for o in group] for group in wake.anchors]


def restore(wake, state):
    wake.model.load_state_dict(state['model'])
    wake.usage.copy_(wake.block.counts)
    wake.reset_stream()
    for i, records in enumerate(state['replay']):
        group = wake.anchors[i]
        group.clear()
        for item in records:
            ctx = Context(item['start'], item['x'], item['base'], item['v'],
                          item['weights'], i, item['recurrent'])
            group.append(Observation(ctx, item['end'], item['mark']))


def snapshot(model, cfg, data, task, epoch, validation, train, history, wake=None):
    weights = model.state_dict()
    replay = [[] for _ in range(cfg['slots']+1)]
    if wake is not None:
        weights[f"encoder.layer_stack.{cfg['layers']-1}.pos_ffn.counts"] = wake.usage
        replay = pack_history(wake)
    return dict(format='ws-cl-v1', config=cfg, manifest_sha256=data.digest,
                task=task, epoch=epoch, model=weights, replay=replay,
                validation=validation, train=train, history=history)


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    if path.suffix == '.pt':
        torch.save(value, temp)
    else:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def build_model(dim, cfg, device, wsrb):
    width = cfg['width']
    return Transformer(dim, d_model=width, d_inner=4*width, n_layers=cfg['layers'],
                       n_head=cfg['heads'], d_k=width//cfg['heads'], d_v=width//cfg['heads'],
                       rank=cfg['rank'], slots=cfg['slots'], wsrb=wsrb).to(device)


def bootstrap(data, cfg, device, checkpoint):
    """No future-task examples enter THP fitting, key calibration or WSRB fitting."""
    model = build_model(data.dim, cfg, device, False)
    train = get_dataloader(data.split(0, 'train'), cfg['batch_size'], pin_memory=device.type == 'cuda')
    val = data.split(0, 'validation')
    loss_fn = Utils.LabelSmoothingLoss(.1, data.dim, ignore_index=-1)
    for baseline in (True, False):
        if not baseline:
            model.enable_wsrb(freeze_backbone=True, rank=cfg['rank'], slots=cfg['slots'])
            model.initialize_keys(train)
        opt = SimpleNamespace(baseline=baseline, device=device, bf16=cfg['bf16'])
        optimizer = torch.optim.Adam((p for p in model.parameters() if p.requires_grad),
                                     lr=cfg['lr'], eps=1e-5)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 10, gamma=.5)
        best = math.inf
        for epoch in range(1, cfg['epochs']+1):
            ll, acc, rmse = train_epoch(model, train, optimizer, loss_fn, opt)
            scheduler.step()
            validation = score(model, val, cfg['batch_size'])
            print(f"00 {'THP' if baseline else 'WSRB'} {epoch} val NLL {validation['nll']:.6f}", flush=True)
            if baseline:
                if validation['nll'] < best:
                    save(checkpoint / 'thp_best.pt', model.state_dict())
            else:
                state = snapshot(model, cfg, data, 0, epoch, validation,
                                 dict(ll=ll, accuracy=acc, rmse=float(rmse)), [])
                if epoch == cfg['epochs']:
                    save(checkpoint / 'task_00_last.pt', state)
                if validation['nll'] < best:
                    save(checkpoint / 'task_00_best.pt', state)
            best = min(best, validation['nll'])
        if baseline:
            model.load_state_dict(torch.load(checkpoint / 'thp_best.pt', map_location=device,
                                             weights_only=True))
    return make_wake(model, cfg)


def train_task(wake, data, task, cfg, checkpoint, history):
    deep = DeepSleep(rate=cfg['rate'])
    streams = data.split(task, 'train')
    size = cfg['batch_size']
    if size > 1:
        # Only attention, the frozen FFN projections and routing survive a pass.
        batches = [prepare_batch(wake, times, marks)
                   for times, _, marks in get_dataloader(streams, size, shuffle=False)]
    best = math.inf
    for epoch in range(1, cfg['passes']+1):
        totals = dict(nll_sum=0., transitions=0, light_writes=0, light_rejections=0)
        if size == 1:
            results = (run_stream(wake, [e['time_since_start'] for e in sequence],
                                  [e['type_event']+1 for e in sequence], deep)
                       for sequence in streams)
        else:
            results = (run_batch(wake, batch, deep) for batch in batches)
        for result in results:
            for key in totals:
                totals[key] += result[key]
        totals['online_nll'] = totals.pop('nll_sum')/totals['transitions']
        validation = score(wake.model, data.split(task, 'validation'), cfg['batch_size'])
        state = snapshot(wake.model, cfg, data, task, epoch, validation, totals, history, wake)
        save(checkpoint / f'task_{task:02d}_last.pt', state)
        if validation['nll'] < best:
            save(checkpoint / f'task_{task:02d}_best.pt', state)
            best = validation['nll']
        print(f"{task:02d} pass {epoch} val NLL {validation['nll']:.6f}", flush=True)


def run(args):
    device = torch.device(args.device)
    data = Benchmark(args.data)
    end = len(data.tasks)-1 if args.until is None else args.until
    if not 0 <= end < len(data.tasks):
        raise ValueError('Invalid final task')
    cfg = {k:v for k,v in vars(args).items()
           if k not in ('data', 'out', 'resume', 'eval_only', 'until', 'device')}
    history, start = [], 0
    if args.batch_size is not None and args.batch_size < 1:
        raise ValueError('--batch-size must be positive')
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        if state.get('format') != 'ws-cl-v1' or state['manifest_sha256'] != data.digest:
            raise ValueError('Incompatible checkpoint or benchmark manifest')
        cfg = state['config']
        if args.batch_size is not None:
            cfg['batch_size'] = args.batch_size
        if args.rank is not None and args.rank != cfg['rank']:
            raise ValueError(f"Checkpoint projector rank is {cfg['rank']}, requested {args.rank}. "
                             "Use a new run to change the projector rank.")
        wake = make_wake(build_model(data.dim, cfg, device, True), cfg)
        restore(wake, state)
        history = state['history']
        task = state['task']
        if not 0 <= task < len(data.tasks) or len(history) != task:
            raise ValueError('Incomplete previous evaluation history')
        if not args.eval_only and end < task:
            raise ValueError('--until precedes the restored task')
        row = report(wake.model, data, task, cfg['batch_size'], history)
        row.update(epoch=state['epoch'], train=state['train'], validation=state['validation'])
        if args.eval_only:
            print(json.dumps(row, indent=2, allow_nan=False))
            return row
        if args.resume.name != f'task_{task:02d}_best.pt':
            raise ValueError('Resume from task_XX_best.pt. Use --eval-only for last checkpoints')
        history.append(row)
        start = task+1
    elif args.eval_only:
        raise ValueError('--eval-only requires --resume CHECKPOINT')
    else:
        if cfg['batch_size'] is None:
            cfg['batch_size'] = 16
        if cfg['rank'] is None:
            cfg['rank'] = 16
        if min(cfg[k] for k in ['epochs','passes','batch_size','width','heads','layers','rank','slots']) < 1:
            raise ValueError('Training sizes and dimensions must be positive')
        if not 0 <= cfg['rate'] <= 1 or not 0 <= cfg['fraction'] <= 1:
            raise ValueError('rate and fraction must lie in [0,1]')
        if cfg['interval'] < 1 or cfg['validation_size'] < 0:
            raise ValueError('Invalid admission window')
        if any(not math.isfinite(cfg[k]) or cfg[k] < 0 for k in
               ('lr', 'wake_lr', 'lambda_interf', 'lambda_write', 'max_forgetting')):
            raise ValueError('Learning rates and admission penalties must be finite and nonnegative')
        if cfg['width'] % cfg['heads']:
            raise ValueError('Width must be divisible by heads')
        if cfg['rank'] > cfg['width']:
            raise ValueError(f"Projector rank {cfg['rank']} exceeds width {cfg['width']}")
        if cfg['bf16'] and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
            raise ValueError('--bf16 requires CUDA with BF16 support')
        torch.manual_seed(cfg['seed'])
    checkpoint = args.out / 'checkpoint'
    same_run = args.resume and args.resume.resolve().parent == checkpoint.resolve()
    if not same_run and (any(checkpoint.glob('*.pt')) or (args.out/'metrics.json').exists()):
        raise FileExistsError('Existing run. Use --resume or choose another --out')
    if same_run and any(int(path.stem.split('_')[1]) >= start
                        for path in checkpoint.glob('task_[0-9][0-9]_*.pt')):
        raise FileExistsError('Later tasks already exist. Choose another --out')
    checkpoint.mkdir(parents=True, exist_ok=True)
    if args.resume:
        save(args.out / 'metrics.json', history)
    print(f"Device {device}, tasks {start} through {end}, projector rank={cfg['rank']}", flush=True)
    for task in range(start, end+1):
        if task == 0:
            wake = bootstrap(data, cfg, device, checkpoint)
        else:
            train_task(wake, data, task, cfg, checkpoint, history)
        best = torch.load(checkpoint / f'task_{task:02d}_best.pt', map_location=device, weights_only=True)
        restore(wake, best)
        row = report(wake.model, data, task, cfg['batch_size'], history)
        row.update(epoch=best['epoch'], train=best['train'], validation=best['validation'])
        history.append(row)
        save(args.out / 'metrics.json', history)
        print(f"{task:02d} {row['stage']} test NLL {row['tests'][-1]['nll']:.6f}", flush=True)
    return history


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=Path('data/hm_continual_v2'))
    p.add_argument('--out', type=Path, default=Path('runs/cl'))
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--resume', type=Path)
    p.add_argument('--eval-only', action='store_true')
    p.add_argument('--until', type=int, help='Last task ID, inclusive')
    p.add_argument('--epochs', type=int, default=30, help='Epochs per task-00 offline stage')
    p.add_argument('--passes', type=int, default=50, help='Epochs per task after task 00 (default: %(default)s)')
    p.add_argument('--batch-size', type=int,
                   help='Training and scoring streams per batch (default 16). Use 1 for serial Wake.')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--width', type=int, default=128,
                   help='THP d_model (default %(default)s), d_inner = 4 * d_model')
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--projector-rank', '--rank', dest='rank', type=int, metavar='R',
                   help='Rank of the shared WSRB projection A, 1 <= R <= width (default 16)')
    p.add_argument('--slots', type=int, default=8)
    p.add_argument('--lr', type=float, default=1e-4)
    p.add_argument('--wake-lr', type=float, default=.01)
    p.add_argument('--interval', type=int, default=16)
    p.add_argument('--fraction', type=float, default=.5)
    p.add_argument('--rate', type=float, default=.5)
    p.add_argument('--validation-size', type=int, default=4)
    p.add_argument('--lambda-interf', type=float, default=1.)
    p.add_argument('--lambda-write', type=float, default=1e-4)
    p.add_argument('--max-forgetting', type=float, default=1e-4)
    p.add_argument('--bf16', action='store_true', help='CUDA BF16 for offline forward only')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
