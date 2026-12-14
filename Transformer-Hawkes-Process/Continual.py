"""Sequential THP fine-tuning for CL-core-v2, with event-wise feedback."""
import argparse
import hashlib
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

import Utils
from preprocess.Dataset import get_dataloader, read_sequences
from transformer.Constants import PAD
from transformer.Models import Transformer

ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT.parent / 'WS-THP-RES' / 'data' / 'hm_continual_v2'


# Match WS-THP-RES's causal likelihood and reporting without importing its model.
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


def softplus(x, beta):
    beta = beta.clamp_min(1e-6)
    return F.softplus(beta * x) / beta


def interval_terms(model, logits, start, end, mark, samples=32):
    """Condition on the start event. Integrate ALL marks over (start, end]."""
    if samples < 1:
        raise ValueError("samples must be positive")
    valid = mark.ne(PAD)
    dt = (end - start).masked_fill(~valid, 0.)
    slope = model.alpha * dt / (start + 1)
    index = (mark - 1).clamp_min(0).unsqueeze(-1)
    target = logits.gather(-1, index).squeeze(-1)
    rate = softplus(target + slope, model.beta)
    grid = (torch.arange(samples, device=dt.device, dtype=dt.dtype) + .5) / samples
    offset = slope.unsqueeze(-1) * grid
    rates = softplus(logits.unsqueeze(-2) + offset.unsqueeze(-1), model.beta)
    integral = dt * rates.sum(-1).mean(-1)
    return rate.clamp_min(1e-9).log().masked_fill(~valid, 0.), integral.masked_fill(~valid, 0.)


def causal_nll(model, history, times, types, samples=32):
    """One loss per transition. Pass h[:, :-1] as history."""
    event, integral = interval_terms(model, model.linear(history), times[:, :-1],
                                     times[:, 1:], types[:, 1:], samples)
    return integral - event


@torch.no_grad()
def score(model, sequences, batch_size):
    """Evaluate all valid next-event transitions without updating the model."""
    model.eval()
    device = model.alpha.device
    totals = torch.zeros(5, device=device, dtype=torch.float64)
    for times, _, marks in get_dataloader(sequences, batch_size, shuffle=False, workers=0,
                                          pin_memory=device.type == 'cuda'):
        times, marks = times.to(device, non_blocking=True), marks.to(device, non_blocking=True)
        h, (types, gaps) = model(marks, times)
        valid = marks[:, 1:].ne(0)
        nll = causal_nll(model, h[:, :-1], times, marks)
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


def save(path, value):
    temp = path.with_suffix(path.suffix + '.tmp')
    if path.suffix == '.pt':
        torch.save(value, temp)
    else:
        temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def build_model(dim, cfg, device):
    width = cfg['width']
    head_dim = width // cfg['heads']
    return Transformer(dim, d_model=width, d_inner=4*width, d_rnn=0,
                       n_layers=cfg['layers'], n_head=cfg['heads'],
                       d_k=head_dim, d_v=head_dim).to(device)


def offline_epoch(model, batches, optimizer, bf16):
    """Same THP initialization objective as the first stage of WS-THP-RES."""
    model.train()
    device = model.alpha.device
    smoothing = Utils.LabelSmoothingLoss(.1, model.num_types, ignore_index=-1)
    nll_sum = correct = squared_error = count = 0
    for times, _, marks in batches:
        times, marks = times.to(device, non_blocking=True), marks.to(device, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=bf16):
            h, (types, gaps) = model(marks, times)
        nll = causal_nll(model, h[:, :-1].float(), times, marks).sum()
        pred_loss, hits = Utils.type_loss(types.float(), marks, smoothing)
        valid = marks[:, 1:].ne(PAD)
        error = (gaps[:, :-1, 0].float() - times.diff(dim=1)).masked_fill(~valid, 0.)
        se = error.square().sum()
        (nll + pred_loss + se / 100).backward()
        optimizer.step()
        nll_sum += nll.item()
        correct += hits.item()
        squared_error += se.item()
        count += valid.sum().item()
    return dict(ll=-nll_sum/count, accuracy=correct/count, rmse=math.sqrt(squared_error/count))


def online_pass(model, sequences, optimizer):
    """Predict from a prefix, then fine-tune on just its newest observation."""
    model.eval()  # Disable dropout, retain autograd. Never reuse a stale prefix cache.
    device = model.alpha.device
    total = torch.zeros((), device=device, dtype=torch.float64)
    count = 0
    for times, _, marks in get_dataloader(sequences, 1, shuffle=False, workers=0):
        times, marks = times.to(device), marks.to(device)
        for i in range(1, marks.size(1)):
            optimizer.zero_grad(set_to_none=True)
            h, _ = model(marks[:, :i], times[:, :i])
            loss = causal_nll(model, h[:, -1:], times[:, i-1:i+1], marks[:, i-1:i+1]).sum()
            total += loss.detach()
            count += 1
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            optimizer.step()
    return dict(online_nll=total.item()/count, transitions=count)


def train_task(model, data, task, cfg, checkpoint, history):
    sequences = data.split(task, 'train')
    val = data.split(task, 'validation')
    if task == 0:
        batches = get_dataloader(sequences, cfg['batch_size'], workers=0,
                                 pin_memory=model.alpha.is_cuda)
        optimizer = torch.optim.Adam(model.parameters(), lr=cfg['lr'], eps=1e-5)
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, 10, gamma=.5)
        epochs = cfg['epochs']
    else:
        # No momentum or other optimizer state to carry across task boundaries.
        optimizer = torch.optim.SGD(model.parameters(), lr=cfg['online_lr'])
        epochs = cfg['passes']
    best = math.inf
    for epoch in range(1, epochs + 1):
        if task == 0:
            train = offline_epoch(model, batches, optimizer, cfg['bf16'])
            scheduler.step()
        else:
            train = online_pass(model, sequences, optimizer)
        validation = score(model, val, cfg['batch_size'])
        state = dict(format='thp-cl-v1', config=cfg, manifest_sha256=data.digest,
                     task=task, epoch=epoch, model=model.state_dict(), history=history,
                     validation=validation, train=train)
        if epoch == epochs:
            save(checkpoint / f'task_{task:02d}_last.pt', state)
        if validation['nll'] < best:
            save(checkpoint / f'task_{task:02d}_best.pt', state)
            best = validation['nll']
        print(f"{task:02d} epoch {epoch} val NLL {validation['nll']:.6f}", flush=True)


def evaluate_checkpoint(model, data, state):
    model.load_state_dict(state['model'])
    row = report(model, data, state['task'], state['config']['batch_size'], state['history'])
    row.update(epoch=state['epoch'], train=state['train'], validation=state['validation'])
    return row


def run(args):
    device = torch.device(args.device)
    data = Benchmark(args.data)
    end = len(data.tasks)-1 if args.until is None else args.until
    if not 0 <= end < len(data.tasks):
        raise ValueError('Invalid final task')
    if args.eval_only and not args.resume:
        raise ValueError('--eval-only requires --resume CHECKPOINT')
    checkpoint = args.out / 'checkpoint'
    history = []
    if args.resume:
        state = torch.load(args.resume, map_location=device, weights_only=True)
        if state.get('format') != 'thp-cl-v1' or state['manifest_sha256'] != data.digest:
            raise ValueError('Incompatible checkpoint or benchmark manifest')
        task = state['task']
        if not 0 <= task < len(data.tasks) or len(state['history']) != task:
            raise ValueError('Incomplete checkpoint history')
        cfg = state['config']
        model = build_model(data.dim, cfg, device)
        row = evaluate_checkpoint(model, data, state)
        if args.eval_only:
            print(json.dumps(row, indent=2, allow_nan=False))
            return row
        if args.resume.name != f'task_{task:02d}_best.pt' or end < task:
            raise ValueError('Resume from a completed best checkpoint at or before --until')
        history = state['history'] + [row]
    else:
        cfg = {key: value for key, value in vars(args).items()
               if key not in ('data', 'out', 'resume', 'eval_only', 'until', 'device')}
        if min(cfg[k] for k in ('epochs', 'passes', 'batch_size', 'width', 'heads', 'layers')) < 1:
            raise ValueError('Training sizes must be positive')
        if cfg['width'] % cfg['heads']:
            raise ValueError('Width must be divisible by heads')
        if any(not math.isfinite(cfg[k]) or cfg[k] <= 0 for k in ('lr', 'online_lr')):
            raise ValueError('Learning rates must be positive and finite')
        if cfg['bf16'] and (device.type != 'cuda' or not torch.cuda.is_bf16_supported()):
            raise ValueError('--bf16 requires CUDA with BF16 support')
        torch.manual_seed(cfg['seed'])
        model = build_model(data.dim, cfg, device)

    same_run = args.resume and args.resume.resolve().parent == checkpoint.resolve()
    if same_run:
        if any(int(p.stem.split('_')[1]) >= len(history) for p in checkpoint.glob('task_*_*.pt')):
            raise FileExistsError('Later checkpoints exist. Choose a new --out')
    elif any(checkpoint.glob('*.pt')) or (args.out/'metrics.json').exists():
        raise FileExistsError('Existing results. Choose a new --out or use --resume')
    checkpoint.mkdir(parents=True, exist_ok=True)
    if history:
        save(args.out/'metrics.json', history)
    for task in range(len(history), end + 1):
        train_task(model, data, task, cfg, checkpoint, history)
        best = torch.load(checkpoint / f'task_{task:02d}_best.pt', map_location=device,
                          weights_only=True)
        row = evaluate_checkpoint(model, data, best)
        history.append(row)
        save(args.out/'metrics.json', history)
        print(f"{task:02d} {row['stage']} test NLL {row['tests'][-1]['nll']:.6f}", flush=True)
    return history


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--out', type=Path, default=ROOT/'runs'/'thp-cl')
    p.add_argument('--device', choices=('cpu', 'cuda'),
                   default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--resume', type=Path)
    p.add_argument('--eval-only', action='store_true')
    p.add_argument('--until', type=int, help='Last task ID, inclusive')
    p.add_argument('--epochs', type=int, default=30, help='Offline epochs on task 00')
    p.add_argument('--passes', type=int, default=50, help='Epochs per task after task 00 (default: %(default)s)')
    p.add_argument('--batch-size', type=int, default=16, help='Offline training and evaluation')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--width', type=int, default=128,
                   help='THP d_model (default %(default)s), d_inner = 4 * d_model')
    p.add_argument('--heads', type=int, default=4)
    p.add_argument('--layers', type=int, default=4)
    p.add_argument('--lr', type=float, default=1e-4, help='Offline Adam learning rate')
    p.add_argument('--online-lr', type=float, default=1e-4, help='Event-wise SGD learning rate')
    p.add_argument('--bf16', action='store_true', help='CUDA BF16 for offline forward only')
    return p


if __name__ == '__main__':
    run(parser().parse_args())
