"""Run causal WS-THP ablations or the complete Wake / Light / Deep cycle."""
import argparse
import copy
import json
import math
from pathlib import Path

import torch

from preprocess.Dataset import load_split, split_path
from transformer.Models import Transformer
from transformer.Sleep import DeepSleep, LightSleep
from transformer.Wake import WakeController
from transformer.WSRB import WakeSleepResidualBlock


def load_model(path, heads=4, device='cpu'):
    """Recover dimensions from a plain state_dict. Head count is not encoded in THP."""
    state = torch.load(path, map_location='cpu', weights_only=True)
    if state.get('format') == 'ws-cl-v1':
        heads = state['config']['heads']
        state = state['model']
    layers = sum(key.endswith('slf_attn.w_qs.weight') for key in state)
    last = f'encoder.layer_stack.{layers - 1}.'
    q = state[last + 'slf_attn.w_qs.weight'].shape[0]
    v = state[last + 'slf_attn.w_vs.weight'].shape[0]
    if heads < 1 or q % heads or v % heads:
        raise ValueError("Use the same head count as during training")
    options = {}
    if last + 'pos_ffn.E' in state:
        slots, _, rank = state[last + 'pos_ffn.E'].shape
        options = dict(slots=slots - 1, rank=rank)
    types, dim = state['linear.weight'].shape
    rnn = state['rnn.projection.weight'].shape[1] if 'rnn.projection.weight' in state else 0
    model = Transformer(types, d_model=dim, d_rnn=rnn, n_layers=layers, n_head=heads,
                        d_inner=state[last + 'pos_ffn.w_1.weight'].shape[0],
                        d_k=q // heads, d_v=v // heads, wsrb=bool(options), **options)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def run_stream(wake, times, marks, deep=None, emit=None):
    """One independent sequence. Reuse wake to retain consolidated memory across streams."""
    if len(times) != len(marks) or len(times) < 2:
        raise ValueError("Provide matching timestamps and 1-based marks for at least two events")
    if wake.pending is not None:
        raise RuntimeError("Close the previous stream before starting another")
    wake.reset_stream()
    total = dict(transitions=0, nll_sum=0., correct=0, squared_error=0.,
                 light_writes=0, light_rejections=0, max_light_error=0.)
    for i, (time, mark) in enumerate(zip(times, marks)):
        result = wake.step(time, mark, end=i == len(marks) - 1)
        if result is None:
            continue
        pred_type = result['predicted_mark']
        total['transitions'] += 1
        total['correct'] += int(pred_type == int(mark))
        total['squared_error'] += (result['gap'] - (float(time) - result['start'])) ** 2
        total['nll_sum'] += result['nll']
        light = result['light']
        if light:
            total['light_writes'] += int(light['status'] == 'written')
            total['light_rejections'] += int(light['status'] == 'rejected')
            total['max_light_error'] = max(total['max_light_error'], light['max_logit_error'])
        if emit:
            row = {k: v for k, v in result.items() if not torch.is_tensor(v)}
            emit(dict(row, event=i, time=float(time), mark=int(mark)))
    total['deep'] = deep(wake, replay=(times, marks)) if deep is not None else None
    return total


def evaluate(model, sequences, *, mode='full', light=None, deep=None, log=None, **wake_args):
    """Evaluate in supplied order. All reported prediction metrics precede adaptation."""
    if mode not in ('frozen', 'wake', 'light', 'full'):
        raise ValueError("Unknown mode")
    if not isinstance(model.encoder.layer_stack[-1].pos_ffn, WakeSleepResidualBlock):
        if mode != 'frozen':
            raise ValueError("Use a trained WS-THP checkpoint to adapt")
        # The zero corrections give the original THP, using exactly the same evaluator.
        model = copy.deepcopy(model)
        model.enable_wsrb(rank=1, slots=1)
    if mode == 'frozen':
        wake_args['lr'] = 0.
    sleep = (light or LightSleep()) if mode in ('light', 'full') else None
    consolidate = (deep or DeepSleep()) if mode == 'full' else None
    wake = WakeController(model, sleep=sleep, **wake_args)
    stats = dict(mode=mode, streams=0, transitions=0, light_writes=0, light_rejections=0,
                 deep_sleeps=0, max_light_error=0., max_deep_error=0.)
    nll = correct = squared_error = 0.
    for index, sequence in enumerate(sequences):
        if len(sequence) < 2:
            continue
        def emit(row):
            log.write(json.dumps(dict(row, stream=index), allow_nan=False) + '\n')

        times = [event['time_since_start'] for event in sequence]
        marks = [event['type_event'] + 1 for event in sequence]
        row = run_stream(wake, times, marks, consolidate, emit if log else None)
        for key in ('transitions', 'light_writes', 'light_rejections'):
            stats[key] += row[key]
        stats['streams'] += 1
        stats['max_light_error'] = max(stats['max_light_error'], row['max_light_error'])
        nll += row['nll_sum']
        correct += row['correct']
        squared_error += row['squared_error']
        if row['deep']:
            stats['deep_sleeps'] += 1
            stats['max_deep_error'] = max(stats['max_deep_error'], row['deep']['max_logit_error'])
            if log:
                emit(dict(deep=row['deep']))
    n = stats['transitions']
    if not n:
        raise ValueError("No valid transitions in supplied sequences")
    stats.update(nll=nll/n, accuracy=correct/n, rmse=math.sqrt(squared_error/n))
    return wake, stats


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('-data', type=Path, required=True)
    p.add_argument('-checkpoint', type=Path, required=True)
    p.add_argument('-split', choices=('dev', 'test'), default='dev')
    p.add_argument('-mode', choices=('frozen', 'wake', 'light', 'full'), default='full')
    p.add_argument('-n_head', type=int, default=4)
    p.add_argument('-device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('-lr', type=float, default=.01)
    p.add_argument('-decay', type=float, default=.95)
    p.add_argument('-gamma', type=float, default=1.)
    p.add_argument('-bias', type=float, default=0.)
    p.add_argument('-clip', type=float, default=1.)
    p.add_argument('-l2', type=float, default=1e-4)
    p.add_argument('-samples', type=int, default=32)
    p.add_argument('-interval', type=int, default=16)
    p.add_argument('-fraction', type=float, default=.5)
    p.add_argument('-validation_size', type=int, default=4,
                   help='Maximum held-out tail length per visit (0 for in-sample ablation)')
    p.add_argument('-lambda_interf', type=float, default=1.,
                   help='Penalty for the largest positive NLL drift among other slots')
    p.add_argument('-lambda_write', type=float, default=1e-4,
                   help='Penalty for the squared Frobenius norm of the proposed transfer')
    gain = p.add_mutually_exclusive_group()
    gain.add_argument('-require_gain', action='store_true', default=True,
                      help='Require strictly positive admission utility (default)')
    gain.add_argument('-allow_no_gain', dest='require_gain', action='store_false',
                      help='Ablation only: disable utility test, retaining the replay constraint')
    p.add_argument('-max_forgetting', type=float, default=1e-4,
                   help='Maximum allowed mean increase in P-free NLL for each historical slot')
    p.add_argument('-rate', type=float, default=.5)
    p.add_argument('-log', type=Path, default=Path('online.jsonl'))
    p.add_argument('-save', type=Path, help='Export consolidated weights at a stream boundary')
    args = p.parse_args()
    source = split_path(args.data, args.split)
    paths = [args.checkpoint, source, args.log] + ([args.save] if args.save else [])
    if len({path.resolve() for path in paths}) != len(paths):
        p.error("Data, checkpoint and output paths must be distinct")
    model = load_model(args.checkpoint, args.n_head, args.device)
    sequences, dim = load_split(args.data, args.split)
    if dim != model.num_types:
        p.error("Checkpoint and dataset have different type counts")
    light = LightSleep(args.fraction, args.interval, require_gain=args.require_gain,
                       max_forgetting=args.max_forgetting, validation_size=args.validation_size,
                       lambda_interf=args.lambda_interf, lambda_write=args.lambda_write)
    with args.log.open('w') as log:
        wake, stats = evaluate(model, sequences, mode=args.mode, log=log,
                               light=light, deep=DeepSleep(args.rate), lr=args.lr, decay=args.decay,
                               gamma=args.gamma, bias=args.bias, clip=args.clip, l2=args.l2,
                               samples=args.samples, replay_size=args.interval)
        log.write(json.dumps(dict(summary=stats), allow_nan=False) + '\n')
    if args.save:
        state = model.state_dict()
        if args.mode in ('light', 'full'):
            state[f'encoder.layer_stack.{len(model.encoder.layer_stack)-1}.pos_ffn.counts'] = wake.usage
        torch.save(state, args.save)
    print(json.dumps(stats, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
