import csv
import json
import pickle

import numpy as np
import torch
import torch.utils.data

from transformer import Constants


class EventData(torch.utils.data.Dataset):
    """ Event stream dataset. """

    def __init__(self, data):
        """
        Data should be a list of event streams; each event stream is a list of dictionaries;
        each dictionary contains: time_since_start, time_since_last_event, type_event
        """
        self.time = [[elem['time_since_start'] for elem in inst] for inst in data]
        self.time_gap = [[elem['time_since_last_event'] for elem in inst] for inst in data]
        # plus 1 since there could be event type 0, but we use 0 as padding
        self.event_type = [[elem['type_event'] + 1 for elem in inst] for inst in data]

        self.length = len(data)

    def __len__(self):
        return self.length

    def __getitem__(self, idx):
        """ Each returned element is a list, which represents an event stream """
        return self.time[idx], self.time_gap[idx], self.event_type[idx]


def pad_time(insts):
    """ Pad the instance to the max seq length in batch. """

    max_len = max(len(inst) for inst in insts)

    batch_seq = np.array([
        inst + [Constants.PAD] * (max_len - len(inst))
        for inst in insts])

    return torch.tensor(batch_seq, dtype=torch.float32)


def pad_type(insts):
    """ Pad the instance to the max seq length in batch. """

    max_len = max(len(inst) for inst in insts)

    batch_seq = np.array([
        inst + [Constants.PAD] * (max_len - len(inst))
        for inst in insts])

    return torch.tensor(batch_seq, dtype=torch.long)


def collate_fn(insts):
    """ Collate function, as required by PyTorch. """

    time, time_gap, event_type = list(zip(*insts))
    time = pad_time(time)
    time_gap = pad_time(time_gap)
    event_type = pad_type(event_type)
    return time, time_gap, event_type


def get_dataloader(data, batch_size, shuffle=True, *, workers=0, pin_memory=False):
    """ Prepare dataloader. """

    ds = EventData(data)
    dl = torch.utils.data.DataLoader(
        ds,
        num_workers=workers, pin_memory=pin_memory,
        batch_size=batch_size,
        collate_fn=collate_fn,
        shuffle=shuffle
    )
    return dl


def read_sequences(path, num_types):
    """CL-core-v2 CSV to the original THP event dictionaries, still zero-based."""
    sequences = []
    max_time = float(np.finfo(np.float32).max)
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


def split_path(directory, split):
    """Prefer a task's CSV split, falling back to the historical pickle interface."""
    path = directory / (('val' if split == 'dev' else split) + '.csv')
    return path if path.is_file() else directory / (split + '.pkl')


def load_split(directory, split):
    path = split_path(directory, split)
    if path.suffix == '.csv':
        for root in (directory, directory.parent, directory.parent.parent):
            manifest = root / 'benchmark_manifest.json'
            if manifest.is_file():
                dim = int(json.loads(manifest.read_text())['event_dim'])
                return read_sequences(path, dim), dim
        raise ValueError(f'{path}: missing benchmark_manifest.json with event_dim')
    if not path.exists() and (directory / 'benchmark_manifest.json').exists():
        raise ValueError('Use Continual.py for the benchmark root, or select a task_XX directory')
    with path.open('rb') as handle:
        payload = pickle.load(handle, encoding='latin-1')
    return payload[split], int(payload['dim_process'])
