"""Train causal AE readouts for the next 1–10, 11–25 and 26–50 control steps."""

import argparse
import gzip
import json
from pathlib import Path
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'v3'), str(ROOT / 'v5')]
from active_data import ActiveData, TASKS

BOUNDARIES = (0, 10, 25, 50)


class Head(nn.Module):
    def __init__(self, dimensions, kind):
        super().__init__()
        self.project = nn.Sequential(nn.Linear(dimensions, 56), nn.LayerNorm(56), nn.GELU())
        self.sequence = nn.GRU(56, 48, batch_first=True) if kind == 'gru' else None
        self.out = nn.Sequential(nn.Dropout(.20), nn.Linear(48 if self.sequence else 56, 3))

    def forward(self, features, state=None):
        encoded = self.project(features)
        if self.sequence is not None:
            encoded, state = self.sequence(encoded, state)
        return self.out(encoded), state


def materialize(data, args):
    if args.view == 'pooled':
        return np.asarray(data.raw('ae')[:data.n_queries], dtype=np.float32)
    if args.view == 'layers':
        return np.concatenate([data.raw(k)[:data.n_queries].reshape(data.n_queries, -1)
                               for k in ('a5', 'a11', 'a17', 'a18')], axis=-1).astype(np.float32)
    token = np.load(args.tokens / 'tok_final.npy', mmap_mode='r')
    stats = np.load(args.tokens / 'tok_stats.npy', mmap_mode='r')
    if len(token) != data.n_queries or len(stats) != data.n_queries:
        raise ValueError('AE token cache does not share the query clock')
    token = token.reshape(data.n_queries, 4, 4, 64)
    return np.concatenate((token[:, -1].reshape(data.n_queries, -1),
                           (token[:, -1] - token[:, 0]).reshape(data.n_queries, -1), stats), axis=-1)


def supervision(data):
    n = data.n_recent
    y = np.zeros((n, data.T, 3), dtype=np.float32)
    valid = np.zeros((n, data.T), dtype=np.float32)
    for i, row in enumerate(data.rows[:n]):
        if not row['events'] and row['status'] != 'labeled':
            continue
        steps = np.asarray(row['clocks'])
        a = y[i, :len(steps)]
        confidence = {'labeled': 1., 'automatic': .72, 'pending': .38}[row['status']]
        valid[i, :len(steps)] = confidence
        for event in row['events']:
            delta = event['a'] - steps
            for j, (lo, hi) in enumerate(zip(BOUNDARIES[:-1], BOUNDARIES[1:], strict=True)):
                a[:, j] = np.maximum(a[:, j], (lo < delta) & (delta <= hi))
    return torch.from_numpy(y), torch.from_numpy(valid)


def data_features(raw, data, train):
    fit = raw[data.query_ids(train)]
    center = fit.mean(0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(fit.std(0), 1e-4).astype(np.float32)
    normalized = np.clip((raw - center) / scale, -7, 7)
    x = data.pad(normalized)
    task = np.eye(len(TASKS), dtype=np.float32)[data.task[:data.n_recent].numpy()]
    task = np.broadcast_to(task[:, None, :], (*x.shape[:2], len(TASKS)))
    return torch.from_numpy(np.concatenate((x, task, data.phase[:data.n_recent].numpy()), axis=-1)), center, scale


def infer(model, x, ids):
    model.eval()
    with torch.inference_mode():
        return np.concatenate([model(x[batch])[0].numpy() for batch in np.array_split(ids, (len(ids) + 63) // 64)])


def fit(raw, data, args, target, known, train, prediction, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x, center, scale = data_features(raw, data, train)
    net = Head(x.shape[-1], args.kind)
    opt = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.025)
    y, w = target[train], known[train]
    prevalence = (y * w[..., None]).sum((0, 1)) / w.sum()
    positive = ((1 - prevalence) / prevalence.clamp_min(.003)).sqrt().clamp(1, 8)
    for _ in range(args.epochs):
        net.train()
        for ids in np.array_split(rng.permutation(train), (len(train) + 47) // 48):
            logits, _ = net(x[ids])
            mask, a = known[ids], target[ids]
            loss = F.binary_cross_entropy_with_logits(logits, a, pos_weight=positive, reduction='none')
            loss = (loss.mean(-1) * mask).sum() / mask.sum().clamp_min(1)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.)
            opt.step()
    return {part: infer(net, x, ids) for part, ids in prediction.items()}, {
        'state': net.state_dict(), 'center': torch.from_numpy(center), 'scale': torch.from_numpy(scale),
        'dimension': x.shape[-1]}


def write_scores(path, data, ids, logits):
    with gzip.open(path, 'wt') as h:
        for row, pred in zip(data.subset(ids), logits, strict=True):
            h.write(json.dumps({'id': row['id'], 'logits': pred[:len(row['clocks'])].tolist()}, allow_nan=False) + '\n')


def run(args):
    torch.set_num_threads(args.threads)
    data = ActiveData(args.cache, args.layers, args.assignment)
    args.out.mkdir(parents=True, exist_ok=False)
    raw = materialize(data, args)
    target, known = supervision(data)
    order, oof = [], []
    seeds = (317, 881)[:args.seeds]
    for fold in range(3):
        train, dev = data.folds(fold)
        order.extend(dev)
        fitted = [fit(raw, data, args, target, known, train, {'oof': dev}, seed)[0]['oof'] for seed in seeds]
        oof.extend(np.mean(fitted, axis=0))
        print(args.view, args.kind, 'fold', fold, 'queries', sum(data.lengths[dev]), flush=True)
    write_scores(args.out / 'oof.gz', data, order, oof)
    prediction = {'cal': data.members['calibration'], 'val': data.members['validation']}
    fitted = [fit(raw, data, args, target, known, data.members['fit'], prediction, seed) for seed in seeds]
    for part, ids in prediction.items():
        write_scores(args.out / f'{part}.gz', data, ids, np.mean([scores[part] for scores, _ in fitted], axis=0))
    torch.save({'schema': 'adaptive-v4-ae-v1', 'view': args.view, 'kind': args.kind, 'bounds': BOUNDARIES,
                'members': [state for _, state in fitted]}, args.out / 'ae.pt')
    print(args.out, 'ready', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('cache', 'layers', 'assignment', 'tokens', 'out'):
        parser.add_argument(f'--{name}', type=Path, required=True)
    parser.add_argument('--view', choices=('pooled', 'layers', 'tokens'), required=True)
    parser.add_argument('--kind', choices=('mlp', 'gru'), required=True)
    parser.add_argument('--epochs', type=int, default=7)
    parser.add_argument('--seeds', type=int, choices=(1, 2), default=2)
    parser.add_argument('--threads', type=int, default=2)
    run(parser.parse_args())
