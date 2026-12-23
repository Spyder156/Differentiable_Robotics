"""Matched episode segmentation and one-cut boundary-credit experiments on LIBERO."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence

from chunk_turns import chunk_turns
from one_cut import CUTS, LENGTH, episode_splits
from tokenizer_train5 import ema


def boundaries(cuts):
    """Start and inclusive end of the segment containing each frame."""
    durations = np.diff(cuts)
    return np.stack([np.repeat(cuts[:-1], durations), np.repeat(np.array(cuts[1:]) - 1, durations)], -1)


def load_data(root, ntrain, neval, feature_source, eval_offset):
    paths = sorted((root / 'frozen_feats').glob('episode_*.npz'))
    splits = episode_splits(paths, np.random.default_rng(824), ntrain, neval + eval_offset)
    for split in ("validation", "unseen"):
        splits[split] = splits[split][eval_offset:]
    data = {}
    with np.load(root / 'text_clip.npz') as text:
        words = text['tokens'].astype('float32')
        mask = text['mask']
        language = (words * mask[..., None]).sum(1) / mask.sum(1, keepdims=True)
    with np.load(root / 'tokenizer6/tok8_fixed25/norm.npz') as f:
        norm = dict(f)
    for split, files in splits.items():
        episodes = []
        for path in files:
            with np.load(path) as e:
                action = e['actions']
                if len(action) < LENGTH:
                    continue
                eid, task = int(e['episode_index']), int(e['task_index'])
                feature = np.concatenate([e['cls'], e['grid'].reshape(len(action), -1)], 1)
                x = ema(feature.astype('float32'), 0.25)
                cuts = chunk_turns(x, prominence=0.10, distance=5, W=(5,))
                if feature_source == 'inertia':
                    # Hold DINO-derived cut labels and their length distribution fixed.
                    with np.load(root/'encoder_v1c'/'features_all'/path.name) as trained:
                        assert int(trained['episode_index']) == eid and len(trained['trained']) == len(x)
                        x = ema(trained['trained'].astype('float32'), 0.25)
                else:
                    x = (x-norm['x_mean']) / norm['x_std']
                shuffled = [0, *np.cumsum(np.random.default_rng(87000 + eid).permutation(np.diff(cuts)))]
                event = np.zeros(len(x), bool)
                for f in np.flatnonzero(np.diff(np.sign(action[:, 6]))) + 1:
                    event[max(0, f-4):f+5] = True
                episodes.append(dict(id=eid, task=task, n=len(x), count=len(cuts)-1,
                                     x=x.astype('float16'),
                                     a=((action-norm['a_mean']) / norm['a_std']).astype('float32'),
                                     lang=language[task].astype('float32'), event=event,
                                     geometric=boundaries(cuts), shuffled=boundaries(shuffled)))
        data[split] = episodes
        print('loaded', split, len(episodes), flush=True)
    # Match the total number of training segments, including terminal remainders.
    train = data['train']
    if feature_source == 'inertia':
        sample = np.concatenate([e['x'][::7].astype('float32') for e in train])
        mean, std = sample.mean(0), sample.std(0) + 1e-3
        for episodes in data.values():
            for e in episodes:
                e['x'] = ((e['x'].astype('float32') - mean) / std).astype('float16')
    count = sum(e['count'] for e in train)
    fixed = min(range(2, 121), key=lambda k: abs(sum((e['n']+k-1)//k for e in train)-count))
    for episodes in data.values():
        for e in episodes:
            for name, k in [('fixed', fixed), ('fixed10', 10)]:
                e[name] = boundaries([*range(0, e['n'], k), e['n']])
            for key in ('x','a','lang','event','fixed','fixed10','geometric','shuffled'):
                e[key] = torch.as_tensor(e[key], device='cuda')
    return data, fixed


class Controller(nn.Module):
    """Shared causal mixer, current-observation destination planner and feedback decoder."""
    def __init__(self, input_dim, d=96):
        super().__init__()
        self.visual = nn.Linear(input_dim, d)
        self.text = nn.Linear(512, d)
        self.temporal = nn.GRU(d, d, batch_first=True)
        self.norm = nn.LayerNorm(d)
        self.planner = nn.Sequential(nn.Linear(d, d), nn.GELU(), nn.Linear(d, d))
        self.action = nn.Sequential(nn.Linear(2*d, d), nn.GELU(), nn.Linear(d, 7))

    def mix(self, batch):
        x = pad_sequence([e['x'] for e in batch], batch_first=True)
        lang = torch.stack([e['lang'] for e in batch])
        features = self.visual(x.float()) + self.text(lang)[:, None]
        z, _ = self.temporal(features.tanh())
        return self.norm(z)

    def costs(self, z, a, bounds):
        # bounds has shape [batch, candidates, frames, 2].
        row = torch.arange(len(z), device=z.device)[:, None, None]
        start, end = (z[row, b] for b in bounds.unbind(-1))
        target = end - start
        move = self.planner(start)
        current = z[:, None].expand_as(start)
        def error(displacement):
            pred = self.action(torch.cat([current, start + displacement - current], -1))
            return (pred - a[:, None]).abs().mean(-1)
        return error(target), error(move), (move - target.detach()).square().mean(-1)


WINDOW_MODES = ('credit', 'detached', 'midpoint', 'causal_credit', 'causal_detached')


def causal_hazard(old, middle, latest):
    left, right = middle - old, latest - middle
    turn = (right-left).norm(dim=-1) / (left.norm(dim=-1)+right.norm(dim=-1)+1e-6)
    return ((turn-0.6)/0.1).sigmoid()


def compare(model, batch, mode, rng, train):
    z = model.mix(batch)
    a = pad_sequence([e['a'] for e in batch], batch_first=True)
    n = torch.tensor([e['n'] for e in batch], device=z.device)
    event = pad_sequence([e['event'] for e in batch], batch_first=True)
    if mode in WINDOW_MODES:
        offset = torch.tensor([rng.integers(e['n'] - LENGTH + 1) for e in batch], device=z.device)
        t = torch.arange(LENGTH, device=z.device)
        row = torch.arange(len(z), device=z.device)[:, None]
        idx = offset[:, None] + t
        z, a, event = z[row, idx], a[row, idx], event[row, idx]
        candidates = torch.as_tensor(CUTS, device=z.device)
        first = t < candidates[:, None]
        bounds = torch.stack([torch.where(first, 0, candidates[:, None]),
                              torch.where(first, candidates[:, None]-1, LENGTH-1)], -1)
        bounds = bounds.expand(len(z), -1, -1, -1)
        if mode.startswith('causal_'):
            hazard = causal_hazard(z[:, candidates-6], z[:, candidates-3], z[:, candidates])
            hazard = torch.cat([hazard[:, :-1], torch.ones_like(hazard[:, -1:])], 1)
            survival = torch.cat([torch.ones_like(hazard[:, :1]), (1-hazard[:, :-1]).cumprod(1)], 1)
            weights = hazard * survival
            hard = (weights.cumsum(1) >= 0.5).int().argmax(1)
        else:
            left = z[:, candidates] - z[:, candidates - 5]
            right = z[:, candidates + 5] - z[:, candidates]
            floor = (z[:, 1:] - z[:, :-1]).norm(dim=-1).median(1).values[:, None]
            score = (right-left).norm(dim=-1) / (right.norm(dim=-1)+left.norm(dim=-1)+0.5*floor+1e-8)
            weights = (score / 0.075).softmax(1)
            hard = score.argmax(1)
        if mode == 'midpoint':
            hard = torch.full_like(hard, len(CUTS)//2)
        if not train or mode == 'midpoint':
            bounds = bounds[row[:, 0], hard][:, None]
        valid = torch.ones_like(event)
    else:
        bounds = pad_sequence([e[mode] for e in batch], batch_first=True)[:, None]
        valid = torch.arange(z.shape[1], device=z.device) < n[:, None]
    true, pred, reg = model.costs(z, a, bounds)
    if train and mode in ('credit','detached','causal_credit','causal_detached'):
        base = true + pred + 0.1 * reg
        # Same forward objective in both arms; only predicted-action cost gives
        # the turn geometry direct credit for selecting a cheaper split.
        loss = (weights.detach() * base.mean(-1)).sum(1).mean()
        if mode in ('credit', 'causal_credit'):
            loss = loss + ((weights - weights.detach()) * pred.mean(-1).detach()).sum(1).mean()
    else:
        loss = ((true + pred + 0.1 * reg)[:, 0] * valid).sum() / valid.sum()
    def sums(err):
        return (err[:, 0] * valid).sum(1), (err[:, 0] * event).sum(1)
    return loss, torch.stack([*sums(true), *sums(pred), valid.sum(1), event.sum(1),
                              ((bounds[:, 0, :, 0] == torch.arange(z.shape[1], device=z.device)) * valid).sum(1)], 1)


@torch.no_grad()
def evaluate(model, episodes, mode):
    model.eval()
    rng = np.random.default_rng(390)
    rows = []
    for start in range(0, len(episodes), 8):
        batch = episodes[start:start+8]
        _, values = compare(model, batch, mode, rng, False)
        for e, row in zip(batch, values.tolist()):
            rows.append([e['id'], e['task'], *row])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', required=True, type=Path)
    parser.add_argument('--root', default='/workspace/aktok', type=Path)
    parser.add_argument('--steps', type=int, default=900)
    parser.add_argument('--train', type=int, default=240)
    parser.add_argument('--eval', type=int, default=60)
    parser.add_argument('--features', choices=['dino','inertia'], default='dino')
    parser.add_argument('--eval-offset', type=int, default=0)
    parser.add_argument('--seeds', nargs='+', type=int, default=[11,22,33])
    parser.add_argument('--modes', nargs='+', default=['fixed','geometric','shuffled','fixed10','midpoint','detached','credit'])
    parser.add_argument('--save-models', action='store_true')
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    torch.set_float32_matmul_precision('high')
    data, fixed = load_data(args.root, args.train, args.eval, args.features, args.eval_offset)
    config = dict(features=args.features, eval_offset=args.eval_offset, steps=args.steps, fixed=fixed, seeds=args.seeds, modes=args.modes,
                  ids={k:[e['id'] for e in v] for k,v in data.items()},
                  columns=['episode','task','true','true_event','pred','pred_event','frames','event_frames','segments'])
    (args.out/'config.json').write_text(json.dumps(config))
    for seed in args.seeds:
        for mode in args.modes:
            torch.manual_seed(seed)
            order = np.random.default_rng(seed)
            windows = np.random.default_rng(seed+1000)
            model = Controller(data['train'][0]['x'].shape[1]).cuda()
            opt = torch.optim.AdamW(model.parameters(), lr=3e-4)
            history = []
            for step in range(1,args.steps+1):
                model.train()
                batch = [data['train'][i] for i in order.integers(len(data['train']), size=8)]
                loss, _ = compare(model, batch, mode, windows, True)
                if not torch.isfinite(loss):
                    raise ValueError((seed, mode, step))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.)
                opt.step()
                if step in (args.steps//3, 2*args.steps//3, args.steps):
                    rows = evaluate(model, data['validation'], mode)
                    history.append(sum(r[4] for r in rows)/sum(r[6] for r in rows))
            if args.save_models:
                torch.save(model.state_dict(), args.out/f'{seed}_{mode}.pt')
            results = dict(validation=rows, unseen=evaluate(model,data['unseen'],mode), history=history)
            if mode in ('credit','detached','midpoint'):
                # Keep every weight and window fixed, intervene only on the hard split.
                for split in ('validation','unseen'):
                    results[split+'_forced_mid'] = evaluate(model, data[split], 'midpoint')
                    results[split+'_forced_turn'] = evaluate(model, data[split], 'credit')
            (args.out/f'{seed}_{mode}.json').write_text(json.dumps(results, allow_nan=False))
            print(seed, mode, history, flush=True)


if __name__ == '__main__':
    main()
