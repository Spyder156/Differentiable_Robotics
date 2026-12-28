"""Refit recovery gates on one intervention family and replay archived native forks on CPU."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn
from torch.nn import functional as F


FAMILIES = ('mild', 'nominal', 'large')
TARGETS = ('nominal', 'orthogonal', 'diagonal')
SEEDS = (11, 22, 33)
READERS = ('signed', 'direct', 'continue_failure', 'aperture')


def digest(data):
    return sha256(data).hexdigest()


def load_data(root, folder):
    rows, features = [], []
    for path in sorted((root / 'labels' / folder).glob('g*.json')):
        r = json.loads(path.read_text())
        y = {b['chosen']: b['success'] for b in r['branches']}
        assert r['method'] == 'relative' and set(y) == {-1, 0, 1}
        with np.load(path.with_name(path.stem + '_prefix.npz')) as data:
            rgb = data['rgb'][1::2]
            camera = np.stack([np.asarray(Image.fromarray(im).resize((8, 8), Image.Resampling.BOX)) for im in rgb])
            q, prev = data['proprio'][1::2], data['prev_action'][1::2]
        # RGB is never color-indexed or segmented. The instruction enters only as a binary feature.
        base = np.c_[camera.reshape(len(q), -1) / 255, q, prev].astype('float32')
        for goal in (0, 1):
            own = (r['group'] + r['rep'] // 2) % 2 == goal
            rows.append(dict(id=path.stem, group=r['group'], goal=goal, own=own, family=r['condition'],
                             perturbation=r['disturbance'], digest=r['digest'], continue_ok=int(y[-1][goal]),
                             retry_ok=int(y[goal][goal]), aperture=float(abs(q[-1, -1] - q[-1, -2])),
                             contact='correct' if r['initial']['contact'][goal] else
                             'wrong' if r['initial']['contact'][1 - goal] else 'empty'))
            features.append(np.c_[base, np.full(len(q), goal, dtype='float32')])
    return rows, torch.from_numpy(np.stack(features))


class Reader(nn.Module):
    def __init__(self, inputs, kind):
        super().__init__()
        self.kind = kind
        self.frame = nn.Sequential(nn.Linear(inputs, 40), nn.LayerNorm(40), nn.GELU())
        self.mix = nn.GRU(80, 32, batch_first=True)
        self.plane = nn.Linear(32, 2)
        self.value = nn.Linear(32, 1)

    def forward(self, x):
        frame = self.frame(x)
        h = self.mix(torch.cat([frame, torch.diff(frame, dim=1, prepend=frame[:, :1])], -1))[0]
        if self.kind == 'signed':
            p = self.plane(h[:, [-5, -3, -1]])
            v = F.normalize(torch.diff(p, dim=1), dim=-1, eps=.0001)
            return v[:, 0, 0] * v[:, 1, 1] - v[:, 0, 1] * v[:, 1, 0]
        return self.value(h[:, -1]).flatten().tanh()


def target(rows, kind):
    return torch.tensor([1-r['continue_ok'] if kind == 'continue_failure' else
                         r['retry_ok'] - r['continue_ok'] for r in rows], dtype=torch.float32)


def aperture_features(rows):
    # Source-calibrated 1D nonparametric regression using only measured finger joint separation.
    return np.array([r['aperture'] for r in rows])


def fit(rows, x, vrows, v, tests, kind, output, name, seed):
    y, vy = target(rows, kind), target(vrows, kind)
    if kind == 'aperture':
        train = aperture_features(rows)
        def run(r, width):
            w = np.exp(-.5 * ((aperture_features(r)[:, None] - train[None]) / width) ** 2)
            return (w @ y.numpy() + 1e-6 * y.mean().item()) / (w.sum(1) + 1e-6)
        widths = (.0003, .001, .003, .010, .03)
        width = min(widths, key=lambda s: np.mean((run(vrows, s) - vy.numpy()) ** 2))
        return run(vrows, width), run(tests[0], width), {'width_m': width}
    mu, sd = x.mean((0, 1)), x.std((0, 1)).clamp_min(.01)
    x, v, tx = [(a - mu) / sd for a in (x, v, tests[1])]
    torch.manual_seed(seed)
    net = Reader(x.shape[-1], kind)
    opt = torch.optim.AdamW(net.parameters(), lr=.001)
    best = float('inf')
    for i in range(165):
        ix = torch.randint(len(x), (32,))
        loss = (net(x[ix]) - y[ix]).square().mean()
        opt.zero_grad(); loss.backward(); nn.utils.clip_grad_norm_(net.parameters(), 1.); opt.step()
        if (i + 1) % 15 == 0:
            with torch.no_grad():
                pred = net(v); error = (pred - vy).square().mean().item()
            if error < best:
                best, best_step = error, i + 1
                weights = {k: t.clone() for k, t in net.state_dict().items()}
    net.load_state_dict(weights)
    with torch.no_grad():
        a, b = net(v).numpy(), net(tx).numpy()
    path = output / 'models' / f'{name}_{kind}_{seed}.pt'
    torch.save({'model': weights, 'mean': mu, 'std': sd, 'kind': kind}, path)
    return a, b, dict(step=best_step, validation_mse=best, sha256=digest(path.read_bytes()))


def action_online(scores, threshold, budget):
    choices = []
    for i, v in enumerate(scores):
        take = budget > 0 and (len(scores) - i == budget or v > threshold)
        choices.append(int(take)); budget -= int(take)
    assert budget == 0
    return np.array(choices)


def run(root, output):
    torch.set_num_threads(1)
    output.mkdir(parents=True, exist_ok=True); (output / 'models').mkdir(exist_ok=True)
    train, val, test = [load_data(root, p) for p in ('train', 'validation', 'test')]
    fingerprints = [{r['digest'] for r in rows} for rows, _ in (train, val, test)]
    assert not (fingerprints[0] & fingerprints[1] or fingerprints[0] & fingerprints[2] or fingerprints[1] & fingerprints[2])
    states = [{digest(v.tobytes()) for v in np.load(root / bank / 'base_states.npy')} for bank in ('source', 'test_states')]
    assert len(states[1]) == 10 and not states[0] & states[1]
    def take(dataset, filter_fn):
        rows, x = dataset; ix = [i for i, r in enumerate(rows) if filter_fn(r)]
        return [rows[i] for i in ix], x[ix]
    tr, tx = take(test, lambda r: r['family'] in TARGETS and r['perturbation'] == 'none' and r['own'])
    assert len(tr) == len({r['digest'] for r in tr}) == 120
    order = sorted(range(len(tr)), key=lambda i: (tr[i]['group'], digest(('family-transfer-v1|' + tr[i]['id']).encode())))
    tr, tx = [tr[i] for i in order], tx[order]
    clusters = np.array([r['group'] for r in tr]); groups = np.unique(clusters)
    resamples = np.random.default_rng(41427).integers(0, len(groups), (20000, len(groups)))
    ends = np.array([[r['continue_ok'], r['retry_ok']] for r in tr]); gain = ends[:, 1] - ends[:, 0]
    def stats(x):
        counts = [float(x[clusters == g].sum()) for g in groups]
        means = np.array([x[clusters == g].mean() for g in groups]); bounds = np.quantile(means[resamples].mean(1), [.025,.975])
        return dict(count=float(x.sum()), rate=float(x.mean()), layout95=bounds.tolist(), layout_counts=counts)
    def evaluate(scores, th):
        choices = np.zeros(len(tr), dtype=int)
        for g in groups:
            ix = np.where(clusters == g)[0]; choices[ix] = action_online(scores[ix], th, len(ix)//2)
        assert choices.sum() == 60
        return choices, ends[np.arange(len(tr)), choices]
    oracle = np.zeros(len(tr), dtype=int)
    for g in groups:
        ix = np.where(clusters == g)[0]; oracle[ix[np.argsort(-gain[ix], kind='stable')[:len(ix)//2]]] = 1
    random = ends[:,0] + .5 * gain
    def block_stats(y, a):
        ans = {}
        for field in ('family','contact','goal'):
            for value in sorted({r[field] for r in tr}):
                ix = np.array([r[field] == value for r in tr]); ans[f'{field}:{value}'] = dict(solved=int(y[ix].sum()), n=int(ix.sum()), calls=int(a[ix].sum()))
        return ans
    output_rows = {name: [] for name in FAMILIES}
    evidence = dict(scope='Retrospective replay of physically measured competing outcomes. One fixed post-lift decision per prefix.',
                    source_state_hashes=len(states[0]), test_state_hashes=len(states[1]), disjoint_state_banks=True,
                    distinct_prefix_counts=dict(zip(('source_train','source_validation','all_test'),map(len,fingerprints))),
                    test=dict(requests=len(tr), retakes=60, layouts=len(groups), goal_counts=dict(Counter(r['goal'] for r in tr)),
                              gains={str(k):int((gain==k).sum()) for k in (-1,0,1)}, random=stats(random),
                              oracle=stats(ends[np.arange(len(tr)),oracle]), always_retry=stats(ends[:,1]),
                              always_continue=stats(ends[:,0])), families={})
    for family in FAMILIES:
        row, x = take(train, lambda r: r['family'] == family); vr, vx = take(val,lambda r: r['family'] == family)
        assert len(row) == 128 and len(vr) == 32
        ysource = np.array([r['retry_ok'] - r['continue_ok'] for r in row])
        fr = dict(source_unique_histories=len({r['digest'] for r in row}),
                  source_validation_histories=len({r['digest'] for r in vr}),
                  source_payoff_counts={str(k):int((ysource==k).sum()) for k in (-1,0,1)}, policies={}, contrasts={})
        placed, choices = {}, {}
        for kind in READERS:
            vpred, tpred, models = [], [], {}
            for seed in ((11,) if kind == 'aperture' else SEEDS):
                a,b,m = fit(row, x, vr, vx, (tr,tx), kind, output, family, seed)
                vpred.append(a); tpred.append(b); models[str(seed)]=m
            for label, a, b in [(str(s),v,t) for s,v,t in zip(SEEDS,vpred,tpred)] + [('ensemble',np.mean(vpred,axis=0),np.mean(tpred,axis=0))]:
                threshold = float(np.median(a)); d,y = evaluate(b,threshold); key = kind+'_'+label
                choices[key],placed[key] = d,y
                fr['policies'][key]=dict(success=stats(y), calls=int(d.sum()), threshold=threshold, stratified=block_stats(y,d),
                                         vs_random=stats(y-random), vs_oracle=stats(y-ends[np.arange(len(tr)),oracle]))
                if label=='ensemble':
                    fr['policies'][key]['training']=models
                for r,score,decision,end in zip(tr,b,d,y):
                    output_rows[family].append(dict(id=r['id'],goal=r['goal'],reader=key,layout=r['group'],score=float(score),retry=int(decision),placed=int(end)))
        for a,b in [('signed','direct'),('signed','continue_failure'),('direct','continue_failure'),('signed','aperture'),('direct','aperture')]:
            fr['contrasts'][a+'_minus_'+b]=stats(placed[a+'_ensemble']-placed[b+'_ensemble'])
        evidence['families'][family]=fr
    # Same prefix, same instruction, two alternative events *after* the choice.
    twin = [r for r in test[0] if r['own'] and r['family']=='nominal']; constraint=[]
    for g in groups:
        subset = [r for r in twin if r['group']==g]; assert len(subset)==8
        units = sorted({r['digest'] for r in subset}); assert len(units)==4
        reward = np.array([[r['retry_ok']-r['continue_ok'] for r in subset if r['digest']==h] for h in units]); assert reward.shape==(4,2)
        base = sum(r['continue_ok'] for r in subset)
        constraint.append(dict(layout=int(g),same_observation_bound=int(base + np.sort(reward.sum(1))[-2:].sum()),
                               future_aware_oracle=int(base+np.sort(reward.flatten())[-4:].sum()),
                               unequal_gains=int((reward[:,0]!=reward[:,1]).sum())))
    evidence['future_event_bound']=constraint
    (output/'results.json').write_text(json.dumps(evidence,indent=2,allow_nan=False))
    with (output/'decisions.jsonl').open('w') as f:
        for family,rows in output_rows.items():
            for r in rows:f.write(json.dumps(dict(source=family,**r))+'\n')
    (output/'manifest.json').write_text(json.dumps(tr,indent=2))


if __name__ == '__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('archive',type=Path); parser.add_argument('output',type=Path)
    args=parser.parse_args();run(args.archive,args.output)
