"""I/O and training-only transforms for physical grasp branch histories."""
from __future__ import annotations

import json
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch

from policy import robot_channels


TASK = 'LIVING_ROOM_SCENE6_put_the_white_mug_on_the_plate'
CONTEXT = 48


def read_manifest(path):
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    if len({str(r['id']) for r in rows}) != len(rows):
        raise ValueError('Duplicate trial ids')
    return rows


def training_digest(rows):
    keys = ('id', 'split', 'group', 'path', 'continue_success', 'replan_success')
    summary = [{k: r.get(k) for k in keys} for r in sorted(rows, key=lambda row: str(row['id']))]
    return sha256(json.dumps(summary, sort_keys=True).encode()).hexdigest()


def load_history(row, dataset, feature_dir, source):
    path = Path(dataset) / row['path']
    with np.load(path) as f:
        decision = int(f['decision_idx']) if 'decision_idx' in f else len(f['proprio']) - 1
        end = decision + 1
        if not 1 <= end <= len(f['proprio']) or len(f['prev_action']) != len(f['proprio']):
            raise ValueError(f'Invalid decision index or alignment in {path}')
        start = max(0, end-CONTEXT)
        proprio = f['proprio'][start:end].astype('float32')
        actions = f['prev_action'][start:end].astype('float32')
    if source == 'none':
        visual = np.empty((end-start,0), dtype='float32')
    else:
        with np.load(Path(feature_dir)/path.name) as cache:
            if source == 'relation':
                from relation import relation_features
                features=relation_features(cache['uv'],cache['confidence'],cache['hw'],row['instruction'])
            else:
                features=cache[source]
            if len(features) < end:
                raise ValueError(f'Feature history ends before the decision in {path}')
            visual = features[start:end].copy()
    return visual, proprio, actions


def fit_transform(histories, rank, device):
    generator = np.random.default_rng(1717)
    sample = [v[np.linspace(0,len(v)-1,min(12,len(v)),dtype=int)] for v,_,_ in histories]
    x = np.concatenate(sample)
    x = x[generator.choice(len(x), size=min(len(x),768), replace=False)]
    x = torch.as_tensor(x, device=device).float()
    vmean = x.mean(0)
    if x.shape[1]:
        centered = x - vmean
        maxrank = min(rank+8, *centered.shape)
        _,_,v = torch.pca_lowrank(centered, q=maxrank, center=False, niter=3)
        basis = v[:, :min(rank,maxrank)]
        vsd = (centered@basis).std(0,unbiased=False).clamp_min(1e-5)
    else:
        basis = x.new_empty(0,0); vsd = x.new_empty(0)
    sensor = torch.cat([robot_channels(torch.tensor(p)[None],torch.tensor(a)[None])[0] for _,p,a in histories]).to(device)
    return dict(vmean=vmean, basis=basis, vsd=vsd,
                rmean=sensor.mean(0), rsd=sensor.std(0,unbiased=False).clamp_min(1e-4))


def make_batch(histories, transform, goals):
    device = transform['vmean'].device
    lengths = torch.tensor([len(p) for _,p,_ in histories], device=device)
    size, length = len(histories), int(lengths.max())
    vbatch = torch.zeros(size,length,len(transform['vsd']), device=device)
    rbatch = torch.zeros(size,length,len(transform['rmean']), device=device)
    abatch = torch.zeros(size,length,7, device=device)
    for i,(v,p,a) in enumerate(histories):
        n = len(p)
        if p.shape != (n,8) or a.shape != (n,7) or len(v) != n:
            raise ValueError('Expected aligned [T,8] proprio and [T,7] previous motor commands')
        a = torch.as_tensor(a,device=device).float()
        p = torch.as_tensor(p,device=device).float()
        abatch[i,:n] = a
        r = robot_channels(p[None],a[None])[0]
        rbatch[i,:n] = ((r-transform['rmean'])/transform['rsd']).clamp(-8,8)
        if v.shape[1]:
            v = torch.as_tensor(v,device=device).float()
            vbatch[i,:n] = (((v-transform['vmean'])@transform['basis'])/transform['vsd']).clamp(-8,8)
    return dict(vision=vbatch,robot=rbatch,actions=abatch,lengths=lengths,goal_ids=torch.tensor(goals,device=device))


def cpu_transform(transform):
    return {k:v.detach().cpu() for k,v in transform.items()}
