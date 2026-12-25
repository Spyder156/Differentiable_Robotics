"""Quantify trajectory smoothness and concentration on held-out demonstrations."""
import argparse
import json
from pathlib import Path
import numpy as np
from anchor import BASE,original


def measures(x):
    x=x.astype('float32');delta=np.diff(x,axis=0);speed=np.linalg.norm(delta,axis=1);moving=speed[speed>1e-6]
    floor=max(1e-6,.1*np.median(moving)) if len(moving) else 1e-6
    mask=(speed[:-1]>floor)&(speed[1:]>floor)
    if mask.any():
        cs=np.sum(delta[:-1][mask]*delta[1:][mask],axis=1)/(speed[:-1][mask]*speed[1:][mask]);angle=float(np.median(np.degrees(np.arccos(cs.clip(-1,1)))))
    else:angle=None
    frames=x[np.linspace(0,len(x)-1,min(len(x),48),dtype=int)];frames=frames-frames.mean(0)
    eig=np.linalg.eigvalsh(frames@frames.T).clip(0,None)[::-1];total=eig.sum()
    return dict(median_full_dim_turn_deg=angle,eligible=int(mask.sum()),samples=len(frames),top3_variance=float(eig[:3].sum()/total),participation_ratio=float(total**2/(eig@eig)))


def main(base):
    root=BASE.parent.parent;meta=json.loads((base/'cache/manifest.json').read_text());results={}
    for split in ('validation','unseen'):
        rows=[]
        for row in meta['splits'][split]:
            p=row['file']
            with np.load(root/'frozen_feats'/p) as z:raw=np.concatenate([z['cls'],z['grid'].reshape(len(z['cls']),-1)],1).astype('float32')
            with np.load(root/'encoder_v1c/features_all'/p) as z:inertia=z['trained']
            with np.load(base/'cache/episodes'/p) as z:surface=z['z']
            values={key:measures(x) for key,x in [('raw',raw),('ema',original.ema(raw,.25)),('inertia',inertia),('language_surface',surface)]}
            rows.append(dict(episode=row['id'],task=row['task'],frames=len(raw),values=values))
        summary={k:{m:float(np.median([r['values'][k][m] for r in rows if r['values'][k][m] is not None])) for m in ('median_full_dim_turn_deg','top3_variance','participation_ratio')} for k in values}
        results[split]=dict(episodes=rows,median_episode=summary);print(split,summary,flush=True)
    (base/'representation.json').write_text(json.dumps(results,allow_nan=False))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('base',type=Path);main(p.parse_args().base)
