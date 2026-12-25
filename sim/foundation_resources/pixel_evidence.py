"""Audit the motor, images, action budget and paired outcomes of the native pixel panel."""
import argparse
from itertools import combinations
import json
from math import comb
from pathlib import Path

import numpy as np


def metrics(rows):
    rng=np.random.default_rng(20917)
    arms={mode:dict(success=sum(r[mode]['success'] for r in rows),
                    calls=sum(r[mode]['calls'] for r in rows),steps=sum(r[mode]['steps'] for r in rows))
          for mode in rows[0]}
    contrasts={}
    for a,b in [('geometry','frozen_geometry'),('direct','frozen_direct'),('geometry','direct'),
                ('frozen_geometry','frozen_direct'),('geometry','fixed8')]:
        d=np.array([int(r[a]['success'])-int(r[b]['success']) for r in rows])
        wins=int((d>0).sum());losses=int((d<0).sum());n=wins+losses
        val=d[rng.integers(len(d),size=(20000,len(d)))].mean(1)
        contrasts[a+'_minus_'+b]=dict(delta=float(d.mean()),wins=wins,losses=losses,
                    task_bootstrap_ci=np.quantile(val,[.025,.975]).tolist(),
                    exact_p=min(1.,2*sum(comb(n,k) for k in range(min(wins,losses)+1))/2**n))
    return arms,contrasts


def inspect(a):
    n=int(a['steps']);cuts=a['cuts'];plans=a['plans'];actions=a['action']
    if len(actions)!=n or len(plans)!=len(cuts) or int(cuts[0])!=0:
        raise ValueError('Invalid physical trajectory')
    for i,t in enumerate(cuts):
        end=int(cuts[i+1]) if i+1<len(cuts) else n
        if end-t>10 or not np.array_equal(plans[i,:end-t],actions[t:end]):
            raise ValueError('Physical control differs from official sampled plan')
    for t in range(0,n-15,16):
        phases=cuts[(cuts>=t)&(cuts<t+16)]-t
        if len(phases)!=2 or phases[0]!=0 or phases[1] not in range(6,11):
            raise ValueError('Two-query budget violated')
    return dict(success=bool(a['success']),steps=n,calls=len(cuts),complete_blocks=n//16)


def main():
    p=argparse.ArgumentParser();p.add_argument('panel',type=Path);p.add_argument('reference',type=Path)
    args=p.parse_args();root=args.panel
    spec=json.loads((root/'protocol.json').read_text())
    rows=[];cases=[];canonical=[];prefixes=[]
    for c in spec['native_panel']:
        name=f"t{c['task']:02d}_i{c['init']:02d}";allm={}
        for mode in spec['modes']:
            f=root/'native'/(name+'_'+mode+'.npz')
            if not f.exists():break
            with np.load(f) as f:
                allm[mode]={k:f[k] for k in f.files}
        if len(allm)!=len(spec['modes']):continue
        record={m:inspect(a) for m,a in allm.items()}
        fixed=allm['fixed8']
        with np.load(args.reference/'native'/(name+'_fixed8.npz')) as final:
            fields=['steps','success','sim_digest','camera_digest','cuts','plans','action','q','rgb','wrist','frame_times']
            same={k:np.array_equal(fixed[k],final[k]) for k in fields}
        canonical.append(dict(case=name,same=same))
        for first,second in combinations(spec['modes'],2):
            r,other=allm[first],allm[second]
            n=min(len(r['action']),len(other['action']))
            ra,rb=set(r['cuts']),set(other['cuts'])
            fork=next((t for t in range(n) if (t in ra)!=(t in rb)),n)
            obs_end=min(fork+1,n);qa=len([t for t in rb if t<fork])
            fr=np.intersect1d(r['frame_times'][r['frame_times']<=fork],other['frame_times'][other['frame_times']<=fork])
            i=np.searchsorted(r['frame_times'],fr);j=np.searchsorted(other['frame_times'],fr)
            same=dict(sim=np.array_equal(r['sim_digest'],other['sim_digest']),
                      cameras_at_reset=np.array_equal(r['camera_digest'],other['camera_digest']),
                      plans=np.array_equal(r['plans'][:qa],other['plans'][:qa]),
                      commands=np.array_equal(r['action'][:fork],other['action'][:fork]),
                      measured_state=np.array_equal(r['q'][:obs_end],other['q'][:obs_end]),
                      rgb=np.array_equal(r['rgb'][i],other['rgb'][j]),
                      wrist=np.array_equal(r['wrist'][i],other['wrist'][j]),
                      terminal_if_same_schedule=bool(fork<n or (int(r['steps'])==int(other['steps']) and
                                                        bool(r['success'])==bool(other['success']))))
            prefixes.append(dict(case=name,mode=first,other=second,fork=fork,plans=qa,sampled_frames=len(fr),same=same))
        rows.append(record);cases.append(dict(case=c,outcomes=record))
    if not rows:return
    a,d=metrics(rows);report=dict(n=len(rows),arms=a,contrasts=d,cases=cases,
                 canonical_fixed8=canonical,paired_starts=prefixes,
                 all_original_fixed8_exact=all(all(r['same'].values()) for r in canonical),
                 all_predecision_exact=all(all(r['same'].values()) for r in prefixes))
    tmp=root/'outcomes.part';tmp.write_text(json.dumps(report,indent=2));tmp.replace(root/'outcomes.json')
    print(len(rows),a,report['all_original_fixed8_exact'],report['all_predecision_exact'],flush=True)


if __name__=='__main__':main()
