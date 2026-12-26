"""Audit the native equal-query contracts and paired uncertainty on complete registered waves."""
import argparse
import json
from pathlib import Path
import numpy as np


def interval(values,groups):
    values=np.asarray(values)
    group_array=np.asarray(groups)
    clusters=[values[group_array==s] for s in sorted(set(groups))]
    sizes=np.array([len(v) for v in clusters])
    sums=np.array([v.sum() for v in clusters])
    idx=np.random.default_rng(271226).integers(0,len(clusters),(10000,len(clusters)))
    boot=sums[idx].sum(axis=1)/sizes[idx].sum(axis=1)
    return np.quantile(boot,[.025,.975]).tolist()


def evaluate(root):
    spec=json.loads((root/'protocol.json').read_text());modes=spec['modes']
    rows=[];pending=[]
    taskinfo={r['task']:r for r in spec['instructions']}
    for r in spec['native_panel']:
        stamp=f"t{r['task']:02d}_i{r['init']:02d}"
        paths={m:root/'native'/f'{stamp}_{m}.npz' for m in modes}
        if not all(p.is_file() for p in paths.values()):
            pending.append(stamp);continue
        values={};resets=set();first_commands=[]
        for mode,path in paths.items():
            with np.load(path) as trial:
                resets.add((str(trial['sim_digest']),str(trial['camera_digest'])))
                cuts=trial['cuts'];n=int(trial['steps'])
                first_commands.append(trial['action'][:min(n,16)].copy())
                if mode=='fixed8' and np.any(cuts%8):raise ValueError('Fixed schedule changed')
                if np.any(cuts[:np.searchsorted(cuts,16)]%8):raise ValueError('First block should be shared')
                if len(trial['action'])!=n or len(trial['plans'])!=len(cuts):raise ValueError('Trace shape mismatch')
                for b in range(n//16):
                    block=cuts[(cuts>=16*b)&(cuts<16*(b+1))]-16*b
                    if len(block)!=2 or block[0]!=0 or block[1] not in (6,8,10):raise ValueError('Query quota violated')
                values[mode]=dict(solved=int(trial['success']),steps=n,calls=len(cuts),
                                  early=int((cuts%16==6).sum()),late=int((cuts%16==10).sum()))
        if len(resets)!=1:raise ValueError('Native reset differs across methods')
        common=min(map(len,first_commands))
        error=max(float(np.max(np.abs(a[:common]-first_commands[0][:common]))) for a in first_commands)
        if error>1e-5:raise ValueError(f'Initial commands differ across policies, maximum {error}')
        rows.append(dict(task=r['task'],init=r['init'],scene=taskinfo[r['task']]['scene'],initial_command_max_error=error,arms=values))
    if not rows:raise ValueError('No complete paired starts')
    arms={m:{k:sum(r['arms'][m][k] for r in rows) for k in rows[0]['arms'][m]} for m in modes}
    for m in modes:arms[m]['calls_per_100']=100*arms[m]['calls']/arms[m]['steps']
    primary=spec['primary'];contrasts={}
    for mode in modes:
        if mode==primary:continue
        delta=np.array([r['arms'][primary]['solved']-r['arms'][mode]['solved'] for r in rows])
        contrasts[mode]=dict(difference=float(delta.mean()),wins=int((delta==1).sum()),losses=int((delta==-1).sum()),
                             task_ci=interval(delta,[r['task'] for r in rows]),scene_ci=interval(delta,[r['scene'] for r in rows]))
    report=dict(complete=not pending,n=len(rows),pending=pending,arms=arms,contrasts=contrasts,rows=rows)
    (root/'native_report.json').write_text(json.dumps(report,indent=2))
    print('Complete starts',len(rows),'/',len(spec['native_panel']),{m:a['solved'] for m,a in arms.items()})


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);evaluate(parser.parse_args().root)
