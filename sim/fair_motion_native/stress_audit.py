"""Compare the two physical displacement directions with the same undisturbed trajectory."""
import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from audit import first,write


def run(root,full=False):
    results={}
    for folder in root.rglob('stress'):
        for exposure in folder.iterdir():
            if not exposure.is_dir() or not (exposure/'trials').exists():continue
            reference=exposure.parent.parent/'final'/exposure.name
            rows=[]
            for path in sorted(exposure.glob('trials/*/*.npz')):
                tag=path.parent.name
                base=path.stem.rsplit('_',1)[0]+'_nominal';neutral=reference/'trials'/tag/(base+'.npz')
                if not neutral.exists():continue
                result=exposure/'pulse_checks'/tag/(path.stem+'.json')
                if result.is_file() and not full:rows.append(json.loads(result.read_text()));continue
                with np.load(path) as pulsed,np.load(neutral) as clean:
                    n=min(int(clean['steps']),int(pulsed['steps']));prefix=min(n,23)
                    rc=json.loads(str(pulsed['shift']));same=np.array_equal(pulsed['start'],clean['start'])
                    diffs={key:first(pulsed[key][:prefix],clean[key][:prefix]) for key in ('img','wrist_img','a','q','prev')}
                    act_clock=first(np.isin(np.arange(n),pulsed['launch']),np.isin(np.arange(n),clean['launch']))
                    corr={key:first(pulsed[key][:n],clean[key][:n]) for key in ('img','wrist_img','a','q')}
                    row=dict(tag=tag,id=path.stem,nominal=base,steps_common=n,strict_start=bool(same),reference_prefix_ticks=prefix,
                        prefix_first_differences=diffs,strict_pre_pulse=bool(same and all(v is None for v in diffs.values())),
                        first_changed_query=act_clock,first_changed_observations=corr,requested_shift=float(pulsed['dy']),
                        actual_position_change=(np.asarray(rc['immediately_after'])-rc['before']).tolist() if rc else None,
                        target=rc['target'] if rc else None,shift_tick=22 if rc else None,
                        success=[bool(clean['success']),bool(pulsed['success'])])
                write(result,row);rows.append(row)
            counts=Counter();stats={}
            for tag in sorted({r['tag'] for r in rows}):
                rr=[r for r in rows if r['tag']==tag];stats[tag]=dict(n=len(rr),baseline=sum(r['success'][0]for r in rr),
                    shifted=sum(r['success'][1]for r in rr),strict=sum(r['strict_pre_pulse']for r in rr),
                    early_changes=sum(r['first_changed_query'] is not None and r['first_changed_query']<=22 for r in rr))
            results[str(exposure.relative_to(root))]=dict(matched=len(rows),strict=sum(r['strict_pre_pulse']for r in rows),per_policy=stats,
                exceptions=[r for r in rows if not r['strict_pre_pulse']],cases=rows)
    write(root/'physical_shift_checks.json',results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--full',action='store_true');a=p.parse_args();run(a.root,a.full)
