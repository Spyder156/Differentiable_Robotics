"""Compare the four newly executed plan-only arms with the three original scene clocks."""
import argparse
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from pixel_evidence import shared_prefix


def load(path):
    with np.load(path) as data:
        return {k:data[k] for k in data.files}


def main():
    p=argparse.ArgumentParser();p.add_argument('study',type=Path)
    p.add_argument('--panel',choices=['plan_native_long','plan_native_new'],default='plan_native_new')
    a=p.parse_args();panel=a.study/a.panel
    baseline=a.study/('unseen_instructions' if a.panel.endswith('new') else 'foundation_clock')
    spec=json.loads((panel/'protocol.json').read_text())
    pairs=[];missing=[];tasks=0
    for case in spec['native_panel']:
        key=f"t{case['task']:02d}_i{case['init']:02d}"
        paths={mode:panel/'native'/(key+'_'+mode+'.npz') for mode in spec['modes']}
        paths.update({'original_'+m:baseline/'native'/(key+'_'+m+'.npz') for m in ['geometry','free','fixed8']})
        if not all(path.is_file() for path in paths.values()):
            missing.append(key)
            continue
        traces={mode:load(path) for mode,path in paths.items()}
        for left,right in combinations(traces,2):
            v=shared_prefix(traces[left],traces[right])
            pairs.append(dict(key=key,left=left,right=right,**v))
        tasks+=1
    fail=[r for r in pairs if not all(r['same'].values())]
    report=dict(tasks=tasks,pairs=len(pairs),missing=missing,flagged=fail,all_pairs=pairs)
    tmp=panel/'pairing.part';tmp.write_text(json.dumps(report,indent=2));tmp.replace(panel/'pairing.json')
    print(tasks,len(pairs),len(fail),[(r['key'],r['left'],r['right'],[k for k,v in r['same'].items() if not v]) for r in fail][:10])


if __name__=='__main__':main()
