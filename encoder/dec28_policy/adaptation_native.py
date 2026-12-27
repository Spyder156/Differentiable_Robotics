"""Compare the pre-reward and validation-selected clocks under the identical real motor."""
import json
import time
from pathlib import Path
import numpy as np
from train_actor import ROOT,REPRS,SEEDS,atomic
from native_engine import Assets,Native,TEST


def run():
    native=Native(ROOT,18765);cases=[c for c in TEST if c[2]==9]
    try:
        for seed in SEEDS:
            for rep in REPRS:
                tag=f'{rep}_{seed}'
                while not (ROOT/'native'/(tag+'.complete')).exists():time.sleep(15)
                b=Assets(ROOT,rep,seed)
                for kind in ('signed','direct'):
                    label=tag+'_'+kind;bank,th,source=b.clock(kind,'offline')
                    chosen=json.loads((ROOT/'episodic'/(label+'.json')).read_text())
                    source_dir=ROOT/'native/test'/label;reference=source_dir
                    if source!=chosen['weights']:
                        reference=ROOT/'native/offline_clock'/label
                        native.run(b,kind,bank,th,source,cases,reference)
                    rows=[]
                    for su,t,i in cases:
                        name=f'{su}_{t}_{i}_r0.npz';sel=source_dir/name;off=reference/name
                        with np.load(sel) as x,np.load(off) as y:
                            if str(x['clock'])!=chosen['weights'] or str(y['clock'])!=source or str(x['actor'])!=str(y['actor']):
                                raise ValueError('Clock isolation failed')
                            rows.append(dict(suite=su,task=t,init=i,seed=seed,raw_offline=bool(y['success']),raw_selected=bool(x['success']),
                                             exact_start=bool(x['reset']==y['reset'] and x['camera']==y['camera']),
                                             reference=str(off.relative_to(ROOT)),selected=str(sel.relative_to(ROOT))))
                    folder=ROOT/'adaptation';folder.mkdir(exist_ok=True)
                    atomic(folder/(label+'.json'),dict(motor=b.ck,clock=kind,representation=rep,seed=seed,identical=source==chosen['weights'],
                         offline=source,deployed=chosen['weights'],physical_additional=len(cases) if reference!=source_dir else 0,rows=rows))
    finally:native.close()


if __name__=='__main__':run()
