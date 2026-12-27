"""Register new source counterfactuals and an independent visual-renewal test."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np


def register(h):
    prev=h/'dec28_timing_tree';out=h/'dec28_timing_values';out.mkdir(exist_ok=True)
    original=json.loads((prev/'protocol.json').read_text())
    source=json.loads((h/'dec28_straight/counterfactual/protocol.json').read_text())['rows']
    donors=sorted({c['donor'] for c in source if c['split']=='train'})
    tasks=sorted({(r['suite'],r['task']) for r in original['cases'] if r['split']=='train'})
    excluded={r['task'] for r in original['cases'] if r['split']=='test' and r['suite']=='90'}
    rest=sorted(set(range(90))-excluded)
    evaluation=sorted(rest,key=lambda t:sha256(f'timing-value-final-198:{t}'.encode()).hexdigest())[:24]
    rng=np.random.default_rng(94132);cases=[]
    for split,roster,starts in [('train',tasks,(3,11,23,32,47)),('test',[('90',t) for t in evaluation],(29,))]:
        for suite,task in roster:
            for init in starts:
                for g in range(3):
                    a=int(rng.integers(8));b=(a+int(rng.choice([2,3,5,6])))%8
                    cases.append(dict(split=split,suite=suite,task=task,init=init,goal=g,key=f'{split}_{suite}_{task:02}_{init:02}_g{g}',
                           donor=donors[int(rng.integers(len(donors)))],history=int(rng.integers(16,43)),
                           reference=[1+8*int(rng.integers(2))+a,1+8*int(rng.integers(2))+b],condition=('clean','early_gain','late_gain')[g],
                           gain=[1.,1.] if g==0 else rng.permutation([.55,1.45]).tolist()))
    val=[c for c in original['cases'] if c['split']=='val'];cases+=val
    plan=dict(cases=cases,commands_xy=original['commands_xy'],motor_bank_sha256=original['motor_bank_sha256'],
        previous=sha256((prev/'summary.json').read_bytes()).hexdigest(),observed='Previous held-out original timing tree had equal 19.5 mm signed vs direct, fixed 18.9, best available 16.5; 34/132 had both within/beyond 5mm futures. These earlier test outcomes and states are excluded from fitting and from the new test.',
        source='Add 180 completely new source roots to 72 originals, with three matched gain conditions. Retain all 18 original validation roots on six separate task IDs; keep prior and expanded exact-expectation readouts. New causal decision-specific readers learn late-minus-early cost: stage two has an exact target from forked terminal outcomes, and stage one uses the physically attained values of stage-two actions predicted out-of-fold by task. No human phase, cutting rule or cross-episode alignment labels.',
        compare='Two shared-capacity stagewise causal GRUs (signed curvature vs direct), original and expanded exact-expectation gates, fixed-eight and constant schedules. Independent model-based timing rule simulates continuing or refreshing to the end of the active block in the frozen source-derived visual action world. No terminal position or hidden actuator schedule enters any deployed reader.',
        test='72 new requests on 24 hash-selected LIBERO-90 IDs disjoint from the first timing roster and all timing-training instructions by ID. One new init per task, three different donor prefixes/goals. Primary paired signed-vs-direct terminal mm for the stagewise model; fixed and source-size controls, within 5mm and observed tick choices secondary. Bootstrap task IDs. Directly replay first eight cases with both new gates plus analytic lookahead, 24 additional native executions. Lock source fits before test collector starts.')
    raw=json.dumps(plan,indent=1);p=out/'protocol.json'
    if p.exists() and p.read_text()!=raw:raise ValueError('Changed registration')
    p.write_text(raw)
    for d in ('train','val','test','verify'): (out/d).mkdir(exist_ok=True)
    print('new native roots',len(cases)-len(val),'reused validation',len(val))


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hdd',type=Path);register(p.parse_args().hdd)
