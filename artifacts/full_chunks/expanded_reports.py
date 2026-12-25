"""Audit the original anchor and the unchanged physical sources of the 160-start control panel."""
import argparse
import json
import time
from pathlib import Path
from types import SimpleNamespace

from analyze import analyze,load,read,unit
from evidence import report
from lock import sha
from monitor import arm_names,boundaries,write
from supervise import SEEDS,PRIMARY


def main(root):
    manifest=root/'protocol/test.jsonl';units={unit(x) for x in read(manifest)}
    prim=arm_names({p[0]:p for p in PRIMARY},SEEDS);registered={'anchor':{'11':'anchor_fixed10'},**prim}
    anchor=root/'analysis/original_anchor';anchor.mkdir(exist_ok=True,parents=True)
    counts={name:len(boundaries(root,name,units)) for bank in registered.values() for name in bank.values()}
    write(anchor/'coverage.json',dict(recorded=counts,required_per_deployment=len(units)))
    if min(counts.values())==len(units) and not (anchor/'outcomes.json').is_file():
        plan=anchor/'comparison.json'
        write(plan,dict(arms=registered,single_physical_checkpoint=['anchor'],comparisons={p+'_minus_anchor':[p,'anchor'] for p in prim}))
        analyze(SimpleNamespace(root=root,manifest=manifest,plan=plan,out=anchor/'outcomes.json',verify_traces=True))
        report(SimpleNamespace(root=root,manifest=manifest,out=anchor,first='geometry_s11_native',second='anchor_fixed10'))
    second=root/'analysis/whole_control_panel';second.mkdir(exist_ok=True,parents=True)
    controls={'natural':('geometry','native','normal'),'fixed':('geometry','fixed10','normal'),'adaptive':('geometry','quota40','normal'),
        'exogenous':('geometry','phase_random','normal'),'zero':('geometry','fixed10','zero'),'previous':('geometry','fixed10','previous')}
    base=arm_names(controls,SEEDS)
    source_specs=[]
    for w in ('shadow/all','wave2','wave3'):
        m=root/'protocol'/(w+'.jsonl')
        arms={n:{s:('shadow_'+ident if w=='shadow/all' else ident) for s,ident in rows.items()} for n,rows in base.items()}
        keys={unit(r) for r in read(m)}
        coverage={ident:len(boundaries(root,ident,keys)) for models in arms.values() for ident in models.values()}
        source_specs.append((m,arms,coverage))
    write(second/'coverage.json',{m.stem:dict(required=len(read(m)),recorded=coverage) for m,_,coverage in source_specs})
    groups=[('control_pilot',root/'protocol/pilot.jsonl',source_specs[:2],SEEDS),
            ('whole_control_s11',manifest,source_specs,(11,)),('whole_control_s11_s22',manifest,source_specs,(11,22)),
            ('whole_control_panel',manifest,source_specs,SEEDS)]
    for label,cohort,original,seeds in groups:
        second=root/'analysis'/label
        if (second/'outcomes.json').exists():continue
        pieces=[]
        for m,all_arms,coverage in original:
            arms={k:{str(s):bank[str(s)] for s in seeds} for k,bank in all_arms.items()}
            ready=all(coverage[n]==len(read(m)) for bank in arms.values() for n in bank.values())
            pieces.append((m,arms,ready))
        if not all(ready for _,_,ready in pieces):continue
        required={unit(r) for r in read(cohort)}
        joint={name:{seed:{} for seed in seeds} for name in base};provenance={}
        for m,arms,_ in pieces:
            piece=load(root,m,arms,True)
            provenance[m.relative_to(root).as_posix()]=dict(manifest_sha256=sha(m),deployments=arms,
                registration_sha256={ident:sha(root/'protocol/locks'/(ident+'.json')) for arm in arms.values() for ident in arm.values()})
            for n in joint:
                for s in seeds:
                    if joint[n][s].keys()&piece[n][s].keys():raise ValueError('Duplicated physical start across control cohorts')
                    joint[n][s].update(piece[n][s])
        if any(set(r)!=required for bank in joint.values() for r in bank.values()):raise ValueError('Full control panel is incomplete')
        plan=second/'comparison.json'
        write(plan,dict(arms={k:{str(s):v[str(s)] for s in seeds} for k,v in base.items()},source_cohorts=provenance,comparisons={'quota_minus_same_weight_fixed':['adaptive','fixed'],
          'natural_minus_exogenous':['natural','exogenous'],'fixed_normal_minus_zero':['fixed','zero'],'fixed_normal_minus_previous':['fixed','previous']}))
        analyze(SimpleNamespace(root=root,manifest=cohort,plan=plan,out=second/'outcomes.json',verify_traces=True),preloaded=joint)
        old={f"{r['suite']}_t{r['task']:02d}_i{r['init']:02d}" for r in read(pieces[0][0])}
        report(SimpleNamespace(root=root,manifest=cohort,out=second,first='geometry_s11_quota40',second='geometry_s11_fixed10',shadow_ids=old))
    return (second/'outcomes.json').exists() and (anchor/'outcomes.json').exists()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('--once',action='store_true');a=p.parse_args()
    while not main(a.root):
        if a.once:break
        time.sleep(90)
