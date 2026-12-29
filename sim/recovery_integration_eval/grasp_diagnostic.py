"""A prespecified privileged state intervention. No gate learning or selection from outcomes."""
import argparse
from pathlib import Path
from common import read,save,paired


def diagnose(root,scope):
    if scope=='historical':
        rows=read(root/'analysis/historical_cases.json')
        scopes={'reference_retry':'late_retry'}
        stems=('goal','candidate_realized')
        state=lambda r:r['histories']['late_retry']['current']
    else:
        rows=read(root/f'analysis/native_{scope}_cases.json')
        scopes={'reference_retry':'late_retry','act_query':'late_refresh'}
        stems=('success','candidate_realized')
        state=lambda r:r['decision_stage']['late']
    results={}
    for actuator,command in scopes.items():
        groups={}
        for name,pool in [('all',rows),('six_represented',[r for r in rows if not r['heldout']]),('three_holdout',[r for r in rows if r['heldout']])]:
            if not pool:continue
            times=[state(r) for r in pool]
            choices=['carry' if s is None or s==3 else command for s in times]
            goals=[r['arms'][a][stems[0]] for r,a in zip(pool,choices)];tasks=[r['task'] for r in pool]
            early='early_retry' if command=='late_retry' else 'early_refresh'
            groups[name]=dict(calls=choices.count(command),late_held=sum(s==3 for s in times),unavailable=times.count(None),
                vs_carry=paired(goals,[r['arms']['carry'][stems[0]] for r in pool],tasks),
                vs_always_late=paired(goals,[r['arms'][command][stems[0]] for r in pool],tasks),
                vs_always_early=paired(goals,[r['arms'][early][stems[0]] for r in pool],tasks),
                total_controls=sum(r['arms'][a]['steps'] for r,a in zip(pool,choices)))
        results[actuator]=groups
    receipt=dict(scope=scope,source_rule='Always wait. On the baseline carry path, observe actual bilateral grasp of the named target and its height at the late opportunity. Carry if height is ≥25 mm above reset while grasped; else issue candidate. If baseline has already finished, carry. No policy weight, threshold or case selected using any outcome. This privileged diagnostic is neither a deployed camera policy nor an oracle upper bound.',result=results)
    save(root/f'analysis/grasp_diagnostic_{scope}.json',receipt)
    return receipt


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('study',type=Path);p.add_argument('scope',choices=['historical','source','test']);a=p.parse_args();print({k:v['all'] for k,v in diagnose(a.study,a.scope)['result'].items()})
