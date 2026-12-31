"""Count distinct initial scenes and counterfactual histories, retaining correlated source strata."""
import hashlib
import json
import numpy as np
from register import ROOT,FORK,seal,sha


def counts(split):
    base=FORK/split;release=base/'release'
    with np.load(release/'compact.npz')as z,np.load(release/'rewards.npz')as y:
        ids=z['id'].tolist();groups=z['scene'].tolist();ticks=z['fork'];arms=y['arms'].tolist();cols=[arms.index(k)for k in ('normal','slow','hold')]
        g=y['goals'][:,cols].astype(int)
        tuples={(scene,int(t))for scene,t in zip(groups,ticks)}
        patterns={}
        for i,name in enumerate(ids):
            fingerprint=hashlib.sha256()
            for k in ('sensor_q','sensor_prev','held','mixed','delta','axis'):fingerprint.update(np.ascontiguousarray(z[k][i]).tobytes())
            patterns.setdefault(fingerprint.hexdigest(),[]).append([name,g[i].tolist()])
    entries=json.loads((release/'cases.json').read_text());initial=set()
    for row in entries:
        with np.load(base/'branches'/(row['id']+'_normal.npz'))as trace:initial.add(str(trace['physics'][0]))
    return dict(registered_histories=len(entries),distinct_native_resets=len(initial),registered_scenes=len({x['scene']for x in entries}),
                strict=len(ids),strict_scenes=len(set(groups)),strict_scene_and_tick=len(tuples),unique_sensor_plan_geometry=len(patterns),
                duplicate_contexts={k:v for k,v in patterns.items()if len(v)>1},official_normal_goals=int(g[:,0].sum()),
                informative=int(np.ptp(g,axis=1).sum()),oracle_goals=int(g.max(1).sum()),oracle_improvement=int((g.max(1)-g[:,0]).sum()),
                records=sha(release/'verified.json')),initial


def run():
    a,train=counts('fit');b,val=counts('validation')
    blind=json.loads((ROOT/'blinded_reset_audit.json').read_text());test={r['initial']for r in blind['reset_rows']}
    seal(ROOT/'source_support.json',dict(fit=a,validation=b,live_target_native_resets=len(test),
        intersections=dict(fit_validation=len(train&val),fit_live_test=len(train&test),validation_live_test=len(val&test)),
        scope='Actual measured initial simulator fingerprints and reached prefix identities. Repeated design strata can select the same physical tick. The sampling and objective keep every registered exact stratum. Confidence intervals for final deployment resample whole instructions.'))

if __name__=='__main__':run()
