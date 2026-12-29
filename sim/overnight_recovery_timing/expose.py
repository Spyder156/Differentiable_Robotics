"""Publish only the eight causal fields and validate time and command matching across perturbations."""
import hashlib,json,os,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from register import sha,put

def expose(root):
    cases=[json.loads(x) for x in (root/'cases.jsonl').read_text().splitlines()]
    allow={'rgb','wrist','q','prev','ticks','instruction','id','decision'}
    for split in ('cal','test'):
        base=root/split;needed=[r for r in cases if r['split']==split];good={};groups=defaultdict(set)
        for r in needed:
            k=r['id'];p=base/'prefix'/(k+'.npz');rec=base/'receipts'/(k+'_prefix.json')
            if not(p.is_file() and rec.is_file()):continue
            receipt=json.loads(rec.read_text());d=sha(p);assert d==receipt['sensor_sha']
            with np.load(p) as f:
                t=int(f['decision']);assert set(f.files)==allow and t==r['late_decision'] and str(f['id'])==k
                assert f['rgb'].shape==f['wrist'].shape==(20,128,128,3) and f['prev'].shape==(20,7) and f['q'].shape==(20,8)
                effective=receipt['last_observed'];assert np.array_equal(f['ticks'],np.arange(effective-19,effective+1))
                groups[r['group']].add((receipt['source_action_hash'],hashlib.sha256(f['prev'].tobytes()).hexdigest(),t))
            dest=root/'exposed'/p.name
            if not dest.exists():os.link(p,dest)
            assert sha(dest)==d;good[k]=d
        assert all(len(vals)==1 for vals in groups.values())
        if len(good)==len(needed) and not(base/'prefix_verified.json').exists():
            put(base/'prefix_verified.json',dict(cases=len(good),groups=len(groups),same_commands_and_phase_per_group=True,all_reached_late_decision=all(json.loads((base/'receipts'/(k+'_prefix.json')).read_text())['eligible'] for k in good),matched_raw_sensor_sha256=good,protocol=sha(root/'protocol.json')))
    if all((root/s/'prefix_verified.json').exists() for s in ('cal','test')) and not(root/'prefix_verified.json').exists():
        put(root/'prefix_verified.json',dict(cases=90,cal=36,test=54,calibration=sha(root/'cal/prefix_verified.json'),test_sha=sha(root/'test/prefix_verified.json'),allowed_fields=sorted(allow)))
if __name__=='__main__':expose(Path(sys.argv[1]))
