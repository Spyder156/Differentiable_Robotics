from pathlib import Path
from hashlib import sha256
import sys,json
import numpy as np
def verify(root):
    dest=root/'destination';states=np.load(dest/'states/base_states.npy')
    assert len(states)==9 and len({sha256(v.tobytes()).hexdigest()for v in states})==9
    with np.load(dest/'reference_v2.npz')as f:qs=[sha256(f[k].tobytes()).hexdigest()for k in ['alpha','beta']]
    pairs={};steps=0;abstentions=0
    for p in sorted((dest/'test').glob('*.json')):
        r=json.loads(p.read_text());key=(r['group'],r['rep'])
        if key in pairs:assert pairs[key]==r['digest']
        pairs[key]=r['digest']
        assert set(a['destination']for a in r['destinations'])=={0,1}
        for a in r['destinations']:
            j=a['destination'];assert qs[j]==a['goal_image_sha']
            with np.load(p.with_name(p.stem+f'_d{j}.npz'))as f:
                abstain=a.get('decision_status')=='abstained';abstentions+=int(abstain)
                assert f['rgb'].shape==((1 if abstain else 16),128,128,3) and f['action'].shape==((0 if abstain else 230),7);assert np.isfinite(f['plate_predictions']).all() and np.isfinite(f['action']).all()
                steps+=len(f['action'])
    assert len(pairs)==16 and steps==(64-abstentions)*230
    r=json.loads((root/'quota400.json').read_text())
    assert r['n']==400 and all(v['calls']==200 for v in r['readers'].values())
    paths=[p for p in dest.rglob('*')if p.is_file()]
    paths.extend(root/n for n in ['quota400.json','FOLLOWUP.md','code/quota400.py','code/dest_run.sh','code/destination.py','code/destination_observed.py','code/destination_report.py','code/followup_report.py','code/followup_check.py','code/followup_mirror.sh'])
    output=dict(native_requests=64,executed_native_episodes=64-abstentions,preaction_abstentions=abstentions,native_controls=steps,distinct_held_layouts=8,matched_physical_prefixes=len(pairs),reference_crop_sha256=qs,source_state=8,held_states=list(range(8)))
    (root/'followup_audit.json').write_text(json.dumps(output,indent=2));paths.append(root/'followup_audit.json')
    manifest={str(p.relative_to(root)):sha256(p.read_bytes()).hexdigest()for p in sorted(paths)}
    (root/'followup_checksums.json').write_text(json.dumps(manifest,indent=2))
    print(len(manifest),'follow-up scientific files verified')
if __name__=='__main__':verify(Path(sys.argv[1]))
