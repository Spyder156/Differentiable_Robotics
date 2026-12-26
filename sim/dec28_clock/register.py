"""Seal source-only motion calibration and native evaluation rosters before outcome collection."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np

def register(data, root, authors):
    sys.path.insert(0,str(authors/'src'))
    from geoaac.motion import end_effector_delta_motion
    with np.load(data/'dec27_credit/contact.npz') as src:
        sel=(src['split']=='train') & src['reached']
        motion=[end_effector_delta_motion(x) for x in src['p'][sel]]
        chosen=src['key'][sel].tolist()
    spec={}
    for line in (data/'full_chunks_dec25/worker/final/foundation/expected_C/checkpoint.sha256').read_text().splitlines():
        digest,file=line.split();spec[file.removeprefix('./')]=digest
    released={f['path']:f['sha256'] for f in json.loads((root/'release_manifest.json').read_text())['files']}
    if released!=spec:raise ValueError('Published geometry policy differs from archived foundation release')
    def cases(tasks,inits):
        return [dict(suite=s,task=t,init=i) for i in inits for s,t in tasks]
    familiar=[(s,t)for s in ['object','spatial','goal','10'] for t in [1,6]]
    newer=[('90',i) for i in (0,16,23,42,48,54,67,62,75,79,89,84)]
    # Source calibration never uses a registered test initial state.
    calibration=cases([(s,t) for s in ['object','spatial','goal','10'] for t in [0,4]],[12])
    test=cases(familiar+newer,[17,37])
    stage2={}
    for part,layout,inits in [('train',[0,1,2,3],[3,10,20]),('val',[4,5],[6,14]),('test',[6,7,8,9],[9,19,35])]:
        stage2[part]=cases([(s,t) for s in ('object','spatial') for t in layout],inits)
    protocol=dict(authors='0a8401ad091f08466c191fc353dde90ae04f50d0',native_openpi='215abfb217dbac7d5f1273282331b9b1866c0479',
                  matched_checkpoint_files=len(spec),geometry_dims=list(range(6)),denoise=10,horizon=10,k_min=1,
                  scale_rule='median magnitude among reached training plans, published relative-pose motion function, command units',
                  alpha=float(np.median(motion)),motion_source=chosen,
                  calibration=calibration,natural=test,
                  modes=['geo','fixed8','cadence','draw','budget_geo'],
                  forks=stage2,shock_offsets_m=[0.,.065],fork_early=2,fork_late=10,common_refresh=12,
                  seed_control='identical seed from suite/task/init and motor-call ordinal; common random numbers in paired futures',
                  declared='Primary natural comparison: released GeoAAC at source-calibrated scale vs source-matched mean cadence. Fixed8 and quota-Geo have identical complete-block calls. Source-draw evaluates the marginal timing distribution. Primary event comparison: signed vs direct genuine native return on unseen task IDs. Both see same causal observations.')
    out=root/'protocol.json';payload=json.dumps(protocol,indent=2)
    if out.exists() and out.read_text()!=payload:raise ValueError('Registration has changed')
    out.write_text(payload);print('Motion scale',protocol['alpha'],len(chosen),'source plans;',len(test),'natural starts;',len(spec),'identical checkpoint files')
if __name__=='__main__':
    p=Path(sys.argv[1]);register(p,p/'dec28_clock',p/'dec28_clock/authors')
