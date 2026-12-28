"""Freeze the ordinary-opportunity test before generating any new source/target episodes."""
import json
from pathlib import Path
from hashlib import sha256

def register(folder):
    root=folder/'ordinary';root.mkdir(exist_ok=True)
    parent=json.loads((folder/'protocol.json').read_text())
    source=[dict(suite=s,task=i,init=39,split='train') for s in ['object','spatial'] for i in range(4)]
    source+= [dict(suite=s,task=i,init=43,split='val') for s in ['object','spatial'] for i in [0,2]]
    evaluation=[dict(suite='10',task=i,init=36) for i in range(10)]
    evaluation.extend(dict(suite='90',task=x['task'],init=36) for x in parent['instructions'])
    spec=dict(source=source,evaluation=evaluation,modes=['fixed6','blind_clock','adaptive_geometry','source_calibrated','ordinary_geometry','ordinary_direct'],
        motivation='The separate 30 clean and eight shifted cohort revealed that the baseline adaptive geometric model made zero early decisions. This is a new follow-up, separate from all primary cohorts. All twenty new endpoints were unobserved at registration.',
        collection='Run original fixed6 on eight familiar source tasks and a four-case separate validation cohort. Capture every phase-two input. Fork the four registered fractions (.15,.38,.62,.85) of eligible ordinary opportunities. Replay exact physics and original held plan. Execute both native futures to task completion, using equal planning policies after the target opportunity.',
        training='Old 80 source native pairs plus two copies of each of 32 newly measured ordinary train pairs; utility success minus .25 terminal step fraction and ordered action loss. Validation only on 16 independent ordinary deployment pairs. Fixed three seeds and optimizer; 25-update minimum. Source median thresholds from all eligible ordinary training clock queries, with no target statistics. Original weights with just source-calibrated cutoff isolate operating point from representation learning.',
        controls='Each held-out intervention gets two stock policy calls per complete 12 controls. Fixed6, episode-keyed fair coin, locked historical geometric policy, same weights with the recalibrated threshold, ordinary-fork-trained geometry, and matched ordinary-fork-trained direct head. No object poses used online. Same initial state and first plan; independently salted branch-selection noise never used to score.',
        primary='Whole native task completion on each complete panel of ten task identities (one fresh state per identity), all clock choice frequencies, signed comparison vs fixed/direct/random/threshold-only. Report historical post hoc trigger. This small diagnostic cannot support a general benchmark lead.',
        historical_fit=sha256((folder.parent/'continuity_foundation/fit_lock.json').read_bytes()).hexdigest())
    p=root/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==spec
    else:p.write_text(json.dumps(spec,indent=2))


if __name__=='__main__':
    import sys
    register(Path(sys.argv[1]))
