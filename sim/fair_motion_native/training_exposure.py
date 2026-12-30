"""Compare source-training durations on exactly the same physical starts and seed."""
import argparse
import json
from pathlib import Path

from audit import digest,write
from statistics import compare


MODES=('conventional','fixed','direct','turn')
STEPS=(600,2400,9600)


def score(root):
    folders={step:root/'final'/str(step) for step in STEPS}
    destination=root/'training_exposure.json'
    if destination.exists():
        return
    rows=[]
    policy={}
    sources={}
    for step,folder in folders.items():
        scores=folder/'scores.json'
        if not scores.exists():
            return
        result=json.loads(scores.read_text())
        for mode in MODES:
            tag=mode+'_11_live'
            if result['tags'].get(tag,{}).get('all',{}).get('n')!=80:
                return
            policy.setdefault(mode,{})[str(step)]=result['tags'][tag]
            sources[f'{step}/{tag}']=digest(folder/'locks'/(tag+'.json'))
            for file in sorted((folder/'audits'/tag).glob('*.json')):
                record=json.loads(file.read_text())
                record['path']=str((folder/record['path']).absolute())
                record['tag']=f'updates{step}_'+record['tag']
                rows.append(record)
    assert len(rows)==len(STEPS)*len(MODES)*80
    contrasts={}
    for mode in MODES:
        for early,late in [(600,2400),(2400,9600),(600,9600)]:
            name=f'{mode}.{late}_vs_{early}'
            comparison=compare(root,rows,(f'updates{late}_{mode}','live'),(f'updates{early}_{mode}','live'),lambda r:True,False)
            assert comparison['n']==80
            contrasts[name]=comparison
    write(destination,dict(seed=11,batch=16,updates=list(STEPS),sampled_windows=[16*s for s in STEPS],
          description='Success compares nested training checkpoints on the same enrolled 40 task identities and two layouts. Each learned policy can change both its command predictor and its source-calibrated timing between checkpoints. Every reported model has 80 real native rollouts.',
          checkpoint_receipt_hash=sources,policies=policy,matched_later_vs_earlier=contrasts))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('root',type=Path)
    score(p.parse_args().root)
