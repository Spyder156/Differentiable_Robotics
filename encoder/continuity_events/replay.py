"""Re-run each frozen policy and save the exact online detections before probability quantization."""
import argparse,gzip,json,time
from pathlib import Path
import torch
from core import Dataset,Policy,sha,write
from fit import evaluate
from metrics import detect,records
from test import invert

@torch.inference_mode()
def run(root):
    while not (root/'main_lock.json').is_file():time.sleep(3)
    ds=Dataset(root);torch.set_num_threads(1);lock=json.loads((root/'fit_lock.json').read_text());count=0;maxerr=0
    for n,h in lock['checkpoints'].items():
        p=root/'models'/(n+'.pt');assert sha(p)==h
        mo,mode,seed=n.split('_');net=Policy(mo=='proprio').cuda().eval();net.load_state_dict(torch.load(p,weights_only=True,map_location='cuda'))
        gold=json.loads((root/'test_main'/(n+'.json')).read_text());th=lock['configuration'][n]['threshold']
        dest=root/'decisions';dest.mkdir(exist_ok=True)
        with gzip.open(dest/(n+'.jsonl.gz'),'wt',encoding='utf8') as stream:
            for co,vals in gold.items():
                pred=invert(ds,net) if co=='invert' else evaluate(net,ds,mode,'unseen',co)
                actual=records(pred,th)
                for row,target,features in zip(actual,vals['by_episode'],pred):
                    for k in ('id','n','tp','pred','events','match_abs_error','match_signed_error'):assert row[k]==target[k],(n,co,k)
                    maxerr=max(maxerr,abs(row['scaled_arm_error']-target['scaled_arm_error']))
                    ev=features['event'];truth=[[int(i),int(ev[i])] for i in ev.nonzero()[0]]
                    stream.write(json.dumps(dict(condition=co,id=row['id'],task=row['task'],length=row['n'],declared=detect(features['switch'],th),observed=truth),separators=(',',':'))+'\n');count+=1
    assert maxerr<1e-5
    write(root/'replay_receipt.json',dict(episode_decisions=count,max_normalized_arm_replay_difference=maxerr,locked_fit=sha(root/'fit_lock.json'),ledgers={p.name:sha(p) for p in sorted((root/'decisions').glob('*.gz'))}))
if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)
