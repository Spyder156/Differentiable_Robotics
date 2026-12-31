"""Summarize instruction-paired source and held action errors from the sealed miniature fits."""
import argparse,json
from pathlib import Path
import numpy as np
modes=('continue','one','two')


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);root=p.parse_args().root;folder=root/'fits'
    output={}
    for column,label in [(0,'arm_mae'),(2,'gripper_sign_error')]:
        statistics={}
        for split in ('source','held'):
            table={}
            for mode in modes:
                values=[];base=[]
                for seed in (11,22,33):
                    obj=json.loads((folder/f'{mode}_{seed}.json').read_text())['source_validation']['2400'] if split=='source' else json.loads((folder/f'{mode}_{seed}_held.json').read_text())
                    ts=sorted(obj['by_task'],key=int);by=np.array([obj['by_task'][t] for t in ts])
                    values.append(by[:,column]);base.append(by[:,column+1])
                table[mode]=np.asarray(values);table['parent']=np.asarray(base)
            stat={};draw=np.random.default_rng(67502).integers(len(ts),size=(10000,len(ts)))
            for k,value in table.items():
                stat[k]=dict(mean=float(value.mean()),seeds=value.mean(1).tolist(),tasks={t:float(v) for t,v in zip(ts,value.mean(0))})
            for arm,ref in [('continue','parent'),('one','continue'),('two','continue'),('two','one')]:
                diff=(table[arm]-table[ref]).mean(0);ci=np.quantile(diff[draw].mean(1),[.025,.975])
                stat[f'{arm}_minus_{ref}']=dict(mean=float(diff.mean()),lower_better_tasks=int((diff<0).sum()),n_tasks=len(ts),interval=ci.tolist())
            statistics[split]=stat
        output[label]=statistics
    path=root/'offline_summary.json';path.write_text(json.dumps(output,indent=2)+'\n')
    print({mode:output['arm_mae']['held'][mode]['mean'] for mode in ('parent',)+modes})
if __name__=='__main__':main()
