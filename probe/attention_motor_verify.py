"""Verify causal cached deployment, crossed-depth sampling and paired held-instruction estimates."""
import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from attention_motor import Refiner


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def bootstrap(values):
    values=np.asarray(values)
    draws=np.random.default_rng(71502).choice(values,(10000,len(values)),replace=True).mean(1)
    return dict(mean=float(values.mean()),low=float(np.quantile(draws,.025)),high=float(np.quantile(draws,.975)),
                favorable=int((values<0).sum()),n=len(values))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('folder',type=Path)
    parser.add_argument('data',type=Path)
    parser.add_argument('--device',default='cpu')
    args=parser.parse_args();folder=args.folder
    torch.set_num_threads(1)
    lock=json.loads((folder/'weights_lock.json').read_text())
    assert all(digest(folder/(name+'.pt'))==sha for name,sha in lock['weights'].items())
    assert all(digest(folder/(name+'.json'))==sha for name,sha in lock['receipts'].items())
    source=json.loads((folder/'source.json').read_text())
    assert not set(source['train_files']).intersection(source['validation_files'])
    pair={}
    for seed in (11,22,33):
        info=[json.loads((folder/f'{arm}_{seed}.json').read_text()) for arm in ('one','two','shared')]
        assert len(set(x['draw_sha'] for x in info))==len(set(x['initial'] for x in info))==1
        pair[seed]={k:{i['name']:i[k] for i in info} for k in ('seconds','initial','draw_sha')}
    m=Refiner.load(folder/'two_11.pt',args.device)
    path=args.data/sorted(source['validation_files'])[0];task=int(path.stem.split('_')[1])
    if m.goal_conditioned:m.set_goal_text(m.sentences[task])
    with np.load(path) as z:x,q,a=[z[k][0] for k in ('rgb','robot','plan')]
    first,cache=m.begin(x,q,a);second=m.finish(cache)
    errors={'one_max':float(np.abs(first-m.refine(x,q,a,passes=1)).max()),
            'two_max':float(np.abs(second-m.refine(x,q,a,passes=2)).max()),
            'one_stock_zero':float(np.abs(a-m.refine(x,q,a,alpha=0,passes=1)).max())}
    assert max(errors.values())<2e-6,errors
    def synchronize():
        if args.device=='cuda':torch.cuda.synchronize()
    latency={'begin':[],'finish_increment':[]}
    for _ in range(60):
        synchronize();t=time.perf_counter();_,cache=m.begin(x,q,a);synchronize();u=time.perf_counter()
        m.finish(cache);synchronize();v=time.perf_counter()
        latency['begin'].append(1000*(u-t));latency['finish_increment'].append(1000*(v-u))
    seen=json.loads((folder/'held.json').read_text())
    stock=seen['by_task_stock'];tables={}
    for label in ('source_alpha','common025','raw'):
        arms={'stock':np.array([v['arm'] for v in stock.values()])}
        for name,n in [('one',1),('two',1),('two',2),('shared',1),('shared',2)]:
            by_seed=[]
            for seed in (11,22,33):
                rows=seen['metrics'][f'{name}_{seed}/{n}/{label}']['by_task']
                by_seed.append([rows[t]['arm'] for t in stock])
            arms[f'{name}_pass{n}']=np.array(by_seed).mean(0)
        tables[label]={k:dict(mean_mae=float(val.mean()),delta_stock=bootstrap(val-arms['stock'])) for k,val in arms.items()}
        for name in ('two','shared'):
            tables[label][f'{name}_second_minus_first']=bootstrap(arms[f'{name}_pass2']-arms[f'{name}_pass1'])
    result=dict(weight_lock=digest(folder/'weights_lock.json'),held_sha=digest(folder/'held.json'),paired_seeds=pair,
                source={k:source[k] for k in ('train','validation','train_episodes','validation_episodes')},
                held={k:seen[k] for k in ('episodes','windows','tasks')},runtime=dict(device=args.device,
                hardware=torch.cuda.get_device_name() if args.device=='cuda' else 'CPU one thread',
                warmup=10,samples=50,ms={k:float(np.median(v[10:])) for k,v in latency.items()},
                parity=errors),held_instruction_balanced=tables)
    out=folder/f'verified_{args.device}.json';out.write_text(json.dumps(result,indent=2)+'\n')
    print(out, result['source'],result['held'],result['runtime'])


if __name__=='__main__':main()
