"""Load source controls independently of the retired 56-pixel memory cache; decode original RGB at 112."""
import json
import numpy as np
import pyarrow.parquet as pq
import torch
from bank import HISTORY,HORIZON,LENGTH,LANG
from pixels import DESIGN,location
from full_bank import FullBank


class BridgeBank(FullBank):
    def __init__(self):
        spec=json.loads(DESIGN.read_text())['splits'];self.rows=[];self.counts={};self.ok={};self.valid=[];qs=[];actions=[];lows=[];highs=[];tasks=[];offset=0
        for split in ('train','validation'):
            good=[];ids=[];total=0
            for r in spec[split]:
                tab=pq.read_table(location(r),columns=['state','actions','frame_index','task_index','episode_index'],use_threads=False).to_pydict();n=len(tab['state']);assert tab['frame_index']==list(range(n))and set(tab['task_index'])=={r['task']}and set(tab['episode_index'])=={r['id']}
                qs.append(np.array(tab['state'],'f'));actions.append(np.array(tab['actions'],'f'));lows.extend([offset]*n);highs.extend([offset+n-1]*n);tasks.extend([r['task']]*n)
                row=dict(**r,split=split,begin=offset,length=n);self.rows.append(row);good.extend(range(offset,offset+n-LENGTH+1));total+=n;offset+=n;ids.append(r['task'])
                if split=='validation':self.valid.append(row)
            self.ok[split]=torch.tensor(good,device='cuda');self.counts[split]=dict(episodes=len(ids),ticks=total,eligible40=len(good),tasks=sorted(set(ids)))
        assert self.counts['train']['ticks']==154558 and self.counts['validation']['ticks']==17438
        self.ends=np.asarray([r['begin']+r['length']for r in self.rows]);self.q=torch.from_numpy(np.concatenate(qs)).cuda();self.a=torch.from_numpy(np.concatenate(actions)).cuda();self.lo,self.hi,self.task=(torch.tensor(v,device='cuda')for v in(lows,highs,tasks))
        self.indices=torch.arange(1-HISTORY,LENGTH,device='cuda');self.horizon=torch.arange(HORIZON,device='cuda');end=self.counts['train']['ticks'];self.stats={k:(v[:end].mean(0),v[:end].std(0,unbiased=False).clamp_min(.001))for k,v in [('q',self.q),('a',self.a)]}
        with np.load(LANG)as f:self.text=torch.from_numpy(((f['tokens']*f['mask'][...,None]).sum(1)/f['mask'].sum(1)[:,None]).astype('f')).cuda()
