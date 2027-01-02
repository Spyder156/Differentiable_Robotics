"""Source-only episode windows, official tokenizer, and physical LIBERO action units."""
from functools import lru_cache
import hashlib
import io
import json
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image
from openpi_client.image_tools import resize_with_pad

ROOT=Path('/workspace/full_pi_pilot')
H=10


def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,data):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.part')
    tmp.write_text(json.dumps(data,sort_keys=True,indent=2,allow_nan=False)+'\n');tmp.replace(path)


class Transform:
    def __init__(self,root,norm):
        import sentencepiece
        from openpi.models.tokenizer import PaligemmaTokenizer
        self.norm=norm
        path=root/'assets/openpi-cache/big_vision/paligemma_tokenizer.model'
        self.words=PaligemmaTokenizer.__new__(PaligemmaTokenizer)
        self.words._max_len=200
        self.words._tokenizer=sentencepiece.SentencePieceProcessor(model_file=str(path))

    @lru_cache(maxsize=128)
    def prompt(self,instruction):
        ids,mask=self.words.tokenize(instruction,None)
        return ids.astype('int32'),mask

    def scale(self,x,key,inverse=False):
        lo,hi=np.array(self.norm[key],dtype=np.float32)
        if inverse:return (x+1)*.5*(hi-lo+1.e-6)+lo
        return (x-lo)/(hi-lo+1.e-6)*2.-1.

    def robot(self,q,prev):
        return np.concatenate([self.scale(q,'q'),self.scale(prev,'a')],-1).clip(-8,8).astype('f')


class Bank(Transform):
    def __init__(self,root=ROOT):
        self.root=root;self.source=root/'source'
        roster=json.loads((self.source/'episodes.json').read_text())
        self.by_id={int(r['id']):r for r in roster}
        assert len(self.by_id)==len(roster) and {r['split'] for r in roster}=={'train','validation'}
        self.names={r['task_index']:r['task'] for r in map(json.loads,(self.source/'meta/tasks.jsonl').read_text().splitlines())}
        self.states={};self.actions={};self.groups={'train':[],'validation':[]}
        for eid,row in self.by_id.items():
            t=pq.read_table(self.path(eid),columns=['state','actions','task_index','episode_index'])
            assert set(t['episode_index'].to_pylist())=={eid} and set(t['task_index'].to_pylist())=={row['task']},eid
            self.states[eid]=np.asarray(t['state'].to_pylist(),'f');self.actions[eid]=np.asarray(t['actions'].to_pylist(),'f')
            assert self.states[eid].shape==(len(t),8) and self.actions[eid].shape==(len(t),7)
            if len(t)>=H+8:self.groups[row['split']].append(eid)
        train=self.groups['train'];norm={}
        for k,col in [('q',self.states),('a',self.actions)]:
            norm[k]=np.quantile(np.concatenate([col[e] for e in train]),[.01,.99],axis=0).astype('f').tolist()
        norm.update(source_manifest=digest(self.source/'episodes.json'),train_episodes=len(train),
                    training_frames=sum(len(self.actions[e]) for e in train))
        output=root/'outputs/norm.json'
        if output.exists():assert json.loads(output.read_text())==norm
        else:write(output,norm)
        super().__init__(root,norm)

    def path(self,e):return self.source/'parquet'/f'{e:06d}.parquet'

    @lru_cache(maxsize=8)
    def images(self,e):return pq.read_table(self.path(e),columns=['image','wrist_image'])

    @lru_cache(maxsize=128)
    def pair(self,e,t):
        out=[]
        for col in ('image','wrist_image'):
            v=self.images(e)[col][t].as_py()
            with Image.open(io.BytesIO(v['bytes'])) as im:out.append(np.asarray(im.convert('RGB')))
        return np.stack(out)

    def window(self,e,t):
        iii=np.maximum(0,t+np.array([-4,-2,0]))
        q=self.states[e][iii];a=self.actions[e]
        prev=a[np.maximum(iii-1,0)].copy();prev[iii==0]=0
        tok,mask=self.prompt(self.names[self.by_id[e]['task']])
        target=np.zeros((H,32),'f');target[:,:7]=self.scale(a[t:t+H],'a')
        return dict(rgb=resize_with_pad(self.pair(e,t),224,224),
                    tiny=np.stack([resize_with_pad(self.pair(e,int(i)),56,56) for i in iii]),
                    robot=self.robot(q,prev),ids=tok,mask=mask,a=target)

    def batch(self,seed,step,n=1,split='train'):
        rng=np.random.default_rng(np.random.SeedSequence([int(seed),int(step),0 if split=='train' else 1]))
        origins=[];arrivals=[];roster=[];ages=[]
        for _ in range(n):
            e=int(rng.choice(self.groups[split]));age=int(rng.integers(2,9))
            t=int(rng.integers(0,len(self.states[e])-H-age+1))
            origins.append(self.window(e,t));arrivals.append(self.window(e,t+age));ages.append(age);roster.append([e,t,age])
        batch={k:np.stack([x[k] for x in origins+arrivals]) for k in origins[0]}
        batch['age']=np.array(ages,'int32')
        return batch,roster
