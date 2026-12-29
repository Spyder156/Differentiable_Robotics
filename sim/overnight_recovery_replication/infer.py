"""Apply the already fitted calibration gates to blind, complete, consecutive native observations."""
import hashlib,json,sys
from pathlib import Path
from multiprocessing.connection import Listener
import numpy as np
import torch
from torch import nn
from native import Camera,read_actor
from fit import readout

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(p,v):
    tmp=p.with_suffix('.part');tmp.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n');tmp.replace(p)
def arrays(root):
    grouped={k:[] for k in ('rgb','q','prev','ticks','instruction')};rows=[]
    for row in [json.loads(v) for v in (root/'cases.jsonl').read_text().splitlines()]:
        with np.load(root/'prefix'/(row['id']+'.npz')) as f:
            end=int(f['decision']);ticks=f['ticks'];mask=(ticks<=end)&(ticks>end-20)
            assert np.array_equal(ticks[mask],np.arange(end-19,end+1)),row['id']
            for k in grouped:grouped[k].append(str(f[k]) if k=='instruction' else f[k][mask])
            rows.append(dict(id=row['id'],instruction=str(f['instruction']),decision=end,prefix=json.loads(str(f['prefix_hash']))[str(end)]))
    values={k:np.stack(v) for k,v in grouped.items()}
    p=root/'sensor_only.npz';tmp=p.with_suffix('.part')
    with tmp.open('wb') as f:np.savez_compressed(f,**values)
    tmp.replace(p);dump(root/'sensor_rows.json',rows);(root/'sensors.complete').write_text(sha(p)+'\n')
    return values,rows

class Gates:
    def __init__(self,root):
        self.root=root;self.original=root.parent/'recovery_credit';self.actor_base=root.parent/'token_recall'
        torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');torch.cuda.set_per_process_memory_fraction(.22)
        self.cam=Camera(self.actor_base/'inputs',self.actor_base/'original_camera.pt')
        self.models={};self.cutoffs={};self.canonical={}
        ck=read(root/'model_hashes.json');assert sha(self.original/'code/fit.py')==ck['fit_code']
        for typ in ('turn','direct'):
            for mode in ('frozen','adapted'):
                arm=f'{typ}/{mode}';self.models[arm]=[];self.canonical[arm]=[]
                for seed in (11,22,33):
                    name=f'{typ}_{mode}_{seed}';p=self.original/'fits'/(name+'.pt');q=p.with_suffix('.json')
                    assert sha(p)==ck['weights'][name] and sha(q)==ck['source_scores'][name]
                    full=self.actor_base/'models'/f'bidi_{seed}.pt';meta=read(q);assert sha(full)==meta['parent'] and sha(p)==meta['checkpoint']
                    self.canonical[arm].append(np.asarray(meta['prediction'],float))
                    actor=read_actor(full)
                    trained=torch.load(p,map_location='cpu',weights_only=True)
                    missing,unexpected=actor.load_state_dict(trained['mixer'],strict=False)
                    assert not unexpected and (bool(trained['mixer'])==(mode=='adapted'))
                    head=nn.Linear(192,1).cuda().eval();head.load_state_dict(trained['head']);self.models[arm].append((actor,head))
                self.cutoffs[arm]=float(np.median(np.mean(self.canonical[arm],axis=0)[:60]))
    def embed(self,x):
        images=[];lookup={};order=[]
        for clip in x['rgb']:
            ix=[]
            for im in clip:
                k=hashlib.sha256(im.tobytes()).digest()
                if k not in lookup:lookup[k]=len(images);images.append(im)
                ix.append(lookup[k])
            order.append(ix)
        z=np.concatenate([self.cam.encode(images[i:i+8]) for i in range(0,len(images),8)])[np.asarray(order)]
        langs=self.cam.language[[self.cam.ids[self.cam.clean(str(s))] for s in x['instruction']]]
        return [torch.as_tensor(z,device='cuda').float(),torch.as_tensor(x['q'],device='cuda').float(),torch.as_tensor(x['prev'],device='cuda').float(),torch.as_tensor(x['ticks'],device='cuda').long(),langs],z,langs
    @torch.inference_mode()
    def score(self,x,export=False):
        data,z,language=self.embed(x);n=len(z)
        if export:
            p=self.root/'embedding.npz';tmp=p.with_suffix('.part')
            with tmp.open('wb') as f:np.savez_compressed(f,z=z,language=language.cpu().numpy(),q=x['q'],prev=x['prev'],ticks=x['ticks'])
            tmp.replace(p);dump(self.root/'embedding_complete.json',dict(sha256=sha(p),rows=sha(self.root/'sensor_rows.json'),shapes=[list(v.shape) for v in data],z_dtype=str(z.dtype)))
        scores={}
        for name,models in self.models.items():
            scores[name]=[]
            for actor,head in models:
                preds=[]
                for i in range(0,n,24):
                    ids=torch.arange(i,min(i+24,n),device='cuda')
                    preds.extend(head(readout(actor,data,ids,name.split('/')[0])).squeeze(-1).cpu().tolist())
                scores[name].append(preds)
        return scores
    def predict(self,root):
        with np.load(self.original/'sensors.npz') as f:
            ix=[0,12,26,47,60,79,101,155,202,239]
            x={k:f[k][ix] for k in ('rgb','q','prev','ticks','instruction')}
        parity=self.score(x);worst=0.;flags=0
        for k,v in parity.items():
            a=np.asarray(v);b=np.asarray(self.canonical[k])[:,ix];worst=max(worst,float(np.abs(a-b).max()))
            for cut in (0.,self.cutoffs[k]):flags+=int(np.sum((a.mean(0)>cut)!=(b.mean(0)>cut)))
        dump(root/'source_parity.json',dict(rows=ix,comparisons=120,max_abs_prediction_difference=worst,ensemble_decision_disagreements=flags,calibration_medians=self.cutoffs))
        assert worst<.0001 and flags==0,(worst,flags)
        x,rows=arrays(root);scores=self.score(x,True);decisions={}
        for i,r in enumerate(rows):
            decisions[r['id']]={}
            for k,v in scores.items():
                s=np.array(v)[:,i];mean=float(s.mean())
                for name,cut in [('positive',0.),('median',self.cutoffs[k])]:
                    decisions[r['id']][k+'/'+name]=dict(score=mean,cutoff=cut,retry=bool(mean>cut),per_seed=s.tolist())
        dump(root/'choices.json',decisions);dump(root/'choice_lock.json',dict(utc=__import__('time').strftime('%Y-%m-%dT%H:%M:%SZ',__import__('time').gmtime()),choices=sha(root/'choices.json'),prefixes=sha(root/'sensor_rows.json'),sensor_sha=sha(root/'sensor_only.npz'),source_models=sha(root/'model_hashes.json'),physical_future_rows_at_lock=len(list((root/'branches').glob('*.npz')))))
        assert not list((root/'branches').glob('*.npz'))
    def serve(self):
        listener=Listener(('127.0.0.1',23056),authkey=b'physical-recovery-replication')
        (self.root/'service.ready').write_text('Live camera gate ready\n')
        try:
            while True:
                with listener.accept() as c:
                    msg=c.recv()
                    if msg=='stop':c.send('stopped');return
                    label,x=msg;typ,mode,threshold=label.split('/');arm=typ+'/'+mode
                    assert set(x)=={'rgb','q','prev','ticks','instruction'}
                    x={k:np.asarray([v]) if k=='instruction' else np.asarray(v)[None,-20:] for k,v in x.items()}
                    scores=self.score(x);val=float(np.mean(scores[arm]));cut=0. if threshold=='positive' else self.cutoffs[arm]
                    c.send(dict(score=val,cutoff=cut,retry=bool(val>cut),per_seed=np.asarray(scores[arm])[:,0].tolist()))
        finally:listener.close()

def read(p):return json.loads(p.read_text())
if __name__=='__main__':
    root=Path(sys.argv[1]);g=Gates(root)
    if sys.argv[2]=='lock':g.predict(root)
    else:g.serve()
