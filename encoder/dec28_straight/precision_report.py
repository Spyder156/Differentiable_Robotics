"""Report paired physical consequences and coordinate fidelity on fresh robot actions."""
import argparse
import json
from pathlib import Path
import numpy as np


def read(path):return json.loads(path.read_text())


def estimate(x):
    x=np.asarray(x);ix=np.random.default_rng(714027).integers(len(x),size=(10000,len(x)))
    return dict(mean=x.mean(0).tolist(),paired_task_interval=np.percentile(x[ix].mean(1),[2.5,97.5],axis=0).tolist(),tasks=len(x))


def pool(rows,subset):
    kept=[r for r in rows if subset=='all' or (r['suite']=='10')==(subset=='excluded')]
    keys=sorted({(r['suite'],r['task']) for r in kept})
    return np.stack([np.mean([r['results'] for r in kept if (r['suite'],r['task'])==key],0) for key in keys])


def native_geometry(d):
    meta=read(d/'protocol.json')['rows'];out={}
    modes=['native32','nativebf','headbf','backbonebf','storagebf','storage16','white32','whitebf','dino32','dinobf']
    if (d/'fp16/native_results.json').exists():modes.append('native16')
    sample=[]
    for row in meta:
        with np.load(d/'features'/(row['key']+'.npz')) as file:
            for mode in modes:
                if mode=='native16':
                    with np.load(d/'fp16/features'/(row['key']+'.npz')) as extra:x=np.asarray(extra[mode],dtype='float64')
                else:x=np.asarray(file[mode],dtype='float64')
                native=x[4:].reshape(7,8,-1)
                seq=np.concatenate([np.tile(x[3:4],(7,1,1)),native],1)
                reference='white32' if mode.startswith('white') else ('dino32' if mode.startswith('dino') else 'native32')
                base=np.asarray(file[reference],dtype='float64')
                vref=(base[4:].reshape(7,8,-1)[:,-1]-base[3])
                ends=seq[:,-1]-seq[:,0]
                by_kind=[]
                for inds in ([0],[1],list(range(2,7))):
                    accumulated=[]
                    for i in inds:
                        path=seq[i];steps=np.diff(path,axis=0);a,b=steps[:-1],steps[1:]
                        den=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1);valid=den>1e-12
                        deg=np.degrees(np.arccos(np.clip((a[valid]*b[valid]).sum(1)/den[valid],-1,1)))
                        g=path-path.mean(0);ev=np.linalg.eigvalsh(g@g.T).clip(0)
                        rank=ev.sum()**2/max(np.square(ev).sum(),1e-20)
                        er=ends[i];ref=vref[i]
                        cos=er@ref/max(np.linalg.norm(er)*np.linalg.norm(ref),1e-20)
                        accumulated.append([np.median(deg) if len(deg) else 0.,rank,
                                    np.linalg.norm(er-ref)/max(np.linalg.norm(ref),1e-12),cos,
                                    np.linalg.norm(steps,axis=1).mean(),(len(den)-valid.sum())/len(den)])
                    by_kind.append(np.mean(accumulated,0))
                sample.append(dict(mode=mode,suite=row['suite'],task=row['task'],results=np.stack(by_kind)))
    for mode in modes:
        rs=[r for r in sample if r['mode']==mode]
        out[mode]=estimate(pool(rs,'all'))
    pairs={}
    for a,b in [('native32','nativebf'),('native32','native16'),('native32','storagebf'),('native32','storage16'),('native32','backbonebf'),('native32','headbf'),('white32','whitebf'),('dino32','dinobf')]:
        if b not in modes:continue
        pairs[a+' minus '+b]=estimate(pool([r for r in sample if r['mode']==a],'all')-pool([r for r in sample if r['mode']==b],'all'))
    return dict(metric=['median eight-step turn degrees','effective within-branch rank','relative error vs FP32 endpoint displacement','cosine to FP32 endpoint displacement','mean step norm','degenerate turn fraction'],branches=['hold','close','translate'],by_precision=out,contrasts=pairs)


def summary(root):
    d=root/'precision_physical';data=read(d/'native_results.json');r=data['paired'];schemes={};contrasts={}
    for pair,methods in r.items():
        schemes[pair]={m:{part:estimate(pool(rows,part)) for part in ('all','familiar','excluded')} for m,rows in methods.items()}
    for a,b in [('native32__native32','nativebf__nativebf'),('nativebf__native32','nativebf__nativebf'),('native32__nativebf','native32__native32'),
                ('native32__native32','backbonebf__backbonebf'),('native32__native32','headbf__headbf'),('native32__native32','storagebf__storagebf'),
                ('native32__native32','storage16__storage16'),('white32__white32','whitebf__whitebf'),('dino32__dino32','dinobf__dinobf')]:
        contrasts[a+' minus '+b]={m:{part:estimate(pool(r[a][m],part)-pool(r[b][m],part)) for part in ('all','familiar','excluded')} for m in ('forward','inverse')}
    ext=d/'fp16/native_results.json'
    if ext.exists():
        secondary=read(ext)['paired']
        for pair,methods in secondary.items():
            schemes[pair]={m:{part:estimate(pool(rows,part)) for part in ('all','familiar','excluded')} for m,rows in methods.items()}
        for pair in ('native32__native32','nativebf__nativebf'):
            contrasts['native16__native16 minus '+pair]={m:{part:estimate(pool(secondary['native16__native16'][m],part)-pool(r[pair][m],part)) for part in ('all','familiar','excluded')} for m in ('forward','inverse')}
    out=dict(schemes=schemes,contrasts=contrasts,metrics=data['metrics'],ticks=data['physical_times'],
        geometry=native_geometry(d),lineage=read(d/'lineage.json'),latency=read(d/'latency.json') if (d/'latency.json').is_file() else None)
    if (d/'native_latency.json').exists():out['runtime']=read(d/'native_latency.json')
    (d/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();summary(a.root)

