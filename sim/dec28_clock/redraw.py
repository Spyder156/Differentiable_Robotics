"""Measure single-pass denoising geometry against 31 independent action proposals."""
import argparse
from hashlib import sha256
import json
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
from natural import case_name,seed_at


def archive(root,socket):
    folder=root/'draws';folder.mkdir(exist_ok=True)
    cases=json.loads((root/'protocol.json').read_text())['forks']['test']
    with Client(socket,family='AF_UNIX') as conn:
        for case in cases:
            key=case_name(case)
            with np.load(root/'prefixes'/(key+'.npz')) as p:
                instruction=str(p['name'])
                base={k:p['issue_'+src] for k,src in [('img','rgb'),('wrist','wrist'),('state','state')]}
                issued=p['plan'][-1]
                expected_seed=seed_at(case,len(p['query'])-1,'fork')
            for scene in ('issued','natural','moved'):
                path=folder/(key+'_'+scene+'.npz')
                if path.exists():continue
                obs=base
                if scene!='issued':
                    shift=int(scene=='moved')
                    with np.load(root/'branches_test'/(key+f'_s{shift}_late.npz')) as f:
                        obs={k:f['decision_'+src] for k,src in [('img','rgb'),('wrist','wrist'),('state','q')]}
                cmd=[];uncorrected=[];corrected=[]
                for i in range(32):
                    seed=expected_seed if i==0 else seed_at(case,i,'independent-draws')
                    conn.send(dict(**obs,task=instruction,seed=seed,uncorrected=True))
                    res=conn.recv()
                    if scene=='issued' and i==0:
                        np.testing.assert_allclose(issued,res['plan'],atol=.0002,rtol=0)
                    cmd.append(res['plan']);corrected.append(res['profile']);uncorrected.append(res['raw_profile'])
                tmp=path.with_suffix('.part')
                with tmp.open('wb') as f:np.savez_compressed(f,cmd=cmd,uncorrected=uncorrected,corrected=corrected,**case,scene=scene)
                tmp.replace(path)
        conn.send(None)


def report(folder):
    out={}
    for scene in ('issued','natural','moved'):
        labels=[];series={k:[] for k in ('corrected','uncorrected')};names=[]
        for p in sorted(folder.glob('*_'+scene+'.npz')):
            with np.load(p) as f:
                # Geometry of draw zero; its own commands are excluded from the independent estimate.
                variance=f['cmd'][1:,:,:6].var(0,ddof=1).mean(1)
                labels.append(variance.cumsum()/np.arange(1,11))
                for k in series:series[k].append(f[k][0])
                names.append(p.stem)
        if not names:continue
        label=np.array(labels)
        out[scene]=dict(n=len(names),cases=names,reference='unbiased repeated-sample variance of native continuous commands, averaged over prefix; withheld probe draw')
        for name,value in series.items():
            v=np.asarray(value)
            out[scene][name]=[float(spearmanr(v[:,j],label[:,j]).statistic) for j in range(10)]
    (folder.parent/'uncertainty.json').write_text(json.dumps(out,indent=2,allow_nan=False))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('root',type=Path);ap.add_argument('socket')
    args=ap.parse_args();archive(args.root,args.socket);report(args.root/'draws')
