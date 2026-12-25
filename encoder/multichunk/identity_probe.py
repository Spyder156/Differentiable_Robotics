"""Retrospective color-identity readout on previously released matched-contact forks."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation


def records(root,split):
    rows=[json.loads(s) for s in (root/f'{split}.jsonl').read_text().splitlines()];by=defaultdict(list)
    for row in rows:by[row['path']].append(row)
    items=[];ambiguous=0
    for path,group in sorted(by.items()):
        row=group[0]
        if split=='test':
            outcome=json.loads((root/'native'/(Path(path).stem+'.json')).read_text())['success'][0]
        else:
            outcome=[next(r['continue_success'] for r in group if color in r['instruction']) for color in ('white','red')]
        if sum(outcome)!=1:ambiguous+=1;continue
        with np.load(root/path) as f:q=f['proprio'].astype(float);act=f['prev_action'].astype(float)
        rot=Rotation.from_rotvec(q[:,3:6]).as_matrix().reshape(len(q),9)
        robot=np.concatenate((q[:,:3],rot,q[:,6:],act),axis=1)
        def vector(x):return np.r_[x[-4:].mean(0),x[-4:].mean(0)-x[:4].mean(0)]
        channels={'measured_robot':vector(robot)}
        d=np.diff(q[:,:3],axis=0);d/=np.maximum(np.linalg.norm(d,axis=1,keepdims=True),1e-5)
        channels['motion_direction']=d[::2].flatten()
        with np.load(root/'features'/Path(path).name) as f:
            for src in ['raw','inertia']:channels[src]=vector(f[src].astype('float32'))
        items.append(dict(uid=Path(path).stem,group=int(row['group']),rep=int(row['seed']),white=int(outcome[0]),ee=q[:,:3],aperture=q[:,6]-q[:,7],channels=channels))
    return items,ambiguous


def fit_transform(train,mode):
    # Three global PCs in the measured input do not imply three PCs in each separate episode.
    mu=train.mean(0);ref=train-mu;gram=ref@ref.T
    eig,U=np.linalg.eigh(gram);keep=np.argsort(eig)[::-1][:3];axes=ref.T@U[:,keep]/np.sqrt(np.maximum(1e-12,eig[keep]))
    def apply(x):
        x=x-mu
        if mode=='leading_three':return x@axes
        if mode=='complement':return x-(x@axes)@axes.T
        return x
    return apply


def accurately(y,scores):
    pred=scores>=0;return float(((pred[y==1]==1).mean()+(pred[y==0]==0).mean())/2)


def pairs(rows,y,score):
    group=defaultdict(list)
    for i,r in enumerate(rows):group[(r['group'],r['rep']//2)].append(i)
    scores=[];dual=[];motion=[];aperture=[]
    for idx in group.values():
        if len(idx)!=2 or y[idx[0]]==y[idx[1]]:continue
        i,j=idx;white=i if y[i] else j;red=j if y[i] else i
        scores.append(float(score[white]>score[red])+.5*float(score[white]==score[red]));dual.append(bool((score[white]>=0) and score[red]<0))
        motion.append(float(1000*np.sqrt(np.mean(np.sum((rows[i]['ee']-rows[j]['ee'])**2,axis=1)))));aperture.append(float(1000*np.sqrt(np.mean((rows[i]['aperture']-rows[j]['aperture'])**2))))
    return dict(pairs=len(scores),pair_order_accuracy=float(np.mean(scores)),pairs_both_classified=sum(dual),median_paired_ee_rms_mm=float(np.median(motion)),max_paired_ee_rms_mm=max(motion),median_paired_aperture_rms_mm=float(np.median(aperture)))


def main(root,out):
    datasets={};excluded={}
    for split in ('train','validation','test'):datasets[split],excluded[split]=records(root,split)
    yy={s:np.array([r['white'] for r in rows]) for s,rows in datasets.items()};result={}
    for source in ('motion_direction','measured_robot','raw','inertia'):
        obs={s:np.stack([r['channels'][source] for r in rows]).astype('float64') for s,rows in datasets.items()}
        # Native sensor dimensions have mixed units; feature spaces already share one encoder scale.
        if source=='measured_robot':
            scale=obs['train'].std(0).clip(1e-3);obs={k:v/scale for k,v in obs.items()}
        for view in (('full','leading_three','complement') if source in ('raw','inertia') else ('full',)):
            tf=fit_transform(obs['train'],view);X={s:tf(v) for s,v in obs.items()};ref=X['train'];scale=np.mean(np.sum(ref*ref,axis=1));K={s:x@ref.T/scale for s,x in X.items()};target=2*yy['train']-1;bias=target.mean()
            best=None
            for lam in (.01,.1,1.,10.):
                beta=np.linalg.solve(K['train']+lam*np.eye(len(target)),target-bias);score=K['validation']@beta+bias
                criterion=(accurately(yy['validation'],score),-float(np.mean(np.logaddexp(0,-(2*yy['validation']-1)*score))))
                if best is None or criterion>best[0]:best=(criterion,lam,beta)
            score=K['test']@best[2]+bias;y=yy['test'];metric=dict(validation_balanced_accuracy=best[0][0],regularization=best[1],test_balanced_accuracy=accurately(y,score),test_correct=int(np.sum((score>=0)==y)),test_total=len(y),**pairs(datasets['test'],y,score))
            result[source+'_'+view]=metric;print(source,view,metric,flush=True)
    out.write_text(json.dumps(dict(statement='Retrospective linear probe against measured continue-fork placement color; no goal, ID, or script branch is supplied to predictor. Probes use only prefix observations. The scene can contain layout cues.',
        counts={s:len(v) for s,v in datasets.items()},ambiguous_continue_excluded=excluded,results=result),indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('identity',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.identity,a.out)
