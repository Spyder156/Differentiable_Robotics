"""Independently execute trained or distilled goal binding on frozen native fork outcomes."""
from pathlib import Path
import sys, json
import torch,numpy as np
from native_anchor import AnchorAssets
from distill import Ground
import fit
import goal_query
root=Path(sys.argv[1]);ident=Path(sys.argv[2]);dst=root/'ground_placement'
@torch.inference_mode()
def choose():
    assets=AnchorAssets();ground=Ground().cuda()
    ck=torch.load(root/'ground_reader.pt',weights_only=True)
    ground.load_state_dict(ck['state']);m=ck['m'];s=ck['s']
    with np.load('/dev/shm/dec27_repr/projections.npz') as f:
        cm,cb,pm,pb=[torch.as_tensor(f[k],device='cuda') for k in ['mu0','basis0','mu1','basis1']]
    scores={}
    for co,groups,reps,prefix in [('val',range(30,34),range(4),ident/'prefixes'),('earlier',range(38,46),range(4,8),root/'placements/forks'),('independent',range(46,50),range(8,12),dst/'forks')]:
        rows=[];ids=[]
        for g in groups:
            for rep in reps:
                name=f'i{g:03}_s{rep:02}'
                with np.load(prefix/(name+'.npz')) as f:img=f['rgb'][1::2];q=f['proprio'][1::2];a=f['prev_action'][1::2]
                z=assets.vision_batch(img)
                d=torch.cat([(z[:,:768]-cm)@cb,((z[:,768:].reshape(-1,16,768)-pm)@pb).flatten(1)],1)
                uv=128*ground((d.half().float()-m)/s).cpu().numpy()
                rows.append(dict(group=g,rep=rep%4,scenario=0,uv=uv,dino=d.half().cpu().numpy(),q=q,prev=a,height=np.zeros((len(q),2))))
                ids.extend([name+'_white',name+'_red'])
        scores[co]={}
        for mode in ['geometry','scalar','query_geometry','query_scalar']:
            pack=goal_query.pack if mode.startswith('query') else fit.batch
            model=goal_query.Reader if mode.startswith('query') else fit.Model
            (x,_,_),_=pack(rows,mode,'cuda');w=torch.load(root/(mode+'.pt'),weights_only=True)
            net=model(x.shape[-1],mode).cuda();net.load_state_dict(w['state'])
            pred=net((x-w['mean'])/w['std'])[0][:,-1].cpu().numpy()
            scores[co][mode]=dict(zip(ids,map(float,pred)))
    doc={}
    for co in ['earlier','independent']:
        doc[co]={}
        for mode,values in scores[co].items():
            th=float(np.median(list(scores['val'][mode].values())));ordered=sorted(values,key=lambda k:(values[k],k));take=set(ordered[:len(ordered)//2])
            doc[co][mode]={k:dict(score=v,budget=k in take,threshold=v<th)for k,v in values.items()}
    (dst/'decisions.json').write_text(json.dumps(doc,indent=2))
def score():
    doc=json.loads((dst/'decisions.json').read_text());out={}
    for co,modes in doc.items():
        folder=root/'placements/forks' if co=='earlier' else dst/'forks';out[co]={}
        for m,values in modes.items():
            o={}
            for strat in ['budget','threshold']:
                ok=0;calls=0;deltas=[]
                for k,v in values.items():
                    name,color=k.rsplit('_',1);g=int(color=='red');a=json.loads((folder/(name+'.json')).read_text())['success'];choose=v[strat]
                    ok+=int(a[1+g if choose else 0][g]);calls+=int(choose);deltas.append(int(a[g+1][g])-int(a[0][g]))
                o[strat]=dict(success=ok,calls=calls,n=len(values))
            out[co][m]=o
    (dst/'results.json').write_text(json.dumps(out,indent=2))
if __name__=='__main__':
    if sys.argv[3]=='lock':choose()
    else:score()
