"""Export real camera frames and common-coordinate trajectories for the frozen inference systems."""
import base64
import io
import json
import numpy as np
from PIL import Image
import torch
from bridge import STRIDE
from score_bridge import restored,full_state
from score_student import FOUND,load_model,heads,choices,assemble
from sparse import sparse_sequence
from train_bridge import DEST,projected_row,sequence
from train_student import data_for,language,split,states,save
from native_anchor import AnchorAssets
from student import DATA,ROOT


def jpg(image):
    data=io.BytesIO();Image.fromarray(image).save(data,format='JPEG',quality=85)
    return base64.b64encode(data.getvalue()).decode('ascii')


def run():
    if not (DEST/'unseen/complete.json').exists():raise ValueError('Scoring must be complete')
    train=split()['train'];x=[]
    for r in train:
        with np.load(DATA/'multichunk/cache/episodes'/r['file']) as f:
            v=f['z'];x.append(v[np.linspace(0,len(v)-1,5,dtype=int)].astype('float32'))
    mat=np.concatenate(x);mu=mat.mean(0);cov=np.cov(mat-mu,rowvar=False);val,dirs=np.linalg.eigh(cov);axes=dirs[:,-3:][:,::-1].copy();mass=(val[-3:].sum()/val.sum())
    proto=json.loads((FOUND/'protocol.json').read_text());ordered=sorted((r for r in proto['windows'] if r['split']=='test'),key=lambda r:(r['task'],r['episode'],r['frame']))
    chosen=[]
    for tid in sorted({r['task'] for r in ordered})[:4]:chosen.append(next(r for r in ordered if r['task']==tid))
    rows={r['id']:r for r in split()['unseen']};reg=[rows[c['episode']] for c in chosen];examples=data_for(reg)
    full=json.loads((ROOT/'freeze.json').read_text());fz=json.loads((DEST/'freeze.json').read_text());small=load_model('semantic_motion_s11',full);inv=restored('pixels_s11',fz)
    words=language();assets=AnchorAssets(load_vision=False);routes=heads();index={r['ep']:r['start'] for r in json.loads((DATA/'frames224/index.json').read_text())}
    cam=np.load(DATA/'frames224/all_img.npy',mmap_mode='r');names=json.loads((DATA/'tasks.json').read_text());records=[]
    for e,case in zip(examples,chosen):
        begin=case['frame'];eid=e['id'];e['u']=projected_row(assets,e)
        arrays=dict(teacher=e['z'],small=states(small,e,words)[0],stale=sparse_sequence(assets,e,8),hold=full_state(assets,sequence(None,e,'hold'),e['task']),velocity=full_state(assets,sequence(None,e,'velocity'),e['task']),innovation=full_state(assets,sequence(inv,e,'pixels'),e['task']))
        scal=small.std.cpu().numpy();vals={};t=np.arange(begin-15,begin+16)
        for name,y in arrays.items():
            z,q,a,_=assemble([e],{eid:[begin]},[y]);pred=choices(routes,z,q,a)
            yy=y[t].detach().cpu().numpy();actual=e['z'][t].cpu().numpy()
            vals[name]=dict(points=np.round((yy-mu)@axes,5).tolist(),standardized_error=np.round(abs((yy-actual)/scal).mean(1),5).tolist(),cuts={m:6+int(pred[m][0][0]) for m in pred})
        with np.load(FOUND/'costs'/(case['name']+'.npz')) as f:cost=f['cost'].tolist()
        records.append(dict(id=eid,task=e['task'],instruction=names[str(e['task'])],origin=begin,model=vals,frames=[jpg(image) for image in cam[index[eid]+t]],cost=cost,measured=((t%STRIDE)==0).tolist()))
    save(ROOT/'display_data.json',dict(source_pca=dict(frames=len(mat),episodes=len(train),top3_variance=float(mass)),examples=records))


if __name__=='__main__':run()

