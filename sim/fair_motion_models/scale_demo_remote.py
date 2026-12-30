"""Measure the same held demonstration rows at true 112 px without retaining a second image corpus."""
import hashlib,io,json
import numpy as np,pyarrow.parquet as pq,torch
from PIL import Image
from bank import LANG
from bridge import BridgeActor
from intact import IntactActor
from demo_remote import score,packet
from contact_extract import write_packet
from pixels import DESIGN,location


def read112(row):
    t=pq.read_table(location(row),columns=['image','wrist_image','state','actions','frame_index'],use_threads=False).to_pydict();n=len(t['state']);assert t['frame_index']==list(range(n));z=np.empty((n,2,112,112,3),'u1')
    for v,k in enumerate(('image','wrist_image')):
        for i,b in enumerate(t[k]):
            with Image.open(io.BytesIO(b['bytes']))as im:z[i,v]=im.convert('RGB').resize((112,112),Image.Resampling.BICUBIC)
    return z,np.array(t['state'],'f'),np.array(t['actions'],'f')


def main():
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest');cfg=json.loads(packet());spec=json.loads(DESIGN.read_text())['splits'];case=[]
    for split,n in [('validation',2),('unseen',4)]:
        for task in sorted({r['task']for r in spec[split]}):
            rs=sorted((r for r in spec[split]if r['task']==task),key=lambda r:hashlib.sha256(('fair-motion-demo-v1/'+str(r['id'])).encode()).hexdigest())[:n];case.extend((split,r)for r in rs)
    with np.load(LANG)as x:lang=torch.from_numpy(((x['tokens']*x['mask'][...,None]).sum(1)/x['mask'].sum(1)[:,None]).astype('f')).cuda()
    raw=packet();assert hashlib.sha256(raw).hexdigest()==cfg['weight'];ck=torch.load(io.BytesIO(raw),map_location='cuda',weights_only=True);del raw
    with torch.device('meta'):model=IntactActor(ck['mode'])if cfg['family']=='intact'else BridgeActor(ck['mode'])
    model.load_state_dict(ck['state'],assign=True);del ck;model.eval();rows=[score(model,(split,r,*read112(r)),lang)for split,r in case]
    result = dict(checkpoint=cfg['weight'], rows=rows, threshold=float(model.threshold))
    write_packet('result.json', json.dumps(result, allow_nan=False).encode())

if __name__=='__main__':main()
