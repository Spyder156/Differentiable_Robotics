"""Forward parity to official full ACT on two genuine public images and a 100-command posterior."""
from pathlib import Path
import json,numpy as np,torch,cv2
from model import Policy,upstream,CAM,OBS,ENV,K,D
from fit import R,dump
def go():
    torch.set_num_threads(1);cv2.setNumThreads(0);stats=json.loads((R/'stats.json').read_text());row=next(x for x in json.loads((R/'source/episodes.json').read_text()) if x['split']=='validation')
    a=np.load(R/'data'/f"{row['id']}.npz");buf=np.memmap(R/'data'/f"{row['id']}.bin",mode='r',dtype=np.uint8)
    ims=np.stack([cv2.cvtColor(cv2.imdecode(buf[a['ix'][j]:a['ix'][j+1]],cv2.IMREAD_COLOR),cv2.COLOR_BGR2RGB) for j in (0,1)])
    g=torch.zeros(1,D);g[0,row['task']]=1.;q=(torch.from_numpy(a['q'][:1])-torch.tensor(stats['qm']))/torch.tensor(stats['qs'])
    t=np.arange(K);action=(torch.from_numpy(a['a'][t.clip(max=len(a['a'])-1)])[None]-torch.tensor(stats['am']))/torch.tensor(stats['astd']);pad=torch.tensor(t>=len(a['a']))[None]
    img=torch.from_numpy(ims).permute(0,3,1,2).float()/127.5-1
    raw={CAM[0]:img[0:1],CAM[1]:img[1:2],OBS:q,ENV:g,'action':action,'action_is_pad':pad}
    torch.manual_seed(11);ref=upstream();torch.manual_seed(11);m=Policy('native')
    with torch.no_grad():
        v=m.encode(torch.from_numpy(ims)[None,None])[:,0];f=m.input(v,q,g,None)|{'action':action,'action_is_pad':pad}
        torch.manual_seed(408);l,rx=ref(raw);torch.manual_seed(408);ll,rx2=m.stock(f)
        ref.eval();m.eval();y=ref.model(raw|{'observation.images':[raw[key] for key in CAM]})[0];yp=m.plan(v,q,g,None,torch.zeros(1,32))
    err=float((y-yp).abs().max());loss=float((l-ll).abs());assert err<1e-4 and loss<.001,(err,loss)
    dump(R/'profiles/upstream_parity.json',dict(official_type=str(type(ref)),sha_source_id=row['id'],resolution=list(ims.shape),posterior_loss_difference=loss,action_difference=err,raw=rx,shared=rx2,upstream_params=sum(x.numel() for x in ref.parameters()),all_model_params=sum(x.numel() for x in m.parameters()),hf_weights_downloaded=False))
if __name__=='__main__':go()
