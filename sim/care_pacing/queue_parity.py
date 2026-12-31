"""Independently exercise both score implementations on six real source sensor histories."""
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from register import FORK,OLD,seal,sha
from queue_protocol import QROOT
from queue_geometry import paired_geometry


def validate():
    torch.set_num_threads(1)
    # Use the exact archived policy code without loading any benchmark environments.
    sys.path.insert(0,str(FORK/'producer'))
    from pixel_model import HISTORY,PixelActor
    clock=PixelActor('turn').eval();weights=OLD/'fits/true_turn_11.pt'
    clock.load_state_dict(torch.load(weights,map_location='cpu',weights_only=True)['state'])
    def wall(c,h,text,proposal,age):
        hid=c.encode_tokens(*[torch.stack(v)[None]for v in zip(*h)],text)
        anchor=torch.tensor([[HISTORY-1]]);idx=torch.full_like(anchor,age)
        return {'margin':float(c.logit(hid,anchor,idx,torch.from_numpy(proposal)[None])-c.threshold)}
    with np.load(FORK/'early/18/compact.npz')as z:ids=sorted(z['id'].tolist())[:6]
    rows=[]
    with torch.no_grad():
        for i in ids:
            file=FORK/'fit/branches'/(i+'_normal.npz')
            with np.load(file)as z:
                hist=[]
                for front,wrist,q,prev in zip(z['front'],z['wrist'],z['sensor_q'],z['sensor_prev']):
                    tokens=clock.frame_tokens(torch.from_numpy(front)[None],torch.from_numpy(wrist)[None]);hist.append((*[v[0]for v in tokens],torch.from_numpy(q),torch.from_numpy(prev)))
                text=torch.from_numpy(z['language'])[None];plan=z['held'];age=int(z['age'])
                states={j:(float(j),0,1.,z['sensor_prev'][min(len(hist)-1,len(hist)-1-age+j)])for j in range(age+1)}
                a,b=paired_geometry(clock,hist,text,plan,age,states,wall,verify_normal=True)
                err=abs(a['margin']-b['margin']);assert err<1e-5,(i,err)
                rows.append(dict(id=i,max_margin_error=err,same_decision=(a['margin']>0)==(b['margin']>0),source=sha(file)))
    seal(QROOT/'normal_parity.json',dict(rows=rows,clock=sha(weights),scope='Mathematical normal-age numerical parity on archived real source camera histories, CPU. Identity fast path bypassed; native wall replays audited separately.'))
    print(rows)

if __name__=='__main__':validate()
