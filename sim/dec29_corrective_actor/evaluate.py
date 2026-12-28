"""Execute locked teachers, cold base and corrected students on identical fresh native starts."""
from pathlib import Path
import argparse,hashlib,json,sys,time
import numpy as np
import torch
from native_collect import key,packet,Sensors,imgsha
from register import FAMILIES,KINDS,SEEDS,sha,write

def settings(c):
    return ['teacher','cold_fixed']+[f'{family}_{k}_{s}' for s in c['seeds'] for k in KINDS for family in FAMILIES]
@torch.inference_mode()
def evaluate(root,cold,assets,port):
    ban=Sensors(root,cold,assets,True);spec=json.loads((root/'protocol.json').read_text());env=ban.sim(port);dest=root/'test';dest.mkdir(exist_ok=True);loaded={}
    from study import Policy
    try:
        # Baselines and the first full balanced fit can execute while other seed checkpoints train.
        for wave in ('reference',11,22,33):
            for c in spec['test']:
                names=[n for n in settings(c)if (wave=='reference' and n in ('teacher','cold_fixed'))or isinstance(wave,int) and n.endswith('_'+str(wave))]
                for name in names:
                    path=dest/(key(c)+'_'+name+'.npz')
                    if path.exists():continue
                    if name not in ('cold_fixed','teacher'):
                        model=root/'models'/(name+'.pt');receipt=model.with_suffix('.json')
                        while not receipt.exists():time.sleep(2)
                        lock=json.loads(receipt.read_text())
                        if sha(model)!=lock['model_sha'] or sha(root/'protocol.json')!=lock['protocol']:raise ValueError('unsealed model')
                        k=name.split('_')[1]
                        if name not in loaded:
                            ck=torch.load(model,map_location='cuda',weights_only=True);net=Policy({a:ck[a]for a in ('zm','zs','qm','qs','am','ast')},512).cuda().eval();net.load_state_dict(ck);loaded[name]=net
                        net=loaded[name];weight=lock['model_sha']
                    elif name=='cold_fixed':
                        if name not in loaded:loaded[name]=ban.net()
                        net=loaded[name];k='fixed';weight=spec['files']['coverage_11']
                    else:weight=spec['files']['predictive_11.pt']
                    ob=env.fresh_reset(c['suite'],c['task'],c['init']);tid=ban.v.ids[ban.v.clean(ob['task'])];start=[env.fingerprint(),imgsha(ob['img']),imgsha(ob['wrist']),imgsha(ob['state'])]
                    start_file=dest/(key(c)+'_start.json')
                    if start_file.exists():
                        assert json.loads(start_file.read_text())==start,(c,name,'starting observation mismatch')
                    else:write(start_file,start)
                    if name=='teacher':ban.reset_teacher()
                    else:online=ban.Online(net,ban.v.text[tid],k)
                    rec={key:[]for key in ['q','applied','cut','rgb','rgb_tick','turn','image_sha']};prev=np.zeros(7,'f');end=False
                    for t in range(ob['max_steps']):
                        if name=='teacher':
                            fresh=ban.plan(ob,prev,tid)
                            cut=t%10==0
                            if cut:p=fresh
                            a=p[t%10];turn=np.nan
                        else:
                            z=ban.student_z(ob['img']);a,_=online.step(z,ob['state'],t);cut=online.cuts[-1]==t;turn=online.turns[-1]
                        rec['applied'].append(a.copy());rec['q'].append(ob['state'].copy());rec['cut'].append(cut);rec['turn'].append(turn);rec['image_sha'].append(imgsha(ob['img']))
                        if t%10==0:rec['rgb'].append(ob['img'][::2,::2].copy());rec['rgb_tick'].append(t)
                        res=env.step(a);ob.update(res);end=bool(res['success']);prev=a
                        if res['done']:break
                    if name!='teacher':
                        cuts=np.flatnonzero(rec['cut'])
                        for b in range((t+1)//24):
                            bb=cuts[(cuts>=b*24)&(cuts<(b+1)*24)]-b*24
                            assert len(bb)==2 and bb[0]==0 and 6<=bb[1]<=18
                    rec['rgb'].append(ob['img'][::2,::2].copy());rec['rgb_tick'].append(t+1)
                    packet(path,**rec,success=end,steps=t+1,start=start,terminal=env.fingerprint(),terminal_q=ob['state'],suite=c['suite'],task=c['task'],init=c['init'],method=name,weight=weight,protocol=sha(root/'protocol.json'),max_steps=ob['max_steps'])
                    print(path.name,t+1,end,flush=True)
        (root/'native.complete').write_text(sha(root/'protocol.json'))
    finally:env.close()
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('cold',type=Path);p.add_argument('assets',type=Path);p.add_argument('--port',type=int,default=22410);a=p.parse_args();evaluate(a.root,a.cold,a.assets,a.port)
