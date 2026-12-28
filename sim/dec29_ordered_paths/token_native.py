"""One actual 96D visual token per run. Motors have no access to the reference video."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
import torch
from capture import record,start,rgb,digest,send
from protocol import LENGTH,sha
from token_protocol import ARMS
from whole_token import TokenActor,TOKEN

def execute(args):
    from sim_client import Sim
    root=args.root;pa=root.parent;spec=json.loads((root/'protocol.json').read_text());selection=json.loads((pa/'selection.json').read_text())
    fit=json.loads((root/'fit.json').read_text());assert fit['parent_fit']==sha(pa/'fit.json')
    lock=json.loads((root/'launch.json').read_text());assert all(sha(root/k)==v for k,v in lock['files'].items())
    model=TokenActor(root);model.gain=float(selection['gain']);modes=[*ARMS,'codec_ceiling']
    env=Sim(port=args.port,server=args.server,log=str(root/f'sim_{args.port}.log'))
    try:
        for ix,r in enumerate(spec['cases']):
            if ix%2!=args.shard or r['key'] in args.skip.split(','):continue
            refs=[record(env,r,j)for j in (0,1)]
            assert refs[0]['start']==refs[1]['start']
            full=np.stack([p['rgb']for p in refs]);prompt=full.copy();prompt[1,-1]=prompt[0,-1]
            z=[model.visual(prompt[j,0],prompt[j])[0]for j in (0,1)]
            per={k:[]for k in ('q','rgb','actions','requested','done','end','query_camera_sha','tokens')};seen={};checks=0
            for o in (0,1):
                buf={k:[]for k in per}
                for mode in modes:
                    src,fingerprint=start(env,r);assert fingerprint==refs[o]['start']
                    learned=mode not in ('hold','demonstration')
                    if mode=='codec_ceiling':tok=model.code_from_teacher(refs[o]['a'])
                    elif learned:tok=model.tokenize(mode,z[o],z[1-o] if mode.endswith('_swapped') else None)
                    else:tok=np.zeros(TOKEN,'f')
                    # No route frames, route codes or demonstration commands enter the low-level motor.
                    if learned:model.motor_reset(tok,rgb(src['img']),src['state'])
                    ims=[rgb(src['img'])];q=[src['state']];acts=[];did=[];dig=[digest(ims[0])];h=hashlib.sha256(b'initial')
                    for t in range(LENGTH):
                        if learned:a=model.step(t,ims[-1],src['state']);model.applied(a)
                        elif mode=='demonstration':a=refs[o]['a'][t]
                        else:a=np.array([0,0,0,0,0,0,-1],'f')
                        src=env.step(a);im=rgb(src['img']);state=src['state'];imhash=digest(im)
                        h.update(np.ascontiguousarray(a,'f').tobytes());key=h.digest();v=(imhash,digest(state))
                        if key in seen:assert seen[key]==v;checks+=1
                        else:seen[key]=v
                        ims.append(im);q.append(state);acts.append(a);did.append(src['done']);dig.append(imhash)
                    end=env.fingerprint()
                    if mode=='demonstration':assert end==refs[o]['end'] and np.array_equal(ims,refs[o]['rgb']) and np.array_equal(q,refs[o]['q'])
                    for k,v in zip(buf,(q,ims,acts,acts,did,end,dig,tok)):buf[k].append(v)
                for k,v in buf.items():per[k].append(v)
            for family in ('direct','geometry'):
                a=modes.index(family+'_token_swapped');b=modes.index(family+'_token')
                for o in (0,1):
                    for k in ('tokens','actions','q','rgb'):assert np.array_equal(per[k][o][a],per[k][1-o][b]),(r['key'],family,k)
            packet={k:np.asarray(v)for k,v in per.items()};packet.update(methods=modes,shared_prefix_checks=checks,fit=sha(root/'fit.json'),launch=sha(root/'launch.json'),selection=sha(pa/'selection.json'),goal_rgb=full,goal_q=np.stack([r['q']for r in refs]),goal_a=np.stack([r['a']for r in refs]),goal_end=[r['end']for r in refs],start=refs[0]['start'])
            send(r['key'],packet)
    finally:env.close()

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--server',required=True);p.add_argument('--port',type=int,required=True);p.add_argument('--shard',type=int,default=0);p.add_argument('--skip',default='');args=p.parse_args();torch.set_num_threads(1);execute(args)
