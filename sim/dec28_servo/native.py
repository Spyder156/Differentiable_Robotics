"""Render an external goal, then physically execute camera-only controllers on identically reset native starts."""
import argparse
from hashlib import sha256
import io,json,struct,sys
from pathlib import Path
import numpy as np
from PIL import Image
import torch

from control import Controller
from protocol import ACTIONS,ARMS,FAMILIES,sha


def rez(im):return np.asarray(Image.fromarray(im).resize((224,224), Image.Resampling.BICUBIC))


def digest_array(value):return sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


class Vision:
    def __init__(self,root,dino):
        from pixel_camera import PixelCamera
        from straight_model import VisualEncoder
        self.camera=PixelCamera(dino,root/'projections.npz').cuda().eval()
        ck=torch.load(root/'small_straight_11.pt',map_location='cpu',weights_only=True)
        self.straight=VisualEncoder(False).cuda().eval();self.straight.load_state_dict(ck['encoder'])

    @torch.inference_mode()
    def __call__(self,im):
        cells=self.camera.cells(self.camera.prefix(rez(im)[None])).half().float()
        return dict(raw=cells.flatten().cpu().numpy(),straight=self.straight(cells).flatten().cpu().numpy())


def advance(sim,actions):
    sim._send(dict(cmd='servo_batch',actions=np.asarray(actions,dtype=np.float64).tolist())); return sim._recv()


def starting(sim,row,pre):
    o=sim.fresh_reset(row['suite'],row['task'],row['init']);assert row['init']<o['n_init']
    a=sim.fingerprint(); obs=advance(sim,pre)
    receipt=[a,sim.fingerprint(),digest_array(obs['img']),digest_array(obs['wrist']),digest_array(obs['state']),digest_array(obs['states'])]
    return obs,receipt,o['task']


def goal_reference(sim,row,pre):
    goals=[];ref=None
    for family in FAMILIES:
        obs,receipt,task=starting(sim,row,pre)
        if ref is None:ref=receipt;start=obs['img'];q0=obs['state']
        if receipt!=ref:raise ValueError(f'reference start mismatch {row["key"]} {family} {receipt} {ref}')
        imgs=[rez(obs['img'])];states=[];flags=[]
        for command in row['goal_sequences'][family]:
            obs=advance(sim,[ACTIONS[command]]*4);imgs.append(rez(obs['img']));states.extend(obs['states']);flags.extend(obs['dones'])
        goals.append(dict(image=obs['img'],rgb=imgs,q=np.array(states),flags=flags,final_fp=sim.fingerprint()))
    return ref,start,q0,goals,task


def measure(sim,engine,vision,row,pre):
    receipt,first,q0,goals,task=goal_reference(sim,row,pre)
    enc_goals=[vision(g['image']) for g in goals];start_code=vision(first)
    rng=np.random.default_rng(int(sha256(('servo-random/'+row['key']).encode()).hexdigest()[:15],16))
    cam=[];states=[];done=[];choices=[];fps=[];goal_q=[g['q'] for g in goals]
    for i,family in enumerate(FAMILIES):
        cg=[];sg=[];dg=[];ag=[];fg=[]
        for arm in ARMS:
            obs,match,_=starting(sim,row,pre)
            if receipt!=match:raise ValueError(f'policy start mismatch {row["key"]} {arm} {family} {match} {receipt}')
            rgb=[rez(obs['img'])];q=[];flags=[];selected=[];plan=None
            for t in range(4):
                if arm=='oracle':act=row['goal_sequences'][family][t]
                elif arm=='hold':act=0
                elif arm=='random':act=rng.integers(7)
                elif arm=='raw_openloop' and plan is not None:act=plan[t]
                else:
                    current=start_code if t==0 else vision(obs['img'])
                    seq=engine.select(arm,current,enc_goals[i],4-t,selected[-1] if selected else -1)
                    if arm=='raw_openloop':plan=seq
                    act=int(seq[0])
                selected.append(int(act));obs=advance(sim,[ACTIONS[act]]*4);rgb.append(rez(obs['img']));q.extend(obs['states']);flags.extend(obs['dones'])
            fingerprint=sim.fingerprint()
            if arm=='oracle' and (not np.array_equal(rgb,goals[i]['rgb']) or not np.array_equal(q,goal_q[i]) or fingerprint!=goals[i]['final_fp']):
                raise ValueError(f'Oracle did not reproduce its native trajectory {row["key"]} {family}')
            cg.append(rgb);sg.append(q);dg.append(flags);ag.append(selected);fg.append(fingerprint)
        cam.append(cg);states.append(sg);done.append(dg);choices.append(ag);fps.append(fg)
    # Flag every same-command prefix across arms and goals independently of success.
    seen={};shared_count=0;q_max=0.;pixel_max=0;bad_prefixes=0
    for i in range(len(FAMILIES)):
        for j in range(len(ARMS)):
            for t in range(1,5):
                key=tuple(choices[i][j][:t]);actual=(np.asarray(states[i][j])[t*4-1],cam[i][j][t])
                if key not in seen:seen[key]=actual;continue
                shared_count+=1;prior=seen[key];qerr=float(np.max(np.abs(prior[0]-actual[0])))
                pix=int(np.abs(prior[1].astype(np.int16)-actual[1]).max());q_max=max(q_max,qerr);pixel_max=max(pixel_max,pix)
                bad_prefixes+=int(qerr>0 or pix>0)
    buf=io.BytesIO();np.savez_compressed(buf,start=rez(first),q0=q0,goal_rgb=np.asarray([g['rgb'] for g in goals]),
        goal_q=np.array(goal_q),rgb=np.asarray(cam),q=np.asarray(states),actions=np.asarray(choices),native_task_done=np.asarray(done),
        start_receipt=receipt,end_receipts=fps,goal_end_receipts=[g['final_fp'] for g in goals],task_name=task,
        shared_prefix_checks=np.asarray([shared_count,bad_prefixes,q_max,pixel_max]))
    return buf.getvalue()


def send(data,meta):
    meta.update(n=len(data),sha=sha256(data).hexdigest());hdr=json.dumps(meta).encode();out=sys.stdout.buffer
    out.write(struct.pack('!I',len(hdr)));out.write(hdr);out.write(data);out.flush()


def run(args):
    from sim_client import Sim
    root=args.root;spec=json.loads((root/'protocol.json').read_text());lock=json.loads((root/'fit.json').read_text())
    assert sha(root/'protocol.json')==lock['protocol'] and sha(root/'control.py')==lock['policy_sha']
    assert all(sha(root/f)==d for f,d in lock['files'].items())
    assert sha(root/'prefix_commands.npz')==spec['prefixes_sha']
    readout=Controller(root);vision=Vision(root,args.dino)
    sim=Sim(port=args.port,server=str(root/'server.py'),log=str(root/f'sim_{args.port}.log'))
    skip=set(args.skip.split(','))
    try:
        with np.load(root/'prefix_commands.npz') as prefixes:
            for n,row in enumerate(spec['cases']):
                if n%args.shards!=args.shard or row['key'] in skip:continue
                print(row['key'],'begin',file=sys.stderr,flush=True)
                for attempt in range(2):
                    try:
                        blob=measure(sim,readout,vision,row,prefixes[row['key']]);break
                    except ValueError as e:
                        send(str(e).encode(),dict(key=row['key'],type='mismatch',attempt=attempt));blob=None
                if blob is not None:send(blob,dict(key=row['key'],type='native',attempt=attempt,lock=sha(root/'launch.json')))
    finally:sim.close()


def receive(root):
    native=root/'native';native.mkdir(exist_ok=True);audit=root/'mismatches';audit.mkdir(exist_ok=True)
    stream=sys.stdin.buffer
    while header:=stream.read(4):
        if len(header)!=4:raise EOFError('Incomplete packet')
        n=struct.unpack('!I',header)[0];meta=json.loads(stream.read(n));data=stream.read(meta['n'])
        if sha256(data).hexdigest()!=meta['sha']:raise IOError('Native trajectory group corrupted in transit')
        if meta['type']=='native':
            if meta['lock']!=sha(root/'launch.json'):raise ValueError('Wrong native runtime lock')
            dest=native/(meta['key']+'.npz')
        else:dest=audit/(meta['key']+f'_attempt{meta["attempt"]}.txt')
        if dest.exists() and dest.read_bytes()!=data:raise IOError(f'Existing different group {dest}')
        temp=dest.with_suffix('.part');temp.write_bytes(data);temp.replace(dest)
        print(meta['key'],meta['type'],len(data),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['run','receive']);p.add_argument('root',type=Path);p.add_argument('--dino',type=Path)
    p.add_argument('--port',type=int,default=21980);p.add_argument('--shards',type=int,default=1);p.add_argument('--shard',type=int,default=0);p.add_argument('--skip',default='');args=p.parse_args()
    torch.set_num_threads(1)
    if args.mode=='run':run(args)
    else:receive(args.root)
