"""Stream small exhaustive action forks from A without retaining scene data on A."""
import argparse,hashlib,io,json,struct,sys
from pathlib import Path
from itertools import product
import numpy as np
from PIL import Image


ACTIONS=np.asarray([[0,0,0,0,0,0,-1],[0,0,0,0,0,0,1],[.18,0,0,0,0,0,-1],[-.18,0,0,0,0,0,-1],[0,.18,0,0,0,0,-1],[0,-.18,0,0,0,0,-1],[0,0,.18,0,0,0,-1]],dtype=np.float32)


def protocol(base):
    split=json.loads((base/'design.json').read_text())['splits'];rows=sorted(split['train'],key=lambda r:r['id'])
    scenes=[];rng=np.random.default_rng(193419)
    for tag,suites,initials in [('train',['spatial','object','goal'],[1,5,9,13,17,21,25,29]),('validation',['spatial','object','goal'],[11,34]),('novel',['10'],[7,38,49])]:
        for suite,task,init in product(suites,range(10),initials):
            row=rows[int(rng.integers(len(rows)))];n=int(rng.integers(16,49))
            scenes.append(dict(split=tag,suite=suite,task=task,init=init,donor=row['file'],history_count=n,key=f'{tag}_{suite}_{task:02d}_{init:02d}'))
    return dict(rows=scenes,actions=ACTIONS.tolist(),history='First 16–48 control ticks from a randomly assigned source demonstration, followed by four open stationary ticks; all 330 donor sequences use only source tasks, including test. Visual history captured at -12,-8,-4,0 ticks. Physics and RGB prefix checked across seven independent restores, no warm-start approximation.',target='Native images and measured EE/jaw at +4 and +8 ticks for hold, close, ±x, ±y and +z. Actuators have normalized Cartesian magnitude .18. Goal images for evaluation are supplied per trial. No target tasks, initial states or target goal-image/endpoint statistics enter training.',counts=dict(train=240,validation=60,novel=30),origin='Exploratory corrective experiment after seeing source-demonstration models choose nearly constant actions on separate 16-state diagnostic. New intervention cohorts registered before sampling their outcomes.',fit='Identical source groups/branches and actor-conditioned predictor. Compare factual-only vs within-prefix alternative discrimination vs equal-example independently paired wrong alternatives. Three source seeds, no choice based on physical target set.')


def rez(img):
    return np.asarray(Image.fromarray(img).resize((224,224),Image.Resampling.BICUBIC))


def produce(base,server,port,shard,shards,seen,logfile):
    from sim_client import Sim
    spec=protocol(base);sim=Sim(port=port,server=str(server),log=str(logfile))
    try:
        for i,row in enumerate(spec['rows']):
            if i%shards!=shard or row['key'] in seen:continue
            with np.load(base/'episodes'/row['donor']) as f:prefix=list(f['a'][:row['history_count']])+[ACTIONS[0]]*4
            if len(prefix)<13:raise ValueError('Short source prefix')
            ref=None;out=[];states=[]
            for cmd in ACTIONS:
                first=sim.fresh_reset(row['suite'],row['task'],row['init']);start=sim.fingerprint()
                hist=[];hq=[]
                for t,u in enumerate(prefix):
                    obs=sim.step(u)
                    if len(prefix)-1-t in [12,8,4,0]:hist.append(rez(obs['img']));hq.append(obs['state'])
                current=sim.fingerprint();hist=np.stack(hist);hq=np.stack(hq)
                if ref is None:ref=(start,current,hist,hq)
                if (start,current)!=ref[:2] or not np.array_equal(ref[2],hist) or not np.array_equal(ref[3],hq):raise RuntimeError(row['key']+' native prefix mismatch')
                imgs=[];q=[]
                for t in range(8):
                    obs=sim.step(cmd);q.append(obs['state'])
                    if t in [3,7]:imgs.append(rez(obs['img']))
                out.append(imgs);states.append(q)
            buf=io.BytesIO();np.savez_compressed(buf,history=ref[2],history_q=ref[3],history_actions=np.asarray(prefix[-12:]),rgb=np.asarray(out),q=np.asarray(states),actions=ACTIONS,initial_fingerprint=ref[0],fork_fingerprint=ref[1],task_name=first['task']);b=buf.getvalue()
            meta=json.dumps(dict(key=row['key'],length=len(b),sha=hashlib.sha256(b).hexdigest())).encode()
            s=sys.stdout.buffer;s.write(struct.pack('!I',len(meta)));s.write(meta);s.write(b);s.flush()
    finally:sim.close()


def receive(dest):
    dest.mkdir(exist_ok=True,parents=True);stream=sys.stdin.buffer
    while header:=stream.read(4):
        if len(header)!=4:raise EOFError('Truncated header')
        meta=json.loads(stream.read(struct.unpack('!I',header)[0]));b=stream.read(meta['length'])
        if hashlib.sha256(b).hexdigest()!=meta['sha']:raise IOError(meta['key']+' stream checksum failed')
        final=dest/(meta['key']+'.npz')
        if final.exists():
            if hashlib.sha256(final.read_bytes()).hexdigest()!=meta['sha']:raise IOError('Existing result differs')
        else:
            temp=final.with_suffix('.partial');temp.write_bytes(b);temp.replace(final)
        print(meta['key'],len(b),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['produce','receive','register']);p.add_argument('base',type=Path)
    p.add_argument('--server',type=Path);p.add_argument('--log',type=Path);p.add_argument('--port',type=int);p.add_argument('--shard',type=int,default=0);p.add_argument('--shards',type=int,default=4);p.add_argument('--seen',default='');a=p.parse_args()
    if a.mode=='register':print(json.dumps(protocol(a.base),indent=2))
    if a.mode=='receive':receive(a.base)
    if a.mode=='produce':produce(a.base,a.server,a.port,a.shard,a.shards,set(a.seen.split(',')),a.log)

