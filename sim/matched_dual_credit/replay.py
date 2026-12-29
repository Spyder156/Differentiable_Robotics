"""Regenerate actual camera frames from already recorded native source commands."""
import hashlib
import io
import json
import sys
from pathlib import Path
import numpy as np
from PIL import Image
from sim_client import Sim


def h(x):return hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest()


def main():
    root=Path('/tmp/aktok_matched_dual_native')
    source=np.load(io.BytesIO(sys.stdin.buffer.read()));a=source['a'];meta=json.loads(str(source['case']))
    env=Sim(27740,server=str(root/'inputs/server.py'),log='/dev/null')
    try:
        obs=env.fresh_reset(meta['suite'],meta['task'],meta['init']);images=[];wrists=[];ticks=[];errors={}
        for t in range(len(a)+1):
            for key,code in (('front_hash',h(obs['img'])),('wrist_hash',h(obs['wrist'])),('q_hash',h(obs['state'])),('physics',env.fingerprint())):
                errors[key]=errors.get(key,0)+int(str(source[key][t])!=code)
            if t%4==0 or t==meta['fork'] or t==len(a):
                imgs=[np.array(Image.fromarray(obs[k]).resize((112,112),Image.Resampling.BICUBIC)) for k in ('img','wrist')]
                images.append(imgs[0]);wrists.append(imgs[1]);ticks.append(t)
            if t<len(a):
                assert not obs.get('done',False)
                obs=env.step(a[t])
        goal=int(obs.get('success',False));assert goal==meta['goal'],meta
        env._send({'cmd':'end_metrics'});record=env._recv();f=record['fields']
        buf=io.BytesIO();np.savez_compressed(buf,case=source['case'],rgb=np.stack(images),wrist=np.stack(wrists),ticks=ticks,
            goal=goal,errors=json.dumps(errors),names=record['objects'],targets=record['terminals'],grasp=f['grasp'],rise=f['rise'],clauses=f['clauses'])
        sys.stdout.buffer.write(buf.getbuffer())
    finally:env.close()

if __name__=='__main__':main()
