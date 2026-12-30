"""Extract verified historical sensor rows in a source/test-preserving order, before loading any new camera output."""
import hashlib,json,os
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from mirror import BASE,write

D=BASE.parent/'overnight_physics/evidence';OUT=BASE/'contact';S=Path(__file__).parent


def one(item):
    r,end=item
    f=Path(r['split'])/(r['id']+'.npz')
    with np.load(D/'data'/f)as z:
        ticks=z['ticks'];idx=np.searchsorted(ticks,[end-8,end-4,end]);assert (ticks[idx]==[end-8,end-4,end]).all()
        rgb=np.stack([z[k][idx]for k in ('rgb','wrist')],1);q=z['q'][idx];ac=z['actions'][ticks[:-1]<end];cmd=hashlib.sha256(ac.tobytes()).hexdigest();assert str(z['id'])==r['id']
    with np.load(D/'features'/f)as z:
        target=int(z['target']);result=int(z['outcome'][target]);assert str(z['group'])==r['group']
    return rgb,q,result,cmd


def main():
    OUT.mkdir(exist_ok=True);write(OUT/'protocol.json',(S/'contact_protocol.json').read_bytes())
    rows=[json.loads(v)for v in(D/'manifest.jsonl').read_text().splitlines()];assert len(rows)==3590
    cut={};censored=[]
    for r in rows:
        with np.load(D/'data'/r['split']/(r['id']+'.npz'))as z:
            end=min(int(z['decision']),int(z['ticks'][-1]));cut[r['group']]=min(cut.get(r['group'],end),end)
            if end<int(z['decision']):censored.append(dict(id=r['id'],missing=int(z['decision'])-end))
    seen={};images=[];idxs=[];qs=[];ys=[];cmds=[]
    with ThreadPoolExecutor(4)as pool:
        for part in range(0,len(rows),10):
            for rgb,q,y,ch in pool.map(one,[(r,cut[r['group']])for r in rows[part:part+10]]):
                look=[]
                for t in rgb:
                    pair=[]
                    for im in t:
                        key=hashlib.sha256(im.tobytes()).digest()
                        if key not in seen:seen[key]=len(images);images.append(im.copy())
                        pair.append(seen[key])
                    look.append(pair)
                idxs.append(look);qs.append(q);ys.append(y);cmds.append(ch)
            if part%250==0:print(part,len(images),flush=True)
    for group in {r['group']for r in rows}:
        indices=[i for i,r in enumerate(rows)if r['group']==group];assert len(indices)==5 and len({cmds[i]for i in indices})==1
    with (OUT/'sensor.npz.partial').open('wb')as f:
        # Publish the sensors without outcomes; the A camera extraction process is wholly label-blind.
        np.savez_compressed(f,pixels=np.asarray(images),index=np.asarray(idxs,'i4'),q=np.asarray(qs,'f'),id=np.asarray([r['id']for r in rows]),split=np.asarray([r['split']for r in rows]))
    (OUT/'sensor.npz.partial').replace(OUT/'sensor.npz')
    with (OUT/'labels.npz').open('wb')as f:np.savez_compressed(f,hold=np.asarray(ys,'i1'),command_hash=np.asarray(cmds),**{k:np.asarray([r[k]for r in rows])for k in ('id','split','group','mode','task_name')})
    seal=dict(physically_censored=censored,group_decision_cutoff=cut,rows=len(rows),groups=len({r['group']for r in rows}),unique_frames=len(images),source_manifest=hashlib.sha256((D/'manifest.jsonl').read_bytes()).hexdigest(),labels=hashlib.sha256((OUT/'labels.npz').read_bytes()).hexdigest(),sensor=hashlib.sha256((OUT/'sensor.npz').read_bytes()).hexdigest(),protocol=hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest(),counts=dict(Counter(r['split']for r in rows)))
    write(OUT/'source_lock.json',(json.dumps(seal,indent=2)+'\n').encode())

if __name__=='__main__':main()
