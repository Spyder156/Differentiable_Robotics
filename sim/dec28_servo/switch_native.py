"""Collect source camera action transitions and execute separately sealed test policies."""
import argparse,io,json,struct,sys
from pathlib import Path
from hashlib import sha256
import numpy as np
import torch
import native
from protocol import ACTIONS,sha
from switch_control import MixedController
from switch_protocol import ARMS,FAMILIES


def collect(sim,vision,row,pre):
    photos=[];codes=[];states=[];sequences=[];middles=[];ends=[];cache={};receipt=None;target=np.array(row['second'])
    for arm in (0,1):
        images=[];raw=[];qs=[];cmds=[];mids=[];term=[]
        for a in range(7):
            b=int(target[a]) if arm else a
            start,fp,_=native.starting(sim,row,pre)
            if receipt is None:receipt=fp
            if fp!=receipt:raise ValueError(f'Different source start in {row["key"]}')
            middle=native.advance(sim,[ACTIONS[a]]*4);mid=sim.fingerprint()
            end=native.advance(sim,[ACTIONS[b]]*4);fin=sim.fingerprint()
            im=np.stack([native.rez(x['img'])for x in (start,middle,end)])
            values=[]
            for img in im:
                h=native.digest_array(img)
                if h not in cache:cache[h]=vision(img)['raw']
                values.append(cache[h])
            images.append(im);raw.append(values);qs.append(np.concatenate([middle['states'],end['states']]));cmds.append([a,b]);mids.append(mid);term.append(fin)
        photos.append(images);codes.append(raw);states.append(qs);sequences.append(cmds);middles.append(mids);ends.append(term)
    photos=np.asarray(photos);codes=np.asarray(codes);states=np.asarray(states)
    if middles[0]!=middles[1] or not np.array_equal(photos[0,:,:2],photos[1,:,:2]) or not np.array_equal(states[0,:,:4],states[1,:,:4]):
        raise ValueError(f'Source alternatives differ before their second command in {row["key"]}')
    for a,b in enumerate(target):
        if a==b and (ends[0][a]!=ends[1][a] or not np.array_equal(photos[0,a],photos[1,a]) or not np.array_equal(states[0,a],states[1,a])):
            raise ValueError(f'Identical complete source program diverged in {row["key"]}')
    buf=io.BytesIO();np.savez_compressed(buf,rgb=photos,raw=codes,q=states,start_receipt=receipt,middle_receipts=middles,end_receipts=ends,commands=sequences);return buf.getvalue()


def run(a):
    from sim_client import Sim
    root=a.root;base=root.parent;source=a.mode=='source';spec=json.loads((root/'protocol.json').read_text());which='source_lock.json' if source else 'launch.json';lock=json.loads((root/which).read_text())
    for p,d in lock['files'].items():assert sha(root/p)==d,p
    assert sha(base/'launch.json')==spec['parent']
    cam=native.Vision(base,a.dino);engine=None if source else MixedController(root);native.ARMS=ARMS;native.FAMILIES=FAMILIES
    sim=Sim(port=a.port,server=str(base/'server.py'),log=str(root/f'sim_{a.port}.log'))
    try:
        with np.load(root/'prefix_commands.npz') as pre:
            for i,row in enumerate(spec['source' if source else 'cases']):
                if i%2!=a.shard or row['key'] in a.skip.split(','):continue
                print(row['key'],'begin',file=sys.stderr,flush=True)
                for attempt in range(2):
                    try:
                        blob=collect(sim,cam,row,pre[row['key']]) if source else native.measure(sim,engine,cam,row,pre[row['key']])
                        break
                    except ValueError as e:
                        native.send(str(e).encode(),dict(key=row['key'],type='mismatch',attempt=attempt));blob=None
                if blob is None:raise ValueError('Repeated unmatched physical prefix '+row['key'])
                native.send(blob,dict(key=row['key'],type='native',attempt=attempt,lock=sha(root/which)))
    finally:sim.close()


def receive(root,source):
    dst=root/('calibration' if source else 'native');dst.mkdir(exist_ok=True);audit=root/'mismatches';audit.mkdir(exist_ok=True)
    lock=sha(root/('source_lock.json' if source else 'launch.json'));stream=sys.stdin.buffer
    while header:=stream.read(4):
        if len(header)!=4:raise EOFError('Truncated native switch stream')
        metadata=json.loads(stream.read(struct.unpack('!I',header)[0]));data=stream.read(metadata['n'])
        if sha256(data).hexdigest()!=metadata['sha']:raise IOError(metadata['key']+' transfer checksum mismatch')
        if metadata['type']=='native':
            if metadata['lock']!=lock:raise ValueError('Calibration or controller receipt differs')
            dest=dst/(metadata['key']+'.npz')
        else:dest=audit/(metadata['key']+'_attempt'+str(metadata['attempt'])+'.txt')
        if dest.exists() and dest.read_bytes()!=data:raise ValueError('Different immutable rerun at '+str(dest))
        tmp=dest.with_suffix('.part');tmp.write_bytes(data);tmp.replace(dest);print(metadata['key'],metadata['type'],len(data),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['source','test','receive-source','receive-test']);p.add_argument('root',type=Path);p.add_argument('--dino',type=Path);p.add_argument('--port',type=int,default=21997);p.add_argument('--shard',type=int,default=0);p.add_argument('--skip',default='');a=p.parse_args();torch.set_num_threads(1)
    if a.mode.startswith('receive-'):receive(a.root,a.mode=='receive-source')
    else:run(a)
