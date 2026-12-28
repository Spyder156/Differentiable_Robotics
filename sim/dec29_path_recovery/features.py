"""Pack fixed camera/state paths without reading any held-out branch reward."""
import argparse,hashlib,io,json,os,struct,subprocess,sys,time
from pathlib import Path
import numpy as np
from protocol import sha,write

def project(z,mat):
    z=z.astype('float32');cls=(z[:,:256]-mat['mu2'])@mat['basis2']
    patches=(z[:,256:].reshape(len(z),16,128)-mat['mu3'])@mat['basis3']
    return np.concatenate([cls[:,None],patches],1).reshape(len(z),544).astype('float16')

def merge(parts):
    return np.concatenate([parts[0],parts[1][-2:],parts[2][-2:],parts[3][-3:]])

def pack_known(hdd):
    out=hdd/'dec29_path_recovery';base=hdd/'grasp_branch';proj=hdd/'dec28_straight/runtime/projections.npz'
    with np.load(proj) as f:mat={k:f[k] for k in f}
    sums={}
    for name,directory,groups in [('train',base/'stopping',range(30)),('calibration',base/'timing',range(30,38)),('historical',base/'timing',range(38,50))]:
        target=out/(name+'.npz')
        if target.is_file():sums[name]=sha(target);continue
        paths=[];ids=[];gg=[];returns=[]
        for group in groups:
            for rep in range(8):
                ident=f'f{group:03d}_s{rep:02d}';split=[]
                for t in (1,3,5,8):
                    basename=ident+f'_t{t:02d}.npz'
                    with np.load(directory/'features'/basename) as f:zz=project(f['inertia'],mat)
                    with np.load(directory/'prefixes'/basename) as f:qq=f['proprio'];uu=f['prev_action']
                    split.append(np.column_stack([zz,qq,uu]).astype('float16'))
                cloud=merge(split);assert cloud.shape==(39,559)
                for edge,seg in zip((31,33,35,38),split):assert np.array_equal(cloud[edge-31:edge+1,544:],seg[:,544:])
                ids.append(ident);gg.append(group);paths.append(cloud)
                if name=='train':returns.append(json.loads((directory/'train_rewards'/(ident+'.json')).read_text())['rewards'])
        args=dict(x=np.stack(paths),ids=ids,groups=gg)
        if name=='train':args['r']=np.array(returns,dtype='uint8')
        with target.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**args)
        target.with_suffix('.part').replace(target);sums[name]=sha(target)
    write(out/'known_features.json',dict(files=sums,pca=sha(proj),columns='544 original v1c projected coordinates, 8 measured robot state, 7 most recently applied commands. Native tick per observation; no lift phase, time tag or decision label.'))

def send(f,data):
    f.write(struct.pack('!Q',len(data)));f.write(data);f.flush()
def recv(f):
    head=f.read(8)
    if not head:return None
    n=struct.unpack('!Q',head)[0]
    if n>30000000:raise ValueError('Invalid feature packet header')
    v=f.read(n)
    if len(v)!=n:raise EOFError
    return v
def worker():
    channel=os.fdopen(os.dup(1),'wb');os.dup2(2,1);sys.stdout=sys.stderr
    sys.path.insert(0,'/workspace/aktok/grasp_branch/code')
    import torch
    from grasp_branch_features import BranchFeatures
    torch.set_num_threads(2);enc=BranchFeatures(('inertia',));proj=Path('/dev/shm/dec27_repr/projections.npz')
    with np.load(proj) as f:mat={k:f[k] for k in f}
    send(channel,json.dumps(dict(pca=sha(proj),v1c=sha('/workspace/aktok/encoder_v1c/encoder_v1c_step6000.pt'),dtype='BF16 compute then FP16 raw and projected archive',gpu=torch.cuda.get_device_name())).encode())
    while blob:=recv(sys.stdin.buffer):
        with np.load(io.BytesIO(blob)) as f:images=f['rgb']
        z=project(enc(images[:32])['inertia'],mat)
        if len(images)>32:z=np.concatenate([z,project(enc(images[-32:])['inertia'],mat)[-(len(images)-32):]])
        buf=io.BytesIO();np.save(buf,z);send(channel,buf.getvalue())
def fresh(hdd):
    out=hdd/'dec29_path_recovery';target=out/'fresh_features';target.mkdir(exist_ok=True);spec=json.loads((out/'protocol.json').read_text())
    py=Path(__file__).resolve();node=['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','-o','ServerAliveInterval=15','-o','ServerAliveCountMax=2','-i',str(Path.home()/'.runpod/ssh/runpodctl-ssh-key'),'-p','28201','root@213.173.110.156'];r='/dev/shm/dec29_path_recovery'
    for f in [py,py.with_name('protocol.py')]:
        with f.open('rb') as fin:subprocess.run(node+[f'cat > {r}/{f.name}'],stdin=fin,check=True)
    with (out/'camera.log').open('a') as log:
        proc=subprocess.Popen(node+[f'cd {r} && env OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 USE_HUB_KERNELS=0 python -u features.py worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)
        try:
            information=json.loads(recv(proc.stdout));assert information['pca']==sha(hdd/'dec28_straight/runtime/projections.npz')
            def encode(im):
                b=io.BytesIO();np.savez_compressed(b,rgb=im);send(proc.stdin,b.getvalue());return np.load(io.BytesIO(recv(proc.stdout)))
            old=hdd/'grasp_branch/stopping';base='f000_s00_t01.npz'
            with np.load(old/'prefixes'/base) as f:z=encode(f['rgb'])
            with np.load(old/'features'/base) as f,np.load(hdd/'dec28_straight/runtime/projections.npz') as m:reference=project(f['inertia'],m)
            drift=float(np.linalg.norm(z.astype(float)-reference)/np.linalg.norm(reference.astype(float)));assert drift<.01,drift
            write(out/'camera.json',{**information,'source_reencode_relative_rms':drift})
            for c in spec['cases']:
                file=c['key']+'.npz';dest=target/file
                if dest.is_file():continue
                p=out/'observations'/file
                while not p.is_file():time.sleep(3)
                with np.load(p) as f:path=np.column_stack([encode(f['rgb']),f['q'],f['prev']]).astype('float16');hashes=f['native_hashes']
                assert path.shape==(39,559)
                with dest.with_suffix('.part').open('wb') as f:np.savez_compressed(f,x=path,native_hashes=hashes)
                dest.with_suffix('.part').replace(dest)
            all_x=[np.load(target/(c['key']+'.npz'))['x'] for c in spec['cases']]
            with (out/'fresh.part').open('wb') as f:np.savez_compressed(f,x=np.stack(all_x),ids=[c['key'] for c in spec['cases']],groups=[c['group'] for c in spec['cases']])
            (out/'fresh.part').replace(out/'fresh.npz');write(out/'fresh_feature_lock.json',dict(features=sha(out/'fresh.npz'),source=sha(py),camera=information))
        finally:
            proc.stdin.close();proc.wait(timeout=30)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=['known','worker','fresh']);p.add_argument('hdd',nargs='?',type=Path);a=p.parse_args()
    if a.mode=='known':pack_known(a.hdd)
    if a.mode=='worker':worker()
    if a.mode=='fresh':fresh(a.hdd)

