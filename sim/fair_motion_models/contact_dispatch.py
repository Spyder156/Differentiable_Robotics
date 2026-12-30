"""Stream small camera packets to the original worker and archive every receipt on HDD."""
import gc,hashlib,io,json,subprocess,time
from pathlib import Path
import numpy as np
from mirror import BASE,REMOTE,write

H=BASE/'contact';S=Path(__file__).parent.resolve();REMOTE_DIR='/tmp/fair_motion_models'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for v in iter(lambda:f.read(1<<20),b''):h.update(v)
    return h.hexdigest()


def archive(**fields):
    buf=io.BytesIO();np.savez_compressed(buf,**fields);return buf.getvalue()


def seal(p,obj):
    raw=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();
    if p.exists():assert p.read_bytes()==raw
    else:write(p,raw)


def send(proc,blob):proc.stdin.write(len(blob).to_bytes(8,'little'));proc.stdin.write(blob);proc.stdin.flush()


def recv(proc,name):
    line=proc.stdout.readline()
    if not line:raise RuntimeError(f'Worker stopped before {name}')
    h=json.loads(line);assert h['name']==name and h['bytes']<50_000_000;v=proc.stdout.read(h['bytes']);d=hashlib.sha256(v).hexdigest();assert d==h['sha'];proc.stdin.write((d+'\n').encode());proc.stdin.flush();return v


def packetize():
    folder=H/'packets';folder.mkdir(exist_ok=True)
    if (folder/'verified.json').exists():return json.loads((folder/'verified.json').read_text())
    with np.load(H/'sensor.npz')as z:pixels=z['pixels'];index=z['index'];split=z['split'];write(folder/'lookup.npz',archive(index=index,q=z['q'],id=z['id'],split=split))
    ids=np.unique(index[split=='train']);refs=np.asarray(sorted(ids,key=lambda j:hashlib.sha256(('contact-pca-v1/'+str(j)).encode()).hexdigest())[:1024]);chunks=[]
    for label,ii,sz in [('pca',refs,256),('images',np.arange(len(pixels)),256)]:
        for n,start in enumerate(range(0,len(ii),sz)):
            p=folder/f'{label}_{n:04d}.npz';write(p,archive(pixels=pixels[ii[start:start+sz]]));chunks.append((p.name,sha(p)))
    info=dict(source=sha(H/'source_lock.json'),unique_frames=len(pixels),pca_source_image_ids=refs.tolist(),lookup=sha(folder/'lookup.npz'),chunks=chunks);seal(folder/'verified.json',info);return info


def reserve():
    # Read cgroup-v1 active reserve, keeping three GB for the concurrent native engines.
    cmd="python -c \"from pathlib import Path as P; p=P('/sys/fs/cgroup/memory');stat=dict(v.split()for v in (p/'memory.stat').read_text().splitlines());print(int((p/'memory.limit_in_bytes').read_text())-int((p/'memory.usage_in_bytes').read_text())+int(stat['inactive_file']))\""
    while True:
        try:available=int(subprocess.check_output(REMOTE+[cmd]).strip())
        except (subprocess.CalledProcessError,ValueError):available=0
        if available>4_100_000_000:return
        print('Waiting for protected original-worker reserve',available,flush=True);time.sleep(35)


def extract(name,kind,weight,info):
    target=H/'encoders'/name;target.mkdir(exist_ok=True,parents=True);feature=target/'features.npz';folder=H/'packets';pch=[k for k,d in info['chunks']if k.startswith('pca')];ims=[k for k,d in info['chunks']if k.startswith('images')]
    if not feature.exists():
        reserve();data_x=[];data_j=[]
        with (target/'extract.log').open('ab',buffering=0)as log,subprocess.Popen(REMOTE+[f'cd {REMOTE_DIR} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u contact_extract.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as proc:
            send(proc,json.dumps(dict(kind=kind,pca_chunks=len(pch),chunks=len(ims))).encode());
            if weight is not None:send(proc,weight.read_bytes())
            if kind.startswith('released_'):
                for n in pch:send(proc,(folder/n).read_bytes())
            write(target/'pca.json',recv(proc,'pca.json'))
            for j,n in enumerate(ims):
                send(proc,(folder/n).read_bytes());b=recv(proc,f'{j:04d}.npz')
                with np.load(io.BytesIO(b))as a:data_x.append(a['features']);data_j.append(a['jitter'])
            assert proc.wait()==0
        with np.load(folder/'lookup.npz')as f:ix=f['index'];write(feature,archive(features=np.concatenate(data_x)[ix],jitter=np.concatenate(data_j)[ix],id=f['id']))
        del data_x,data_j;gc.collect()
    return target


def score(target):
    if (target/'complete.json').exists():return
    with np.load(H/'packets/lookup.npz')as q,np.load(target/'features.npz')as z,np.load(H/'labels.npz')as y:
        assert np.array_equal(y['id'],z['id'])and np.array_equal(q['id'],z['id']);v=archive(features=z['features'],jitter=z['jitter'],q=q['q'],**{k:y[k]for k in ('id','split','group','mode','task_name','hold')})
    reserve()
    with (target/'extract.log').open('ab',buffering=0)as log,subprocess.Popen(REMOTE+[f'cd {REMOTE_DIR} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u contact_score.py'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as proc:
        send(proc,v);write(target/'scores.json',recv(proc,'scores.json'));write(target/'utility.npz',recv(proc,'utility.npz'));assert proc.wait()==0
    seal(target/'complete.json',dict(features=sha(target/'features.npz'),scores=sha(target/'scores.json'),utility=sha(target/'utility.npz'),source=sha(H/'source_lock.json'),method=sha(target/'method.json')))


def main():
    while not(H/'source_lock.json').exists():time.sleep(10)
    info=packetize();code={}
    for n in ('contact_extract.py','contact_score.py'):
        src=S/n;code[n]=sha(src);subprocess.run(REMOTE+[f'cat > {REMOTE_DIR}/{n}'],input=src.read_bytes(),check=True)
    while not(BASE/'archive_verified.json').exists():time.sleep(15)
    # The primary and historical baselines are declared before any physical score is computed.
    models=[('released_dino','released_dino',None),('released_v1c','released_v1c',None),('initial_compact','initial_compact',None)]
    for m in ('fixed','direct','turn','conventional'):models.append((m+'_11_9600','compact',BASE/'models'/f'{m}_11_9600.pt'))
    for m in ('fixed','direct','turn'):models.append(('intact_'+m+'_11_2400','intact',BASE/'intact/models'/f'{m}_11_2400.pt'))
    refs={name:None if p is None else str(p.relative_to(BASE)) for name,_,p in models};seal(H/'camera_list.json',dict(models=refs,protocol=sha(H/'protocol.json'),code=code))
    for name,kind,path in models:
        while path is not None and not path.exists():time.sleep(20)
        dest=H/'encoders'/name;dest.mkdir(exist_ok=True,parents=True);seal(dest/'method.json',dict(type=kind,weight=None if path is None else sha(path),plans=sha(H/'camera_list.json'),subject='raw pixels at three observed times only'))
        score(extract(name,kind,path,info))
    seal(H/'complete.json',{n:sha(H/'encoders'/n/'complete.json')for n,k,p in models})

if __name__=='__main__':main()
