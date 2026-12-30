"""Access only registered source inputs and safe prospective observations before locking all choices."""
import hashlib,io,json,os,struct,subprocess,sys,tarfile,time
from pathlib import Path
import numpy as np
from mirror import BASE,REMOTE,write

HERE=Path(__file__).parent.resolve();REPO=HERE.parents[1];ROOT=BASE/'curvature_credit';CREDIT=BASE/'credit';REMOTE_DIR='/tmp/fair_motion_angle_return'


def sha(path):
    h=hashlib.sha256()
    with path.open('rb')as f:
        for v in iter(lambda:f.read(1<<20),b''):h.update(v)
    return h.hexdigest()


def seal(path,value):
    raw=(json.dumps(value,sort_keys=True,allow_nan=False,indent=2)+'\n').encode()
    if path.exists():assert path.read_bytes()==raw
    else:write(path,raw)


def pack(files):
    buf=io.BytesIO()
    with tarfile.open(fileobj=buf,mode='w')as t:
        for n,v in sorted(files.items()):
            entry=tarfile.TarInfo(n);entry.size=len(v);t.addfile(entry,io.BytesIO(v))
    return buf.getvalue()


def source_code():
    files={n+'.py':(HERE/(n+'.py')).read_bytes()for n in ('angle_return','curvature','model')}
    files['prior_actor.py']=(REPO/'sim/matched_dual_actor/model.py').read_bytes();files['pixel_model.py']=files['model.py']
    for n in ('calibrate','learning'):files[n+'.py']=(REPO/'sim/fair_motion_credit'/(n+'.py')).read_bytes()
    return files


def run(stage,files,dest,allowed):
    dest.mkdir(exist_ok=True,parents=True)
    with (ROOT/(stage+'.log')).open('ab',buffering=0)as log,subprocess.Popen(REMOTE+[f'cd {REMOTE_DIR} && OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -u angle_return.py {stage}'],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=log)as job:
        packet=pack(files);job.stdin.write(struct.pack('>Q',len(packet)));job.stdin.write(packet);job.stdin.flush();del packet
        produced=set()
        while line:=job.stdout.readline():
            meta=json.loads(line);n=meta['name'];assert n in allowed and 0<meta['size']<100_000_000
            blob=job.stdout.read(meta['size']);d=hashlib.sha256(blob).hexdigest();assert d==meta['sha'];write(dest/n,blob);produced.add(n)
            job.stdin.write((d+'\n').encode());job.stdin.flush()
        assert job.wait()==0 and produced==set(allowed),(stage,produced)


def wait(p):
    while not p.is_file():time.sleep(12)


def main():
    ROOT.mkdir(parents=True,exist_ok=True);code=source_code();snap=ROOT/'source';snap.mkdir(exist_ok=True)
    if (ROOT/'registration.json').exists():
        original=json.loads((ROOT/'registration.json').read_text());code={k:(snap/k).read_bytes()for k in original['code']}
        assert all(hashlib.sha256(v).hexdigest()==original['code'][k]for k,v in code.items())
    else:
        for k,v in code.items():write(snap/k,v)
    write(ROOT/'protocol.json',(HERE/'curvature_credit.json').read_bytes());seal(ROOT/'registration.json',dict(protocol=sha(ROOT/'protocol.json'),code={k:sha(snap/k)for k in code}))
    subprocess.run(REMOTE+[f'mkdir -p {REMOTE_DIR} && tar -xf - -C {REMOTE_DIR}'],input=pack(code),check=True)
    release=CREDIT/'source/release';wait(release/'verified.json');receipt=json.loads((release/'verified.json').read_text());assert receipt['configured']==receipt['pairs']==270
    for k,v in receipt['files'].items():assert sha(release/k)==v
    parent=BASE/'models/fixed_11_2400.pt';assert sha(parent)=='95456e2596ddff6dd1fd8a130c326ce19eda3d6eaf9ac61a4ceed5982a3a90cc'
    tags=('angle_11','angle_22','angle_33','intact');weights_dir=ROOT/'models';source_files={k:(release/k).read_bytes()for k in ('sensor.npz','rewards.npz')};source_files['fixed.pt']=parent.read_bytes()
    for r in json.loads((release/'rate_tapes.json').read_text()):
        path=CREDIT/r['file'];assert sha(path)==r['sha256']
        with np.load(path)as z:
            assert str(z['suite'])!='10' and int(z['layout'])==7
            stream=io.BytesIO();np.savez_compressed(stream,id=z['case'],front=z['tape_front'],wrist=z['tape_wrist'],q=z['q'][:-1],prev=z['prev'],language=z['tape_language']);source_files['rates/'+r['id']+'.npz']=stream.getvalue()
    assert len(source_files)==33
    seal(ROOT/'source_lock.json',dict(source=sha(release/'verified.json'),registration=sha(ROOT/'registration.json'),files={k:hashlib.sha256(v).hexdigest()for k,v in source_files.items()}))
    if not (ROOT/'model_lock.json').exists():
        # The independent native-credit experiment owns the first source fitting slot.
        wait(CREDIT/'models/weights_lock.json')
        run('fit',source_files,weights_dir,[n+suffix for n in tags for suffix in ('.pt','.json')]);seal(ROOT/'model_lock.json',dict(source=sha(ROOT/'source_lock.json'),weights={n:sha(weights_dir/(n+'.pt'))for n in tags},fit={n:sha(weights_dir/(n+'.json'))for n in tags}))
    del source_files
    observed=CREDIT/'heldout/observed';wait(observed/'verified.json');target=ROOT/'heldout';choices=target/'decision_lock.json'
    if choices.exists():return
    sensor=observed/'sensor.npz';assert sensor.exists();files={'sensor.npz':sensor.read_bytes(),'fixed.pt':parent.read_bytes()}
    with np.load(sensor)as z:
        assert 'reward' not in z and 'goals'not in z
        safe=set(('id','front','wrist','sensor_q','sensor_prev','language','held','age'));assert safe.issubset(z.files)
        # Strip all fields except the measured past, active plan, language and case identifier.
        buf=io.BytesIO();np.savez_compressed(buf,**{k:z[k]for k in sorted(safe)});files['sensor.npz']=buf.getvalue();ids=z['id'].tolist()
    for tag in tags:files[tag+'.pt']=(weights_dir/(tag+'.pt')).read_bytes()
    run('score',files,target,['decisions.json']);rows=json.loads((target/'decisions.json').read_text())['rows'];assert [r['id']for r in rows]==ids
    seal(choices,dict(decisions_sha256=sha(target/'decisions.json'),model_lock=sha(ROOT/'model_lock.json'),observation_receipt=sha(observed/'verified.json'),safe_sensor_sha=sha(sensor),cases=len(ids),ids=ids,methods=[*tags,'angle_mean']))

if __name__=='__main__':main()
