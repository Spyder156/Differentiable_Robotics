"""Preserve the interrupted source record, then continue only on verified pixel-equivalent input."""
import base64,hashlib,json,subprocess,time
from pathlib import Path
from mirror import BASE,REMOTE,write

H=BASE/'curvature';S=Path(__file__).parent;D='/tmp/fair_motion_models'


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    for n in ('compressed_bank.py','curvature_resume.py','curvature_resume_store.py','bridge_bank.py','resume_control.py','release_cache.py'):
        b=(S/n).read_bytes();write(H/'code'/n,b);subprocess.run(REMOTE+[f'cat > {D}/{n}'],input=b,check=True)
    while not (BASE/'intact/resume_verified.json').exists():time.sleep(6)
    # Only independently complete source actors may be skipped. All other modes replay the exact seeded draws and optimizer schedule.
    old=dict(hashes={'source.json':sha(H/'source.json')},records={'source.json':base64.b64encode((H/'source.json').read_bytes()).decode()},completed=[],original_source=json.loads((H/'source.json').read_text()))
    for p in sorted((H/'models').glob('*.json')):
        if p.name.startswith('family'):continue
        ck=p.with_suffix('.pt');r=json.loads(p.read_text());assert sha(ck)==r['weights'];k='models/'+p.name;old['hashes'][k]=sha(p);old['records'][k]=base64.b64encode(p.read_bytes()).decode();old['hashes']['models/'+ck.name]=r['weights']
        if r['steps']==9600:old['completed'].append(ck.stem)
    unsigned=[]
    for p in sorted((H/'models').glob('*.pt')):
        if p.with_suffix('.json').exists():continue
        assert not (H/'models'/('family_'+p.stem.split('_')[-2]+'_'+p.stem.split('_')[-1]+'.json')).exists()
        dest=H/'aborted_before_receipt'/p.name;dest.parent.mkdir(exist_ok=True);unsigned.append(dict(name=p.name,digest=sha(p)));p.rename(dest)
    subprocess.run(['systemctl','--user','restart','fair-motion-curvature-mirror'],check=True)
    old['unsealed_before_interruption']=unsigned;b=json.dumps(old,separators=(',',':')).encode();write(H/'source_resume_manifest.json',b);subprocess.run(REMOTE+[f'cat > {D}/curvature_resume_manifest.json'],input=b,check=True)
    # Wait for actually released memory before building the smaller bank; priority learning has no dependency on its own optical audit.
    from optional import optional_lane
    with optional_lane():
        subprocess.run(REMOTE+[f'cd {D} && mkfifo -m 600 curvature_prior_fifo && (nohup python -u curvature_resume.py > curvature_resume.log 2>&1 < curvature_prior_fifo &)'],check=True)
        with subprocess.Popen(REMOTE+[f'cd {D} && cat > curvature_prior_fifo'],stdin=subprocess.PIPE)as stream:
            for k in sorted(x for x in old['hashes']if x.endswith('.pt')):
                raw=(H/k).read_bytes();stream.stdin.write(len(raw).to_bytes(8,'little'));stream.stdin.write(raw)
            stream.stdin.close();assert stream.wait()==0
        subprocess.run(REMOTE+[f'cd {D} && python -c "import os,stat; p=\"curvature_prior_fifo\";assert stat.S_ISFIFO(os.stat(p).st_mode);os.unlink(p)"'],check=False)
        for _ in range(120):
            test=subprocess.run(REMOTE+[f"cd {D} && python -c \"import json,storage;storage.SOCKET='/tmp/fair_motion_curvature_v1.sock';assert 'compressed_source.json' in json.loads(storage.get('list'))\""],capture_output=True)
            if not test.returncode:break
            time.sleep(4)
        else:raise RuntimeError('See curvature_resume.log')

if __name__=='__main__':main()
