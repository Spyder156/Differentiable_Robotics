"""Independent HDD validation of the last completed fit and clean continuation receipt."""
import base64,hashlib,json,subprocess,time,sys
from pathlib import Path
from mirror import BASE,REMOTE,write

H=BASE/'intact';S=Path(__file__).parent;D='/tmp/fair_motion_models'


def sha(p):
    h=hashlib.sha256()
    with p.open('rb')as f:
        for block in iter(lambda:f.read(1<<20),b''):h.update(block)
    return h.hexdigest()


def cmd(c,**kw):return subprocess.check_output(REMOTE+[c],**kw)


def main():
    for n in ('release_cache.py','resume_control.py','intact_resume.py','bridge_bank.py'):cmd(f'cat > {D}/{n}',input=(S/n).read_bytes());write(H/'code'/n,(S/n).read_bytes())
    pid=int(cmd("pgrep -f '^python -u intact_fit.py$'"));cmd(f'echo {pid} > {D}/original_owned_pid');assert (H/'hold_ack_at_direct_11_2400').is_file()
    while not(H/'models/direct_11_2400.json').is_file():time.sleep(5)
    old=dict(records={},hashes={},completed=[],original_source=json.loads((H/'source.json').read_text()))
    for relative in ['source.json',*[f'models/{m}_11_{n}.{ext}'for m in ('fixed','direct')for n in(600,2400)for ext in('pt','json')]]:
        p=H/relative;old['hashes'][relative]=sha(p)
        if relative.endswith('.json'):old['records'][relative]=base64.b64encode(p.read_bytes()).decode()
    for m in ('fixed','direct'):
        for n in (600,2400):
            tag=f'{m}_11_{n}';r=json.loads((H/'models'/(tag+'.json')).read_text());assert r['weights']==old['hashes']['models/'+tag+'.pt']
            if n==2400:old['completed'].append(tag)
    first=json.loads((H/'models/fixed_11_600.json').read_text());direct=json.loads((H/'models/direct_11_600.json').read_text());assert first['initial_state_sha256']==direct['initial_state_sha256'];old['seed11_initial']=first['initial_state_sha256'];old['first_aux']=first['training'][0]['aux']
    # Read only the small, unchanged normalization buffers from the already verified full checkpoint.
    import torch
    ck=torch.load(H/'models/fixed_11_2400.pt',map_location='cpu',mmap=True,weights_only=True);old['norm']={n:ck['state'][n].tolist()for n in ('q_mean','q_sd','a_mean','a_sd')};del ck
    packet=json.dumps(old,separators=(',',':')).encode();write(H/'resume_manifest.json',packet);cmd(f'cat > {D}/intact_resume_manifest.json',input=packet)
    out=cmd(f'cd {D} && python resume_control.py {pid}');released=json.loads(out);assert released['retired_consumer_pid']==pid;write(BASE/'pixel_cache_released.json',out)
    cmd(f'cd {D} && (nohup python -u intact_resume.py > intact_resume.log 2>&1 < /dev/null &)')
    for _ in range(100):
        res=subprocess.run(REMOTE+[f'cat {D}/intact_resume_healthy'],capture_output=True)
        if res.returncode==0:break
        time.sleep(3)
    else:raise RuntimeError('See intact_resume.log; the four finished stages are preserved')
    write(H/'resume_verified.json',json.dumps(dict(before_actor='direct_11_2400',after_actor=res.stdout.decode(),manifest=hashlib.sha256(packet).hexdigest(),old_runtime=first['source']['scripts']['intact_fit.py'],new_runtime=sha(S/'intact_resume.py'),release=sha(BASE/'pixel_cache_released.json')),indent=2).encode())
    (BASE/'priority_restart.pending').unlink(missing_ok=True)

if __name__=='__main__':main()
