"""Restart independent source fits after an interrupted HDD stream and preserve its partial evidence."""
import base64
import hashlib
import json
import subprocess
import time

from intact_handoff import D, H, S, cmd, sha
from mirror import BASE, REMOTE, write


def main():
    for name in ('release_cache.py','resume_control.py','intact_stream.py','intact_resume.py','bridge_bank.py'):
        raw = (S / name).read_bytes()
        cmd(f'cat > {D}/{name}', input=raw)
        write(H/'code'/name,raw)
    pid = int(cmd(f'cat {D}/original_owned_pid'))
    state = subprocess.run(REMOTE+[f'test -e /proc/{pid}/cmdline'])
    assert state.returncode == 1
    release_program = '''import json, os
from pathlib import Path
from release_cache import memory, retired_socket, KNOWN
pid=int(Path('original_owned_pid').read_text());assert not Path(f'/proc/{pid}').exists()
for name in ('/tmp/fair_motion_rgb_v1.sock','/tmp/fair_motion_curvature_v1.sock','/tmp/fair_motion_intact_v1.sock'):
    assert retired_socket(name)
    p=Path(name)
    if p.exists(): p.rename(name+'.closed_'+str(pid))
print(json.dumps(dict(retired_consumer_pid=pid,scope='Owner externally terminated during full-state transfer. No live memory modified. Prior RGB owner and compact angular trainer also absent.',source_sha=KNOWN,derived_logical_bytes=171996*2*56*56*3,after=memory())))'''
    released=cmd(f'cd {D} && python -',input=release_program.encode())
    if not (BASE/'pixel_cache_released.json').exists():write(BASE/'pixel_cache_released.json',released)
    partial=H/'models/direct_11_2400.pt.partial';interrupted=H/'interrupted_direct_11_2400.pt.part'
    if partial.exists():partial.rename(interrupted)
    tags=['fixed_11_600','fixed_11_2400','direct_11_600']
    sources=['source.json',*[f'models/{tag}.{k}' for tag in tags for k in ('pt','json')]]
    old=dict(records={},hashes={},completed=['fixed_11_2400'],original_source=json.loads((H/'source.json').read_text()))
    for k in sources:
        old['hashes'][k]=sha(H/k)
        if k.endswith('.json'):old['records'][k]=base64.b64encode((H/k).read_bytes()).decode()
    for tag in tags:
        receipt=json.loads((H/'models'/(tag+'.json')).read_text())
        assert receipt['weights']==old['hashes']['models/'+tag+'.pt']
    first=json.loads((H/'models/fixed_11_600.json').read_text());old['seed11_initial']=first['initial_state_sha256'];old['first_aux']=first['training'][0]['aux']
    import torch
    ck=torch.load(H/'models/fixed_11_2400.pt',map_location='cpu',mmap=True,weights_only=True)
    old['norm']={n:ck['state'][n].tolist()for n in ('q_mean','q_sd','a_mean','a_sd')};del ck
    old['interrupted']={'file':interrupted.name,'bytes':interrupted.stat().st_size,'partial_sha':sha(interrupted),'logged_complete_sha':'58dca2066850113e6b560a328fd1dfbff99ef2c2a42453fa4441403bd8c4051a'}
    packet=json.dumps(old,separators=(',',':')).encode();write(H/'resume_manifest.json',packet);cmd(f'cat > {D}/intact_resume_manifest.json',input=packet)
    (H/'hold_ack_at_direct_11_2400').unlink(missing_ok=True)
    good=0
    while good<2:
        state=json.loads(cmd(f'cd {D} && python -c "import json,release_cache;print(json.dumps(release_cache.memory()))"'))
        reserve=state['limit']-state['usage']+state['inactive_file'];print('Effective headroom',reserve,flush=True)
        good=good+1 if reserve>4_100_000_000 else 0
        if good<2:time.sleep(20)
    assert subprocess.run(REMOTE+[f'test -e {D}/intact_resume_healthy']).returncode==1
    cmd(f'cd {D} && (nohup python -u intact_resume.py > intact_resume.log 2>&1 < /dev/null &)')
    for _ in range(100):
        res=subprocess.run(REMOTE+[f'cat {D}/intact_resume_healthy'],capture_output=True)
        if res.returncode==0:break
        time.sleep(4)
    else:raise RuntimeError('Inspect intact_resume.log for startup validation')
    write(H/'resume_verified.json',json.dumps(dict(replaying_actor='direct_11',original_full_actor_partially_mirrored=True,healthy=res.stdout.decode(),manifest=hashlib.sha256(packet).hexdigest(),stream=sha(S/'intact_stream.py'),release=sha(BASE/'pixel_cache_released.json')),indent=2).encode())
    (BASE/'priority_restart.pending').unlink(missing_ok=True)


if __name__=='__main__':main()
