"""Register and stage matched timing controls; use only issued queues to choose opportunities."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import subprocess
import numpy as np
from study import ROOT,OLD,REMOTE,REAL,HERE,INPUTS,PARENT,SSH,digest,record,command,pack

OUT=ROOT/'jaw_factorial'
ARMS=('normal','both_slow','arm_slow','jaw_slow','hold')
def register():
    out=OUT/'protocol.json'
    parent=json.loads((ROOT/'registration.json').read_text())
    spec=dict(parent=digest(ROOT/'registration.json'),motor=parent['parent'],observer=parent['weights']['turn'],
         dependencies=parent['code'],protocol_source=digest(Path(__file__)),runner=digest(HERE/'factor_native.py'),arms=list(ARMS),
         cohort='Every baseline physical reset previously declared in the parent care fork study (72 source/validation layouts and 56 transfer layouts). No new outcome-based admission. Use ordinary, hash/checksummed same-scene motor commands to determine eligible examples. The same physical start is repeated in the source and target motor tapes only to identify candidate times. Inferences restricted to this enrollment; fresh layouts 21/43 remain held-out from any fit.',
         eligibility='First time t >= 23 at nominal plan age3,4,5 where the original 20-step ACT queue predicts a jaw sign reversal across the previous actual sign and the next four native commands. If no reversal, count in full denominator. For a paired stable control use closest existing t at identical age (tie earlier) with NO reversal over the same four-command interval, at least10 and at most50 controls away. Admit a flip even if no stable control. Selecting the yoke uses the unmodified tape and has no deployment interpretation. Never look at goals, object poses, conditions, enrichment outcomes or current action predictions from other branches to select.',
         treatments='Continuous seven-coordinate proposals from same motor every10 throughout. For four actual controls after t, split progress independently for 6D arm and discrete jaw on same queue: (1,1),(.5,.5),(.5,1),(1,.5),(0,0). Resume +1 from attained phase per channel until the next common plan; hold retains previously applied jaw. Compare sum of native goals against actual paired controls, arm vs jaw main effects and additive interaction, actual post-tick cost and pulse commands. Use per-instruction bootstrap and matched fork consistency. Jaw-only may have no signature on some tapes; report executed action changes and keep all denominators.',
         priority='Secondary diagnosis, post-primary source release. Fixed wave order balanced first 1 layout per split: 4,26,21 then 14,43,27; all enrolled as time permits. Summaries restricted to whole common cases; advertise realized coverage. Original source/validation and held outcome policy claims unchanged.')
    if out.is_file():
        initial=json.loads(out.read_text())
        different={k for k in spec if spec[k]!=initial[k]}
        if different:
            assert different=={'runner','protocol_source'}
            original=OUT/'registered_source'
            assert digest(original/'factor_native.py')==initial['runner']
            assert digest(original/'enrich.py')==initial['protocol_source']
            assert digest(original/'protocol.json')==digest(out)
            record(OUT/'preflight_correction.json',dict(original_protocol=digest(out),original_runner=initial['runner'],
                corrected_runner=spec['runner'],corrected_dispatcher=spec['protocol_source'],scientific_changes=[],
                reason='Native step responses omit max_steps after reset. Cache the identical official horizon from the reset response and use it for the native frame/terminal checks. Detected by reading the existing simulator contract before collecting any factorial outcomes.'),True)
    else:record(out,spec,True)
    return out

def select(c):
    p=ROOT/c['split']/'branches'/(c['scene']+'_uniform_normal.npz');eligible=[]
    # This pass is allowed access only to issued queues and previously applied command signs.
    with np.load(p)as z:
        prev=z['prev'];queue=z['proposal'];launch=z['launch']
    for t in range(23,len(prev)):
        age=t%10
        if 3<=age<=5:
            idx=np.searchsorted(launch,t,side='right')-1
            signs=queue[idx,age:age+4,6];flips=np.flatnonzero(np.diff(np.r_[prev[t,6],signs])!=0)
            eligible.append((t,None if not len(flips)else(int(flips[0]),int(signs[flips[0]]))))
    events=[v for v in eligible if v[1] is not None]
    if not events:return []
    t,info=events[0];stable=[s for s,v in eligible if v is None and s%10==t%10 and 10<=abs(s-t)<=50]
    pairs=[('flip',t)]+([('stable',min(stable,key=lambda s:(abs(s-t),s)))]if stable else [])
    return [dict(id=c['scene']+'_'+tag,scene=c['scene'],tag=tag,suite=c['suite'],task=c['task'],layout=c['layout'],split=c['split'],exposure=c['exposure'],
                 event=s,flip_tick=t,offset=info[0],next_jaw=info[1])for tag,s in pairs]

def enroll():
    register();roster=[c for c in json.loads((ROOT/'roster.json').read_text())if c['stratum']=='uniform']
    priority={k:i for i,k in enumerate([4,26,21,14,43,27])}
    jobs=[];counts=[]
    for c in sorted(roster,key=lambda x:(priority[x['layout']],x['task'],x['suite'])):
        rows=select(c);jobs.extend(rows);counts.append(dict(scene=c['scene'],split=c['split'],eligible=[r['id'] for r in rows]))
    record(OUT/'all_starts.json',counts,True);record(OUT/'enrollment.json',jobs,True)
    record(OUT/'enrollment_lock.json',dict(protocol=digest(OUT/'protocol.json'),runtime=digest(OUT/'preflight_correction.json')if (OUT/'preflight_correction.json').is_file()else digest(OUT/'protocol.json'),all_starts=digest(OUT/'all_starts.json'),enrollment=digest(OUT/'enrollment.json')),True)
    return jobs

def collect(width,port):
    cases=enroll();src={p.name:p.read_bytes()for p in (ROOT/'producer').glob('*.py')};src['factor_native.py']=(HERE/'factor_native.py').read_bytes()
    r=REAL+'/jaw_factorial';command(f'mkdir -p {r} && tar -xf - -C {r}',input=pack(src));out=OUT/'branches';out.mkdir(exist_ok=True)
    weights=json.loads((ROOT/'registration.json').read_text())['weights'];lock=digest(OUT/'enrollment_lock.json')
    while True:
        jobs=[dict(case=c,arm=a) for c in cases for a in ARMS if not(out/(c['id']+'_'+a+'.npz')).exists()][:100]
        if not jobs:break
        cmd=f'cd {r} && export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl LIBERO_CONFIG_PATH=/workspace/sim/cfg BASE_SIM_SERVER={INPUTS}/sim_server.py PYTHONPATH={r}:{INPUTS} && python -u factor_native.py --inputs {INPUTS} --parent {PARENT} --width {width} --port {port}'
        with (OUT/'native.log').open('ab',buffering=0)as logs,subprocess.Popen(SSH+[cmd],stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=logs)as proc:
            proc.stdin.write((json.dumps(dict(jobs=jobs,lock=lock,weights=weights))+'\n').encode())
            for kind in ('direct','turn'):
                p=OLD/'fits'/('true_'+kind+'_11.pt');assert digest(p)==weights[kind]
                proc.stdin.write(struct.pack('>Q',p.stat().st_size));proc.stdin.write(p.read_bytes())
            proc.stdin.flush();pending={'branches/'+j['case']['id']+'_'+j['arm']+'.npz'for j in jobs}
            for line in proc.stdout:
                m=json.loads(line);assert m['name'] in pending and 0<m['size']<30_000_000
                b=proc.stdout.read(m['size']);assert hashlib.sha256(b).hexdigest()==m['sha']
                p=OUT/m['name'];tmp=p.with_suffix('.part');tmp.write_bytes(b);tmp.replace(p)
                with (OUT/'transport.jsonl').open('a')as f:f.write(json.dumps(m)+'\n')
                proc.stdin.write((m['sha']+'\n').encode());proc.stdin.flush();pending.remove(m['name'])
            assert proc.wait()==0 and not pending

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('mode',choices=('register','enroll','collect'));p.add_argument('--width',type=int,default=3);p.add_argument('--port',type=int,default=27940)
    a=p.parse_args()
    if a.mode=='register':register()
    elif a.mode=='enroll':enroll()
    else:collect(a.width,a.port)
