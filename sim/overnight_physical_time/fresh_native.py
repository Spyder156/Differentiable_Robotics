"""Replicate the training-versus-timing contrast on hash-selected fresh simulator layouts."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
import json,os,sys,time
import numpy as np
import torch
from paths import PhysicalActor
from native import Camera,observe_trial,atomic_json
from native_joint import store
from native_time import TimedControl
from protocol_time import sha
ARMS=(('fixed_trained_fixed','physical_fixed','fixed'),('turn_trained_fixed','physical_turn','fixed'),('turn_trained_online','physical_turn','dynamic'))

def register(base):
    r=base/'fresh_replication';roster=json.loads((r/'roster.json').read_text());assert sha(r/'prior_exposure.jsonl')==roster['prior_exposure_sha256']
    cases=roster['cases'];assert len(cases)==40 and len({(c['suite'],c['task']) for c in cases})==40 and all(c['init'] not in (18,36) for c in cases)
    for folder in ('native','logs','locks'):(r/folder).mkdir(exist_ok=True)
    d=dict(decision='Independent replication recommended after the original 80-start 3-seed training-schedule contrast was observed. Existing fitted weights, source calibration and online geometry all frozen. One newly hashed native initialization for each of 40 instructions, all 3 seeds. Fixed-trained and geometric-trained motors at the identical six-control cadence and the identical geometric-trained motor deployed with live geometric cuts. Goal is primary; named three-sample 25-mm grasp-and-lift secondary. Include all starts, report conditional paired contrasts, strict full-state and common-action-prefix sensitivities, both familiar and withheld (LIBERO-10), and exposure status. Physical models are never fitted or selected on these starts.',
           prior_signal={'turn_online':111,'turn_fixed':107,'fixed_fixed':89,'n':240},cases=cases,seeds=[11,22,33],arms=ARMS,native_rows=360,roster=sha(r/'roster.json'),prior_exposure=sha(r/'prior_exposure.jsonl'),cohort_zero_known_prior=roster['prior_zero_count'],parent_protocol=sha(base/'protocol.json'),runtime={k:sha(base/'code'/k) for k in ('fresh_native.py','native_time.py','paths.py')},native_camera=sha(base/'actor/native.py'),native_cadence='same sensor encoder and two action-sequence calls per complete 12 controls, native 20Hz. Matched physical device and script across all three arms, with the same benchmark starts for each fit seed.')
    p=r/'protocol.json'
    if p.is_file():assert json.loads(p.read_text())==json.loads(json.dumps(d))
    else:atomic_json(p,d)
    for seed in d['seeds']:
        for label,mode,rule in ARMS:
            pt=base/'models'/f'{mode}_{seed}.pt';source=base/'locks'/f'{mode}_{seed}.json';s=json.loads(source.read_text());assert sha(pt)==s['weight']
            q=dict(label=label,seed=seed,mode=mode,rule=rule,weight=s['weight'],training_receipt=sha(source),protocol=sha(p))
            lk=r/'locks'/f'{label}_{seed}.json'
            if lk.exists():assert json.loads(lk.read_text())==q
            else:atomic_json(lk,q)
    (r/'locked').touch()

@torch.inference_mode()
def execute(base,lane):
    from sim_client import Sim
    torch.set_num_threads(2);root=base/'fresh_replication';spec=json.loads((root/'protocol.json').read_text());width=8
    assert all(sha(base/'code'/k)==v for k,v in spec['runtime'].items()) and (root/'locked').exists()
    camera=Camera(base/'inputs',Path(os.environ['INERTIA_V1C']));pool=ThreadPoolExecutor(width)
    env=list(pool.map(lambda i:Sim(port=25900+lane*12+i,server=str(base/'inputs/server.py'),log=str(root/'logs'/f'sim_{lane}_{i}.log')),range(width)))
    try:
        for seed in spec['seeds']:
            for label,mode,rule in ARMS:
                tag=f'{label}_{seed}';folder=root/'native'/tag;folder.mkdir(exist_ok=True)
                lk=root/'locks'/(tag+'.json');meta=json.loads(lk.read_text());pt=base/'models'/f'{mode}_{seed}.pt';assert sha(pt)==meta['weight'] and meta['protocol']==sha(root/'protocol.json')
                ck=torch.load(pt,map_location='cpu',weights_only=True);actor=PhysicalActor(mode).cuda().eval();actor.load_state_dict(ck['state'])
                jobs=[(c,folder/f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}.npz") for c in spec['cases'][lane::2]];jobs=[j for j in jobs if not j[1].is_file()]
                for i in range(0,len(jobs),width):
                    bb=jobs[i:i+width];obs=list(pool.map(lambda v:v[0].fresh_reset(v[1]['suite'],v[1]['task'],v[1]['init']),zip(env,[j[0] for j in bb])));sessions={}
                    for j,((c,_),o) in enumerate(zip(bb,obs)):
                        gate=partial(TimedControl,case=c,rule=rule,source_duration=ck['selected']['duration_weights'])
                        sessions[j]=observe_trial(env[j],camera,actor,base,tag,c,o,sha(lk),controller=gate,weight_hash=meta['weight'])
                    images={j:next(g) for j,g in sessions.items()}
                    while images:
                        ids=list(images);z=camera.encode([images[j] for j in ids]);a=[sessions[j].send(v) for j,v in zip(ids,z)]
                        obs=list(pool.map(lambda pair:env[pair[0]].step(pair[1]),zip(ids,a)))
                        for j,o in zip(ids,obs):
                            try:images[j]=sessions[j].send(o)
                            except StopIteration as finished:
                                v=finished.value;cut=np.asarray(v['launch']);n=v['steps'];ix=np.searchsorted(cut,np.arange(n),side='right')-1
                                assert np.array_equal(v['a'],np.asarray(v['proposal'])[ix,np.arange(n)-cut[ix]]) and all(((cut>=t)&(cut<t+12)).sum()==2 for t in range(0,n-11,12))
                                if rule=='fixed':assert np.array_equal(cut,np.arange(0,n,6))
                                v.pop('z');v.pop('memory');store(bb[j][1],v);del images[j]
                    print(tag,lane,i+len(bb),len(jobs),flush=True)
    finally:list(pool.map(lambda e:e.close(),env));pool.shutdown()
    (root/f'lane_{lane}.complete').touch()
if __name__=='__main__':
    r=Path(sys.argv[1])
    if sys.argv[2]=='register':register(r)
    else:execute(r,int(sys.argv[2]))
