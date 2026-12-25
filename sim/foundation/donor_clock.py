"""Replay a different start's complete learned timing patterns on the same instruction."""
import argparse
from collections import defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from math import comb
from multiprocessing.connection import Client
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def atomic(path, value):
    tmp=path.with_suffix(path.suffix+'.part')
    tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def stem(spec):
    return f'{spec[0]}_t{spec[1]:02}_i{spec[2]:02}'


def freeze(root, out):
    out.mkdir(parents=True,exist_ok=True)
    if (out/'protocol.json').exists():
        raise ValueError('An immutable donated-clock registration already exists')
    proto=json.loads((root/'protocol.json').read_text())
    panel={tuple(s):i for i,w in enumerate(proto['waves'],1) for s in w}
    entries=[];first_plans={};n_patterns=0
    for spec,idx in panel.items():
        suite,task,init=spec
        donor=next(k for k in panel if k[:2]==spec[:2] and k[2]!=init)
        path=root/'native'/f'wave{panel[donor]}'/'geometry'/(stem(donor)+'.json')
        trajectory=json.loads(path.read_text())
        cuts=trajectory['cut_steps'];patterns=[]
        for left in range(0,trajectory['steps']-31,32):
            phases=[t-left for t in cuts if left<=t<left+32]
            lengths=np.diff([*phases,32])
            if len(phases)!=4 or phases[0]!=0 or min(lengths)<5 or max(lengths)>10:
                raise ValueError('Invalid original complete donor block')
            patterns.append(phases)
        if not patterns:raise ValueError('No complete source cycle')
        other=root/'native'/f'wave{idx}'/'fixed8'/(stem(spec)+'.json')
        reference=json.loads(other.read_text())
        with np.load(other.with_suffix('.npz')) as d:
            first_plans[stem(spec)]=d['plans'][0]
        entries.append(dict(spec=list(spec),wave=idx,donor=list(donor),donor_sha256=digest(path),
                            complete_blocks=patterns,native=reference['initial_sim_sha256'],
                            cameras=reference['initial_camera_proprio_sha256']))
        n_patterns+=len(patterns)
    if len(entries)!=32:raise ValueError('Expected the complete 32-start panel')
    np.savez_compressed(out/'initial_proposals.npz',**first_plans)
    atomic(out/'schedules.json',entries)
    proto=dict(utc=datetime.now(timezone.utc).isoformat(),name='Other-initialization, same-instruction geometry rhythm',
        status='Follow-up specified after the full online result. No donated-clock native outcome observed before registration.',
        endpoint='Native goal success online geometry minus donated timing on the exact same 32 starts. Fixed eight is a secondary reference, all 4/32. Report separate long and familiar instruction groups.',
        design='For each task replay only complete 32-control blocks from the geometry trajectory at the other official test initialization, in original order. Rotate through this finite donor sequence. Ignore the incomplete donor tail. Current target observations enter only the motor at a scheduled query.',
        selection='First of three byte-verified GPU hosts released by prior registered science. Prefer original C for simultaneous eligibility. Must match reset signatures and full first official plan on every target state.',
        sources=dict(primary_protocol=digest(root/'protocol.json'),driver=digest(Path(__file__)),
                     native=digest(root/'code/native.py'),worker=digest(root/'code/openpi_worker.py'),
                     native_server=digest(root/'code/sim_server.py'),native_client=digest(root/'code/sim_client.py')),
        schedules_sha256=digest(out/'schedules.json'),proposals_sha256=digest(out/'initial_proposals.npz'),
        source_patterns_across_targets=n_patterns,case_count=len(entries))
    atomic(out/'protocol.json',proto)


class DonatedClock:
    def __init__(self,patterns):
        self.patterns=patterns

    def tick(self,t,previous,score):
        return t%32 in self.patterns[(t//32)%len(self.patterns)]


def validate(path,record,proposal,planhash):
    r=json.loads(path.read_text())
    if r['lock_sha256']!=planhash:raise ValueError('Changed donated clock registration')
    if r['initial_sim_sha256']!=record['native'] or r['initial_camera_proprio_sha256']!=record['cameras']:
        raise ValueError('Target physical start or cameras changed')
    schedule=DonatedClock(record['complete_blocks'])
    cuts=[t for t in range(r['steps']) if schedule.tick(t,None,None)]
    if r['cut_steps']!=cuts:raise ValueError('Recorded launch changed from the frozen donor sequence')
    with np.load(path.with_suffix('.npz')) as data:
        if not np.array_equal(proposal,data['plans'][0]):raise ValueError('First official foundation proposal differs')
        for j,t in enumerate(cuts):
            stop=cuts[j+1] if j+1<len(cuts) else r['steps']
            if not np.array_equal(data['action'][t:stop],data['plans'][j,:stop-t]):raise ValueError('Fake token execution')
    return r


def run(root,out,socket,port,device):
    sys.path.insert(0,str(root/'code'))
    import native
    from sim_client import Sim
    plan=json.loads((out/'protocol.json').read_text())
    fingerprint=digest(out/'protocol.json')
    for key,p in {'driver':Path(__file__),'native':root/'code/native.py','worker':root/'code/openpi_worker.py',
                  'native_server':root/'code/sim_server.py','native_client':root/'code/sim_client.py'}.items():
        if digest(p)!=plan['sources'][key]:raise ValueError('Changed registered engine '+key)
    if digest(out/'schedules.json')!=plan['schedules_sha256'] or digest(out/'initial_proposals.npz')!=plan['proposals_sha256']:
        raise ValueError('Changed intervention')
    if device!='c' and not json.loads((root/'cross_device_ready.json').read_text())['exact']:
        raise ValueError('Candidate lacks prior native hardware parity')
    todo=json.loads((out/'schedules.json').read_text())
    sim=Sim(port=port,server=str(root/'code/sim_server.py'),log=str(out/'native_sim.log'))
    try:
        with np.load(out/'initial_proposals.npz') as proposals,Client(socket,family='AF_UNIX') as conn:
            for row in todo:
                spec=tuple(row['spec']);name=stem(spec)
                dest=out/'native'/f"wave{row['wave']}"
                receipt=dest/'donor_geometry'/(name+'.json')
                if not receipt.exists():
                    obs=sim.fresh_reset(*spec);sig=native.reset_signature(sim,obs)
                    if sig!=(row['native'],row['cameras']):raise ValueError(f'Unmatched reset {name}: {sig}')
                    with patch.object(native,'Clock',lambda *_:DonatedClock(row['complete_blocks'])):
                        native.execute(spec,'donor_geometry',sim,obs,sig,conn,None,{},dest,fingerprint)
                r=validate(receipt,row,proposals[name],fingerprint)
                r.update(donor_init=row['donor'][2],donor_complete_blocks=len(row['complete_blocks']),
                         target_first_proposal_exact=True,observed_clock='frozen other-init geometry',
                         hardware=device,gpu=subprocess.check_output(['nvidia-smi','--query-gpu=name,uuid,driver_version',
                            '--format=csv,noheader'],text=True).strip())
                atomic(receipt,r)
            conn.send(None)
    finally:sim.close()


def compare(rows,arm):
    if not rows:return {'n':0}
    vals=np.array([int(r[arm]['success'])-int(r['donor']['success']) for r in rows])
    win=int((vals>0).sum());loss=int((vals<0).sum());dis=win+loss
    p=min(1.,2*sum(comb(dis,k) for k in range(min(win,loss)+1))/2**dis)
    by=defaultdict(list)
    for r,v in zip(rows,vals):by[r[arm]['suite'],r[arm]['task']].append(v)
    gs=list(by.values());rng=np.random.default_rng(891245)
    sample=rng.integers(len(gs),size=(20000,len(gs)))
    cluster=np.array([sum(x) for x in gs])[sample].sum(1)/np.array([len(x) for x in gs])[sample].sum(1)
    return dict(n=len(rows),wins=win,losses=loss,delta=float(vals.mean()),ci=np.quantile(cluster,[.025,.975]).tolist(),
                p_exact=p,arm_success=sum(r[arm]['success'] for r in rows),donor_success=sum(r['donor']['success'] for r in rows))


def analyze(root,out):
    specs=json.loads((out/'schedules.json').read_text())
    rows=[];differ=[]
    for entry in specs:
        spec=tuple(entry['spec']);wave=f"wave{entry['wave']}";name=stem(spec)+'.json'
        path=out/'native'/wave/'donor_geometry'/name
        if not path.is_file():continue
        donor=json.loads(path.read_text())
        if not donor.get('target_first_proposal_exact'):continue
        if (donor['init'],donor['donor_init']) not in [(13,39),(39,13)]:raise ValueError('Donor scene is not independent')
        r={'donor':donor}
        with np.load(path.with_suffix('.npz')) as trace:
            for arm in ('geometry','fixed8'):
                old=root/'native'/wave/arm/name
                r[arm]=json.loads(old.read_text())
                if donor['initial_sim_sha256']!=r[arm]['initial_sim_sha256'] or donor['initial_camera_proprio_sha256']!=r[arm]['initial_camera_proprio_sha256']:
                    raise ValueError('Different physical start')
                b=r[arm];limit=min(donor['steps'],b['steps'])
                first=next((t for t in range(limit) if (t in donor['cut_steps'])!=(t in b['cut_steps'])),limit)
                with np.load(old.with_suffix('.npz')) as original:
                    if not np.array_equal(original['action'][:first],trace['action'][:first]):
                        raise ValueError(f'Actions diverge before differing clocks {arm} {name}')
                differ.append(dict(arm=arm,case=name,first_different_clock_or_endpoint=first))
        rows.append(r)
    groups={'all':rows,'long':[r for r in rows if r['geometry']['suite']=='10'],
            'familiar':[r for r in rows if r['geometry']['suite']!='10']}
    contrasts={f'{arm}_minus_donor':{group:compare(sub,arm) for group,sub in groups.items()} for arm in ['geometry','fixed8']}
    totals={k:dict(success=sum(r[k]['success'] for r in rows),calls=sum(r[k]['calls'] for r in rows),
                   steps=sum(r[k]['steps'] for r in rows)) for k in ['geometry','fixed8','donor']}
    result=dict(n=len(rows),totals=totals,contrasts=contrasts,divergence=differ,
                device=sorted({r['donor']['hardware'] for r in rows}),
                cases=[dict(suite=r['donor']['suite'],task=r['donor']['task'],init=r['donor']['init'],
                    outcomes={arm:r[arm]['success'] for arm in r}) for r in rows])
    atomic(out/'metrics.json',result)
    print('Donor native',len(rows),totals,flush=True)


def main():
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['freeze','run','analyze'])
    p.add_argument('--root',type=Path,required=True);p.add_argument('--out',type=Path)
    p.add_argument('--socket');p.add_argument('--port',type=int,default=17720);p.add_argument('--device',choices=['b','c','d'])
    a=p.parse_args();out=a.out or a.root/'donor_clock'
    if a.stage=='freeze':freeze(a.root,out)
    elif a.stage=='run':run(a.root,out,a.socket,a.port,a.device)
    else:analyze(a.root,out)


if __name__=='__main__':main()
