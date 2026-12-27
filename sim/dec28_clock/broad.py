"""Prospective broad challenge selected by baseline competence, with independent starts for evaluation."""
import argparse
import hashlib
import json
from multiprocessing.connection import Client
from pathlib import Path
import numpy as np
from natural import Sim,case_name,execute


def register(root):
    first=json.loads((root/'protocol.json').read_text())
    excluded={c['task'] for c in first['natural'] if c['suite']=='90'}
    tasks=sorted(set(range(90))-excluded)
    spec=dict(excluded_primary_instructions=sorted(excluded),source=tasks,screen_inits=[11,31],test_inits=[0,18,30,44],
              select={'middle':12,'hard':6,'easy':6},methods=['geo','fixed8','cadence','draw','budget_geo'],
              extremes=['fixed2','fixed10'],primary='On previously untested LIBERO-90 instructions, screen only the fixed-eight reference on two unused initial states. Freeze the instruction strata by 0/2, 1/2 or 2/2 success, then run policies on four other initial states. Primary is external GeoAAC vs source cadence, and equal-quota GeoAAC vs fixed-eight, on the intermediate stratum. Publish all screened task outcomes, exact sample size, and other strata.',
              selection='Deterministic SHA-256 ranking of registered instruction IDs within each stratum; never use observed differences between candidate clocks for selection. All selected instructions if fewer than target. Extra every-two/every-ten controls only in the middle stratum to measure the importance and cost of observation frequency.',
              provenance='This is a new challenge selected on baseline results; neither a nominal LIBERO-90 average nor a reproduction of the GeoAAC paper table. Exposure of the foundation policy to individual instructions is unknown.')
    p=root/'broad_protocol.json';v=json.dumps(spec,indent=2)
    if p.exists() and p.read_text()!=v:raise ValueError('Broader roster changed')
    p.write_text(v);return spec


def select(root,spec,source):
    scores={};bins={'hard':[],'middle':[],'easy':[]}
    for task in spec['source']:
        results=[]
        for i in spec['screen_inits']:
            key=case_name(dict(suite='90',task=task,init=i))
            with np.load(source/(key+'_fixed8.npz')) as f:results.append(bool(f['success']))
        scores[task]=results
        group=('hard','middle','easy')[sum(results)]
        bins[group].append(task)
    selected={g:sorted(ts,key=lambda t:hashlib.sha256(f'dec28-competence/{t}'.encode()).digest())[:spec['select'][g]] for g,ts in bins.items()}
    payload=json.dumps(dict(screen=scores,eligible=bins,selected=selected),indent=2)
    path=root/'broad_selected.json'
    if path.exists() and path.read_text()!=payload:raise ValueError('Different frozen screening results')
    path.write_text(payload);return selected


def main(root,socket,server):
    spec=register(root)
    if socket=='register':return
    sim=Sim(port=21654,server=str(server),log=str(root/'broad_sim.log'))
    source=root/'broad_screen';source.mkdir(exist_ok=True);test=root/'broad_test';test.mkdir(exist_ok=True);cal=[]
    for p in sorted((root/'calibration').glob('*.npz')):
        with np.load(p) as f:cal.extend(f['requested'].tolist())
    if len(cal)<30:raise ValueError('Missing independent cadence calibration')
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for t in spec['source']:
                for i in spec['screen_inits']:
                    case=dict(suite='90',task=t,init=i)
                    execute(source/(case_name(case)+'_fixed8.npz'),case,'fixed8',sim,conn,cal)
            selected=select(root,spec,source)
            # Interleave task difficulty; partial data stays identifiable if the window closes early.
            for i in spec['test_inits']:
                for g,ts in selected.items():
                    for t in ts:
                        case=dict(suite='90',task=t,init=i)
                        for m in spec['methods']+(spec['extremes'] if g=='middle' else []):
                            execute(test/(case_name(case)+'_'+m+'.npz'),case,m,sim,conn,cal)
            conn.send(None)
    finally:sim.close()


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('socket');p.add_argument('server',type=Path)
    a=p.parse_args();main(a.root,a.socket,a.server)
