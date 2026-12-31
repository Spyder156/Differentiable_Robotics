"""Seal choices for the independent single-event fork assay before seeing target rewards."""
import argparse
import json
import time
import numpy as np
import torch
from policy import input_vector,RatePolicy
from register import ROOT,FORK,seal,sha


def predict(filename='heads.pt',field='weights',suffix=''):
    lock=ROOT/'weights_lock.json';weights=ROOT/filename
    assert json.loads(lock.read_text())[field]==sha(weights)
    source=FORK/'test/blind';arrival=source/'observed.json';data=source/'compact.npz'
    before=sha(data);heads={k:RatePolicy(v)for k,v in torch.load(weights,map_location='cpu',weights_only=True).items()}
    rows=[]
    with np.load(data)as z:
        assert not {'goals','goal','steps','success','clauses','rise'}&set(z.files)
        for i,item in enumerate(z['id']):
            x=input_vector({k:z[k][i]for k in ('mixed','delta','axis','bend','signed','margin')},z['sensor_q'][i,-1],
                           z['sensor_prev'][i,-1],z['held'][i],int(z['age'][i]))
            pred={k:h.predict(x)for k,h in heads.items()}
            rows.append(dict(id=str(item),choices={k:int(p[0]) for k,p in pred.items()},
                             values={k:p[1].tolist() for k,p in pred.items()}))
    assert sha(data)==before
    dest=ROOT/('heldout_fork_choices'+suffix+'.json');seal(dest,rows)
    seal(ROOT/('heldout_fork_choice_lock'+suffix+'.json'),dict(choices_sha256=sha(dest),blind_sensor_sha256=before,observed_manifest_sha256=sha(arrival),
         weights_lock_sha256=sha(lock),order=['normal','slow','hold'],count=len(rows),ids=[r['id']for r in rows]))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args()
    if a.wait:
        while not all(p.is_file()for p in (FORK/'test/blind/observed.json',ROOT/'weights_lock.json')):time.sleep(12)
    predict('heads_individual.pt','individual_weights','_individual')
    predict('heads_final480.pt','final480_weights','_final480')
    predict()
