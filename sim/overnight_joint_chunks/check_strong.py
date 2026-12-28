"""Verify frozen motor identity and native initial sensors before the full-width adaptation."""
import json,sys
from pathlib import Path
import numpy as np
import torch
from actor import AttentionActor,Config
from data import Bank
from native import array_hash
from strong import StrongActor,parity
from protocol import sha

def main(root):
    torch.set_num_threads(2);torch.set_float32_matmul_precision('high')
    base=root/'strong_source/bidi_11.pt';receipt=json.loads(base.with_suffix('.json').read_text())
    assert receipt['steps']==18000 and receipt['variant']=='bidi' and receipt['weights']==sha(base)
    ck=torch.load(base,map_location='cpu',weights_only=True);old=AttentionActor(Config(**ck['config'])).cuda().eval()
    old.load_state_dict(ck['state']);m=StrongActor('turn').cuda().eval();m.load_state_dict(ck['state'],strict=False)
    cal=parity(m,old,Bank(root,('validation',)))
    sys.path.insert(0,str(root/'inputs'));from sim_client import Sim
    e=Sim(port=25719,server=str(root/'inputs/server.py'),log=str(root/'logs/preflight_reset.log'))
    try:
        obs=e.fresh_reset('object',6,9);hashes=[array_hash(obs[k]) for k in ('img','wrist','state')]
    finally:e.close()
    out=dict(motor=cal,source=receipt['weights'],case='object_t06_i09_clean',individual_reset_sensors=hashes)
    (root/'strong_preflight.json').write_text(json.dumps(out,indent=2));print(out)
if __name__=='__main__':main(Path(sys.argv[1]))
