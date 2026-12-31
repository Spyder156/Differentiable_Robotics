"""Reuse the registered matched updates with a signed 8-D physical visual displacement per patch."""
import json, pathlib
from flax import nnx
import jax.numpy as jnp
from jax import random
import numpy as np
import fit
from bank import Bank
from residual import Residual, D

class DirectionResidual(Residual):
    def __init__(self,seed,arm):
        super().__init__(seed,arm)
        self.predict=nnx.Linear(D+4*7,2*16*8+8,rngs=nnx.Rngs(seed+9712))

def main():
    bank=Bank()
    fit.raw_motion(bank)
    base=fit.OUT
    dest=base/'direction'
    dest.mkdir(exist_ok=True)
    basis=np.linalg.qr(np.random.default_rng(1842).standard_normal((D,8)))[0].astype('f')
    for seed in (11,22,33):
        c=fit.source_bank(bank,seed,jnp.asarray(basis))
        fit.train_one(bank,c,seed,'sensory',destination=dest,model_type=DirectionResidual)
    choices={}
    for seed in (11,22,33):
        a=json.loads((base/'runs'/f'sensory_{seed}/step4800.json').read_text())
        b=json.loads((dest/'runs'/f'sensory_{seed}/step4800.json').read_text())
        assert a['draw']==b['draw'] and a['parent']==b['parent']
        def loss(row):return row['source']['arm_mae']+.15*(1-row['source']['jaw_accuracy'])
        choices[seed]=dict(magnitude=loss(a),direction=loss(b),candidate='direction' if loss(b)<loss(a) else 'sensory',weights=[a['sha256'],b['sha256']])
    fit.record(dest/'source_lock.json',choices)
if __name__=='__main__':main()
