"""Check inherited stock velocity and projected world actions on actual recorded history."""
import hashlib,json
import flax.nnx as nnx
import jax.numpy as jnp
import numpy as np
from attention_motor_internal import ROOT,H,D,load_parent,initialize,contexts,velocity,sample
from bank import Encoded


def main():
    enc=Encoded(json.loads((ROOT/'normalization.json').read_text()))
    r=next(r for r in json.loads((ROOT/'roster.json').read_text()) if r['split']=='validation')
    task=json.loads((ROOT/'public_tasks.jsonl').read_text().splitlines()[r['task']])['task']
    with np.load(ROOT/'data'/f"ep{r['id']}.npz") as f:
        t=20;idx=t+np.arange(-8,1,2)
        q=enc.scaled(f['q'][idx],'q')[None];prev=enc.scaled(f['a'][idx-1],'a')[None];rgb=f['rgb'][idx][None]
        applied=f['a'][idx-1].tolist();jaw=f['q'][idx,-2:].tolist()
    ids,valid=map(np.asarray,zip(*[enc.prompt(task,x) for x in q[0]]));ids=jnp.array(ids[None],dtype=jnp.int32);valid=jnp.array(valid[None]);q=jnp.asarray(q);prev=jnp.asarray(prev);rgb=jnp.asarray(rgb)
    rows={}
    for seed in (11,22,33):
        g,p,rest,parent=load_parent(seed);b=nnx.merge(g,p,rest);cells=b.spatial(rgb)
        pref,mask,_=b.encode(cells,q,prev,ids,valid)
        noise=jnp.array(np.random.default_rng(467).standard_normal((1,H,32),dtype='f'));tau=jnp.array([.63])
        old_v=b.velocity(pref,mask,noise,tau);old_actions=b.sample(pref,mask,noise,4)
        rows[seed]={}
        for mode,n in [('continue',1),('one',1),('two',2)]:
            w=initialize(seed);cp,cm,mem=contexts(b,w,cells,q,prev,ids,valid,mode)
            new_v=velocity(b,w,cp,cm,mem,noise,tau,n);cpp=sample(b,w,cp,cm,mem,noise,n)
            delta=float(np.max(abs(old_v-new_v)));actions=float(np.max(abs(enc.physical(old_actions)-enc.physical(cpp))))
            assert delta<1e-5 and actions<1e-5
            rows[seed][mode]=dict(velocity_max=delta,projected_actions_max=actions,expert_width=int(new_v.shape[-1]),parent=parent)
    path=ROOT/'measured_parity.json';path.write_text(json.dumps(dict(episode=r['id'],tick=t,instruction=task,native_ticks=idx.tolist(),actual_previous=applied,observed_fingers=jaw,rows=rows),indent=2)+'\n')
    print('Verified',path,flush=True)

if __name__=='__main__':main()
