"""Verify trajectory-level stochastic sampling and producer bytes using the local evidence."""
import json
from pathlib import Path
import numpy as np
import torch
from report_returns import load,sha
from return_protocol import H,SEEDS,write


def sampled(path,sigma,seed,mode):
    with np.load(path,allow_pickle=False) as z:
        assert float(z['sigma'])==sigma
        draw_seed=int(z['noise_seed']);gen=torch.Generator(device='cpu').manual_seed(draw_seed)
        mean=z['mean'];token=z['token'];launch=z['launch'].astype(int);steps=int(z['steps'])
        standardized=np.stack([torch.randn(96,generator=gen).numpy() for _ in launch])
        error=float(np.max(np.abs(mean+sigma*standardized-token)))
        assert error<4e-5 and len(launch)==len(token) and len(z['a'])==steps and len(z['q'])==steps+1
        if mode=='fixed':np.testing.assert_array_equal(launch,np.arange(0,steps,10))
        else:
            import hashlib
            def unif(t):return (int.from_bytes(hashlib.sha256(f'opening/{draw_seed}/{t}'.encode()).digest()[:8],'big')+.5)/2**64
            ticks=z['candidate'].astype(int);logits=z['old_logit'];events=z['event']
            assert len(ticks)==len(events) and len(z['held'])==len(ticks)
            labels=np.array([unif(t)<1/(1+np.exp(-float(l))) for t,l in zip(ticks,logits)])
            np.testing.assert_array_equal(labels,events.astype(bool));np.testing.assert_array_equal(events.astype(bool),np.isin(ticks,launch))
            for block in range(steps//20):
                actual=launch[launch//20==block]%20
                assert len(actual)==2 and actual[0]==0 and 5<=actual[1]<=15
        return int(z['goal']),error,len(launch),steps


def verify(root=H):
    torch.set_num_threads(1)
    raw=load(root/'return.producer.json')
    for name,row in raw.items():
        # Full remote source snapshots may include ancillary code added to the
        # shared project after training. Preserve those exact versioned bytes separately.
        p=root/name
        if name.startswith('code/'):p=root/'return/producer_code'/Path(name).name
        assert p.exists() and p.stat().st_size==row['bytes'] and sha(p)==row['sha256'],name
    result={}
    for gate in (False,True):
        d=root/('return_gate' if gate else 'return');sigma=load(root/'return/calibration.json')['selected']['sigma']
        modes=('signed','direct') if gate else ('fixed',)
        total=native_goals=queries=steps=0;error=0.
        for seed in SEEDS:
            for mode in modes:
                name=f'{mode}_{seed}' if gate else f's{seed}'
                for rnd in range(24):
                    journal=load(d/'training'/name/f'r{rnd:02d}.json')
                    hashes=journal['episodes' if gate else 'episode_hash']
                    info=journal['result' if gate else 'pg']
                    true=dict((cid,(a,b)) for cid,a,b in info['pairs' if gate else 'episode_goals'])
                    assert len(hashes)==12 and len(true)==6
                    for fn,checksum in hashes.items():
                        p=d/'source'/name/f'r{rnd:02d}'/fn;assert raw[str(p.relative_to(root))]['sha256']==checksum
                        cid,rep=p.stem.rsplit('_d',1);g,e,l,n=sampled(p,sigma,seed,mode)
                        assert true[cid][int(rep)]==g
                        total+=1;native_goals+=g;error=max(error,e);queries+=l;steps+=n
        assert total==(1728 if gate else 864)
        result[d.name]=dict(sampled_native_episodes=total,true_terminal_goals=native_goals,commands=steps,issued_tokens=queries,
                            max_reconstructed_gaussian_token_error=error,each_eligible_bernoulli_and_query_verified=gate)
    held=sum(k.startswith('native/trials/return_') and k.endswith('.npz') for k in raw)
    joint_held=sum(k.startswith('return_gate/held/') and k.endswith('.npz') for k in raw)
    val=sum(k.startswith('return/validation/') and k.endswith('.npz') for k in raw)
    assert (held,joint_held,val)==(560,660,126)
    write(root/'return.archived.json',dict(verified=True,no_further_remote_dependencies=True,
          producer_manifest=sha(root/'return.producer.json'),files=len(raw),bytes=sum(v['bytes'] for v in raw.values()),
          primary_held=held,joint_held=joint_held,source_validation=val,source=result,
          primary_weights=sha(root/'return/all_weights_lock.json'),joint_weights_and_trials=sha(root/'return_gate/native_complete.json')),True)


if __name__=='__main__':verify()
