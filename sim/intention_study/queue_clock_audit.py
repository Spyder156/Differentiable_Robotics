"""Independently verify each frozen queue, realized Bernoulli choice, dose and physical endpoint."""
import json
import time
import sys
from pathlib import Path

# Reuse the simulator package's stable fingerprint routines on the local CPU.
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import numpy as np
import torch

from model import IntentMotor
from native_mirror import save,sha
from native_roster import H
from queue_clock_policy import ClockHead
from return_gate_policy import uniform
from return_native import fingerprint,seed_for


Q=H/'queue_clock'
R=Q/'qualified'


def read(p):return json.loads(p.read_text())


def schedule(cuts,n):
    cuts=set(int(x) for x in cuts)
    eligible=[];seconds=[]
    for start in range(0,n,20):
        assert start in cuts
        end=min(start+20,n)
        partial=sorted(t-start for t in cuts if start<t<end)
        assert len(partial)<=1 and all(5<=x<=15 for x in partial)
        if end-start==20:assert len(partial)==1
        if partial:seconds.append(partial[0])
        stop=min(10+(start+5),end)
        eligible.extend(range(start+5,min(stop,start+partial[0]+1) if partial else stop))
    return np.array(eligible,int),seconds


@torch.inference_mode()
def inspect(path,expected,expected_policy,receipt_hash,motor,model_hash,head=None):
    with np.load(path,allow_pickle=False) as x:
        assert sha(path)==receipt_hash
        assert str(x['id'])==expected['id'] and int(x['layout'])==expected['layout'] and int(x['task'])==expected['task'] and str(x['suite'])==expected['suite']
        assert str(x['motor_sha'])==model_hash and str(x['policy_sha'])==expected_policy and float(x['sigma'])==0.
        steps=int(x['steps']);launch=x['launch'].astype(int);a=x['a'];plans=x['plans'];tok=x['token'];np.testing.assert_array_equal(x['mean'],tok)
        lp=np.searchsorted(launch,np.arange(steps),side='right')-1;age=np.arange(steps)-launch[lp]
        np.testing.assert_array_equal(a,plans[lp,age])
        assert np.all(abs(a[:,6])==1) and np.isfinite(a).all() and np.max(abs(a))<=1 and len(x['q'])==steps+1
        base=torch.tensor(x['history']);obs=motor.mix(base)[:,-1]
        calc,raw=motor.open(obs);nat=motor.native(motor.proposal_from_token(torch.tensor(tok))).numpy()
        issued_error=float(np.max(np.abs(calc.numpy()-tok)))
        continuous_error=float(np.max(np.abs(nat[:,:,:6]-plans[:,:,:6])))
        jaw_difference=int(np.sum(nat[:,:,6]!=plans[:,:,6]))
        expected_candidates,phases=schedule(launch,steps);cand=x['candidate'];events=x['event'].astype(int);logits=x['old_logit'];seed=int(x['noise_seed']);clock=str(x['clock'])
        if clock=='live':
            np.testing.assert_array_equal(cand,expected_candidates)
            draws=np.array([uniform(seed,int(t),'opening') for t in cand])
            np.testing.assert_array_equal(events,(draws<1/(1+np.exp(-logits.astype(float)))).astype(int))
            np.testing.assert_array_equal(events,np.isin(cand,launch).astype(int))
            if len(cand):np.testing.assert_array_equal(x['held'],tok[np.searchsorted(launch,cand,side='left')-1])
        else:
            assert len(cand)==len(logits)==len(events)==0
            if clock=='fixed':np.testing.assert_array_equal(launch,np.arange(0,steps,10))
        logit_error=0.
        if head is not None and len(cand):
            predicted=head.logits(torch.tensor(x['h9']),torch.tensor(x['held'])).numpy()
            logit_error=float(abs(logits-predicted).max())
            assert logit_error<2e-4
        entropy=0.
        if len(cand):
            probs=1/(1+np.exp(-logits.astype(float)))
            entropy=float(np.mean(-probs*np.log(probs)-(1-probs)*np.log1p(-probs)))
        named={}
        if 'grasp' in x:
            grasp=x['grasp'];rise=x['rise'];ids=x['targets'].astype(int);clauses=x['clauses']
            assert len(grasp)==len(rise)==len(clauses)==steps+1 and bool(np.all(clauses[-1]))==bool(x['goal'])
            named=dict(named_eligible=bool(len(ids)),grasp=bool(grasp[:,ids].any()),lift25mm=bool((grasp[:,ids]&(rise[:,ids]>=.025)).any()))
        return dict(**expected,rep=int(x['rep']),steps=steps,goal=int(x['goal']),queries=len(launch),complete_blocks=steps//20,
                    open_ticks=launch.tolist(),second_phases=phases,sampled_candidates=len(cand),sampled_opens=int(events.sum()),entropy=entropy,
                    initial=x['start'].tolist(),held_logit_replay_error=logit_error,issued_token_replay_error=issued_error,forecast_arm_replay_error=continuous_error,
                    forecast_jaw_replay_disagreements=jaw_difference,trajectory_sha256=receipt_hash,**named)


def main():
    torch.set_num_threads(1)
    while not (R/'protocol.json').exists():time.sleep(3)
    reg=read(R/'protocol.json');assert sha(R/'protocol.json')==sha(Q/'protocol.json')
    model_path=H/'models/command_11_5400.pt'
    assert sha(model_path)==reg['motor_sha256']
    motor=IntentMotor.load(model_path,'cpu','command').eval();motor.requires_grad_(False)
    frozen=fingerprint(motor);reset_id={r['id']:r for s in reg['source'].values() for r in s};held_id={r['id']:r for r in reg['held']}
    checked={};checked_rounds={};checked_arms={}
    while True:
        for p in sorted((R/'training').glob('*/r??.json')):
            if p in checked_rounds:continue
            q=read(p);assert q['motor_state']==frozen and len(q['files'])==12
            if not all((R/x).is_file() for x in q['files']):continue
            mode_seed=p.parent.name;seed=int(mode_seed.split('_')[-1]);rnd=int(p.stem[1:])
            ids=[r['id'] for r in reg['source'][str(seed)][6*rnd:6*rnd+6]]
            assert sorted(Path(x).stem.rsplit('_d',1)[0] for x in q['files'])==sorted(ids*2)
            catalog={}
            for rel,dig in q['files'].items():
                z=R/rel;cid=z.stem.rsplit('_d',1)[0];entry=inspect(z,reset_id[cid],q['behavior'],dig,motor,reg['motor_sha256'])
                with np.load(z) as raw:assert int(raw['noise_seed'])==seed_for('queue-clock-v1',seed,rnd,cid,entry['rep'])
                checked[rel]=dig;catalog[z.stem]=entry
            actual=sum(catalog[c+'_d0']['goal']!=catalog[c+'_d1']['goal'] for c in ids)
            assert actual==q['result']['opposite'];save(Q/'audit/source'/mode_seed/(p.stem+'.json'),dict(producer_sha256=sha(p),opposite=actual,episodes=catalog))
            checked_rounds[p]=True
        lock=R/'held/decision_lock.json'
        if lock.exists():
            locked=read(lock);assert locked['registration']==sha(R/'protocol.json') and locked['motor_state']==frozen and locked['held']==reg['held'] and len(locked['heads'])==6
            for p in sorted((R/'held').glob('*/verified.json')):
                if p in checked_arms:continue
                rc=read(p);assert rc['decision_lock']==sha(lock) and rc['motor_state']==frozen and len(rc['files'])==44
                if not all((R/x).is_file() for x in rc['files']):continue
                tag=p.parent.name
                if tag=='fixed10':mode,seed='signed',11
                else:
                    role,s=tag.split('_');mode='direct' if role=='direct' else 'signed';seed=int(s)
                pt=R/'models'/f'{mode}_{seed}.pt'
                assert sha(pt)==locked['heads'][pt.stem]
                head=ClockHead(motor,mode,seed).eval();head.load_state_dict(torch.load(pt,map_location='cpu',weights_only=True)['head'])
                policy=fingerprint(head);catalog={}
                for rel,dig in rc['files'].items():
                    z=R/rel;cid=z.stem;row=inspect(z,held_id[cid],policy,dig,motor,reg['motor_sha256'],head)
                    with np.load(z) as raw:assert int(raw['noise_seed'])==locked['draws'][str(seed)][cid]
                    if tag.startswith('donor'):
                        phases=locked['donors'][str(seed)]
                        for i,phase in enumerate(row['second_phases']):
                            u=uniform(locked['draws'][str(seed)][cid],i,'donor-phase')
                            assert phase==phases[int(u*len(phases))]
                    catalog[cid]=row;checked[rel]=dig
                assert set(catalog)==set(held_id) and sum(v['goal'] for v in catalog.values())==rc['goals']
                save(Q/'audit/held'/(tag+'.json'),catalog);checked_arms[p]=True
        save(Q/'audit/progress.json',dict(trajectories=len(checked),source_rounds=len(checked_rounds),held_arms=len(checked_arms)))
        if len(checked_rounds)==144 and len(checked_arms)==10 and (R/'finished.json').exists():
            assert len(checked)==2168 and read(R/'finished.json')['registration']==sha(R/'protocol.json')
            save(Q/'audit/trajectory_hashes.json',checked);save(Q/'audit/verified.json',dict(source_trajectories=1728,held_trajectories=440,all_motor_queues_exact=True,source_rounds=144,head_fits=6,motor_state=frozen,motor_sha256=reg['motor_sha256'],protocol_sha256=sha(R/'protocol.json'),source_and_target_hashes=sha(Q/'audit/trajectory_hashes.json'),lock=sha(lock)))
            return
        time.sleep(15)


if __name__=='__main__':main()
