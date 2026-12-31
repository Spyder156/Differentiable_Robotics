"""Verify every damped native seven-vector and its source pulse before comparing goals."""
import json
from pathlib import Path
import numpy as np
from amplitude import advance_amplitude
from amplitude_protocol import QROOT,roster
from audit import comparison
from extensions import EXT
from register import ROOT,sha,seal
from lineage import first_false


def score():
    group=QROOT/'amplitude';proof=json.loads((group/'collected.json').read_text());assert proof['transport']==sha(group/'transport.jsonl') and proof['lock']==sha(group/'lock.json')
    index={r['name']:r['sha']for r in map(json.loads,(group/'transport.jsonl').read_text().splitlines())};assert len(index)==80
    tapes=json.loads((EXT/'tapes.json').read_text());actual=[];pairing=[]
    bank=json.loads((ROOT/'primary_native.json').read_text())['rows'];refs={tag:{r['id']:r for r in bank if r['arm']==tag}for tag in ('fixed-weighted11','fixed-normal')}
    for c in roster('amplitude'):
        i=c['id'];name='branches/'+i+'_damped.npz';f=group/name;assert sha(f)==index[name]
        original=ROOT/'learned/branches'/(i+'_fixed-weighted11.npz');assert sha(original)==tapes[i]['sha256']
        with np.load(f)as z,np.load(original)as o:
            n=int(z['steps']);t=np.arange(n);calls=z['launch'];plan=z['proposal'];acts=z['a'];rate=z['advance'];phase=z['phase'];prev=z['prev'];ch=z['choice'];offer=z['offer']
            np.testing.assert_array_equal(calls,np.arange(0,n,10));np.testing.assert_array_equal(phase,t%10)
            assert str(z['source_tape_sha'])==tapes[i]['sha256'] and int(z['goal'])==z['clauses'][-1].all()
            assert not np.any(prev[0]);np.testing.assert_array_equal(prev[1:],acts[:-1]);assert np.array_equal(z['offer'],ch>=0)
            tape=tapes[i]['tape'];np.testing.assert_array_equal(ch[offer],np.resize(tape,int(offer.sum())))
            expected=np.ones(n);missed=0
            for j,at in enumerate(calls):
                end=min(n,at+10);due=at+3+j%3
                if due>=end:missed+=1;continue
                assert offer[due];expected[due:min(due+4,end)]=(1.,.5,0.)[ch[due]]
            np.testing.assert_array_equal(rate,expected);nominal=plan[t//10,t%10]
            expected_a=nominal.copy();expected_a[:,:6]*=rate[:,None];np.testing.assert_array_equal(acts,expected_a)
            assert len(z['q'])==len(z['front_hash'])==len(z['wrist_hash'])==n+1
            tar=z['targets'];lift=(z['grasp'][:,tar]&(z['rise'][:,tar]>.025)).any();row=dict(id=i,suite=c['suite'],task=c['task'],layout=c['layout'],arm='damped',success=int(z['goal']),calls=len(calls),steps=n,lift=int(lift)if len(tar)else None,targets=len(tar),opportunities=int(offer.sum()),preempted_by_query=0,ended_before_offer=missed,slows=int((ch==1).sum()),holds=int((ch==2).sum()),same_plan_arm_and_jaw_differ_ticks=0,differs_from_same_plan_wall_age_arm_ticks=int(np.any(acts[:,:6]!=nominal[:,:6],axis=1).sum()),differs_from_same_plan_wall_age_jaw_ticks=0)
            actual.append(row);L=min(n,int(o['steps']));ot=o['choice'][:L];np.testing.assert_array_equal(ch[:L],ot)
            prior={k:first_false(z[k][:L],o[k][:L])for k in ('a','q','front_hash','wrist_hash')};init={k:bool(np.array_equal(z[k][0],o[k][0]))for k in ('q','front_hash','wrist_hash')}
            init['physical']=bool(np.array_equal(z['initial'],o['initial']));first_command=prior['a'];first_non_normal=np.flatnonzero(ot>0)
            pairing.append(dict(id=i,initial=init,first_difference=prior,first_rate=int(first_non_normal[0])if len(first_non_normal)else None,
                 diverged_before_any_rate=bool(first_command is not None and (not len(first_non_normal)or first_command<first_non_normal[0])),common_ticks=L,common_offers=int((ot>=0).sum()),wrapped_pulse_tape=int(offer.sum()>len(tape))))
    contrasts={k:comparison(actual,[rr[r['id']]for r in actual])for k,rr in refs.items()}
    seal(QROOT/'verified.json',dict(count=len(actual),registration=sha(QROOT/'protocol.json'),raw=index,rows=actual,pairs=pairing,comparisons=contrasts))

if __name__=='__main__':score()
