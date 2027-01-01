"""Compare the two independent native implementations of the same three registered futures."""
import json
import numpy as np
from native_archive import H,N,digest,save


def first_change(a,b):
    a,b=np.asarray(a),np.asarray(b);n=min(len(a),len(b))
    if a.shape[1:]!=b.shape[1:]:raise ValueError((a.shape,b.shape))
    if n:
        changed=np.flatnonzero((a[:n]!=b[:n]).reshape(n,-1).any(1))
        if len(changed):return int(changed[0])
    return n if len(a)!=len(b) else None


def main():
    original=H/'attention_motor/native';s=N/'forks/test';old=original/'forks/disturbed';required=[N/'held_release_authorization.json',s/'verified.json',old/'verified.json'];assert all(p.is_file() for p in required)
    rows=json.loads((s/'rewards.json').read_text());other={r['id']:r for r in json.loads((old/'rewards.json').read_text())};assert {r['id'] for r in rows}==set(other) and len(rows)==66
    results=[]
    for row in rows:
        cid=row['id']
        for arm in ('carry','extra_pass','refresh'):
            pa=N/'raw/test'/f'{cid}__{arm}.npz';pb=original/'raw/disturbed'/f'{cid}__{arm}.npz';assert digest(pa)==row['arms'][arm]['sha256'] and digest(pb)==other[cid]['arms'][arm]['digest']
            with np.load(pa) as a,np.load(pb) as b:
                assert str(a['parent'])==str(b['model_sha']);assert int(a['candidate'])==int(b['candidate']);assert int(a['perturb'])==int(b['perturb'])
                assert str(a['instruction'])==str(b['instruction']) if 'instruction' in b.files else True
                differences={k:first_change(a[k],b[k]) for k in ('a','q','slot','front_hash','wrist_hash','pi_ticks','proposals','seeds')};common=min(len(a['a']),len(b['a']));depth=min(len(a['proposals']),len(b['proposals']))
                s1=a['a'][:common];s2=b['a'][:common];max_arm=float(abs(s1-s2).max());plan=float(abs(a['proposals'][:depth]-b['proposals'][:depth]).max())
                results.append(dict(id=cid,arm=arm,initial_equal=str(a['initial'])==str(b['initial']),first_command_equal=bool(np.array_equal(s1[0],s2[0])),first_plan_equal=bool(np.array_equal(a['proposals'][0],b['proposals'][0])),same_candidate_physics=str(a['fork_state'])==str(b['fork_state']),first_difference_index=differences,common_controls=common,both_reached=bool(a['reached']) and bool(b['reached']),max_abs_command=max_arm,max_abs_proposal=plan,original_goal=bool(b['goal']),arrival_worker_goal=bool(a['goal']),original_steps=int(b['steps']),arrival_worker_steps=int(a['steps'])))
    summary={}
    for arm in ('carry','extra_pass','refresh'):
        entries=[r for r in results if r['arm']==arm]
        summary[arm]=dict(n=len(entries),equal_start=sum(e['initial_equal'] for e in entries),equal_first_plan=sum(e['first_plan_equal'] for e in entries),equal_action_tape=sum(e['first_difference_index']['a'] is None for e in entries),equal_stereo_tape=sum(all(e['first_difference_index'][v] is None for v in ('front_hash','wrist_hash')) for e in entries),equal_final_goal=sum(e['original_goal']==e['arrival_worker_goal'] for e in entries),original_goals=sum(e['original_goal'] for e in entries),arrival_worker_goals=sum(e['arrival_worker_goal'] for e in entries))
    save(N/'duplicate_native_comparison.json',dict(paired_futures=len(results),summary=summary,results=results,source_digests={str(p):digest(p) for p in required},scope='Independent executions of the same publicly released proposer, ordinary motor and three common single-fork interventions on the same 66 official conditions. No stochastic rerun is substituted for a differing trajectory.'))

if __name__=='__main__':main()
