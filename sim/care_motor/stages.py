"""In-process read-only instrumentation of previously sealed policy tapes, no new motor calls."""
import hashlib,json,os,random,sys,time
from pathlib import Path
import numpy as np
BASE=Path('/workspace/care_motor')
PUBLIC=Path('/workspace/fair_openpi')
SHARD=int(sys.argv[1]);WORKERS=int(sys.argv[2])
sys.path.insert(0,str(PUBLIC));sys.argv=[sys.argv[0],str(PUBLIC)]
import native_probe as probe

def digest(a):return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()
def replay(f,stage_dir):
    with np.load(f,allow_pickle=False) as z:
        case=json.loads(str(z['case']));arm=str(z['variant']);suite=case['suite'];sid=probe.SUITES[suite]
        if sid not in probe.SUITE_CACHE:probe.SUITE_CACHE[sid]=probe.BENCH[sid]()
        bench=probe.SUITE_CACHE[sid];task=bench.get_task(case['task'])
        random.seed(0);np.random.seed(0)
        env=probe.OffScreenRenderEnv(bddl_file_name=os.path.join(probe.get_libero_path('bddl_files'),task.problem_folder,task.bddl_file),camera_heights=256,camera_widths=256)
        try:
            env.seed(0);env.reset();obs=env.set_init_state(bench.get_task_init_states(case['task'])[case['init']])
            for _ in range(10):obs,_,_,_=env.step([0.]*6+[-1.])
            im,q,w=probe.pack(obs);start=[probe.seal(env,obs),digest(im),digest(w),digest(q)];rec=probe.Recorder(env)
            expected=z['q'];actions=z['a'];signatures=z['signatures'];done=False;states=True;images=True
            mismatch=[[],[]];camera_mae=[];snap={int(t):j for j,t in enumerate(z['frames'])};front=z['front'];wrist=z['wrist']
            for tick in range(len(actions)+1):
                im,q,w=probe.pack(obs);rec.record(q)
                states=states and np.array_equal(q,expected[tick])
                for cam,observed in enumerate((im,w)):
                    if digest(observed)!=signatures[tick,cam]:mismatch[cam].append(tick)
                if tick in snap:
                    j=snap[tick];camera_mae.append(max(np.abs(im[::4,::4].astype('f')-front[j]).mean(),np.abs(w[::4,::4].astype('f')-wrist[j]).mean()))
                images=not any(mismatch)
                if tick==len(actions) or done:break
                obs,_,done,_=env.step(actions[tick].astype('d').tolist())
            checks=dict(initial=start==z['initial'].tolist(),states=bool(states),images=bool(images),duration=tick==len(actions),goal=bool(done)==bool(z['success']))
            fields={key:np.asarray(rec.data[key]) for key in ('finger','grasp','rise','clauses')}
            target=np.asarray(rec.terms,dtype=int);named=target.size>0
            finger=fields['finger'][:,target].any((1,2));grasp=fields['grasp'][:,target].any(1);up=(fields['grasp'][:,target]&(fields['rise'][:,target]>.025)).any(1)
            def first(v):return int(np.argmax(v)) if v.any() else -1
            summary=dict(arm=arm,suite=suite,task=case['task'],init=case['init'],seed=int(f.parent.name),native_success=int(z['success']),
                         checks=checks,strict=all(checks.values()),kinematic=all(v for k,v in checks.items() if k!='images'),rgb_mismatch_ticks=mismatch,sampled_rgb_max_mae=float(max(camera_mae)),named=bool(named),targets=[rec.names[i] for i in target],
                         target_contact=first(finger),target_grasp=first(grasp),target_lift=first(up),max_clauses=int(fields['clauses'].sum(1).max()),
                         goal_clause_count=len(rec.native_goals))
            out=stage_dir/f.parent.name/f.name;out.parent.mkdir(exist_ok=True)
            with out.with_suffix('.part').open('wb') as file:np.savez_compressed(file,summary=json.dumps(summary),objects=rec.names,target=target,goals=json.dumps(rec.native_goals),**fields)
            out.with_suffix('.part').replace(out)
        finally:env.close()
def main():
    stage_dir=BASE/'stages';stage_dir.mkdir(exist_ok=True)
    rows=sorted(f for f in (BASE/'native').glob('*/*.npz') if f.name.split('_nominal_')[1].split('_at8')[0] in ('stock','residual','sensory'))
    assert len(rows)==720
    for f in rows[SHARD::WORKERS]:
        if not (stage_dir/f.parent.name/f.name).exists():replay(f,stage_dir)
    (stage_dir/f'shard{SHARD}.complete').touch()
if __name__=='__main__':main()
