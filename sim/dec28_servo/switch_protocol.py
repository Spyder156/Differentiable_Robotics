"""Seal equal-cost native calibration data and fresh held-out composition goals."""
from pathlib import Path
import io,json,sys,tarfile
import numpy as np
from protocol import ACTIONS,sha,save

ARMS=('repeat_world','mixed_world','repeat_direct','mixed_direct','hold','oracle')
FAMILIES=('continuation','orthogonal_switch','axis_reversal','lift_and_close')


def register(study):
    root=study/'switches';root.mkdir(exist_ok=True)
    origin=study.parent/'dec28_straight'
    pool=json.loads((origin/'counterfactual/protocol.json').read_text())['rows']
    rng=np.random.default_rng(625391)
    chosen=[]
    for suite_no,suite in enumerate(('spatial','object','goal')):
        rows=[r for r in pool if r['suite']==suite and r['split']=='train']
        for task in range(10):
            seq=[r for r in rows if r['task']==task];chosen.append(seq[(3*task+suite_no)%len(seq)].copy())
        for task in (0,2,5,8):
            seq=[r for r in rows if r['task']==task];chosen.append(seq[(3*task+suite_no+3)%len(seq)].copy())
        for task in (1,3,6,9):
            seq=[r for r in pool if r['suite']==suite and r['task']==task and r['split']=='validation'];chosen.append(seq[(task+suite_no)%len(seq)].copy())
    # In training, each of 49 ordered pairs appears exactly six times in the mixed arm.
    train=[r for r in chosen if r['split']=='train'];val=[r for r in chosen if r['split']=='validation']
    for batch in (train,val):
        offsets=np.resize(np.arange(7),len(batch));rng.shuffle(offsets)
        for r,delta in zip(batch,offsets):r['second']=[int((a+delta)%7) for a in range(7)]
    test=[]
    for suite,ids in [('90',(10,20,29,46,77,83)),('10',(0,1,3,4,6,9))]:
        for task in ids:
            donor=train[int(rng.integers(len(train)))];n=int(rng.integers(17,38));a=int(rng.choice([2,3,4,5]));rev={2:3,3:2,4:5,5:4}[a];b=int(rng.choice([i for i in (2,3,4,5) if i not in (a,rev)]))
            test.append(dict(key=f'switch_{suite}_t{task:02d}_i37',suite=suite,task=task,init=37,donor=donor['donor'],history_count=n,goal_sequences=dict(zip(FAMILIES,([a]*4,[a,a,b,b],[a,a,rev,rev],[a,a,6,1])))))
    pre={}
    with tarfile.open(origin/'episodes.tar') as tar:
        for row in [*chosen,*test]:
            with np.load(io.BytesIO(tar.extractfile('episodes/'+row['donor']).read())) as f:pre[row['key']]=np.concatenate([f['a'][:row['history_count']],np.repeat(ACTIONS[:1],4,axis=0)]).astype('f')
    np.savez(root/'prefix_commands.npz',**pre)
    spec=dict(source=chosen,cases=test,actions=ACTIONS.tolist(),arms=ARMS,families=FAMILIES,parent=sha(study/'launch.json'),frame=sha(study/'forward.npz'),prefixes_sha=sha(root/'prefix_commands.npz'),
      scientific_question='Does including actual action switches in a fixed-size source calibration set improve physical four-chunk image goal control, relative to observing only repeated commands at the exact same source starts?',
      design='42 source-train starts and 12 validation starts (spatial/object/goal); seven independently repeated A→A two-chunk paths and seven per-state bijectively reassigned A→B paths, identical start images and four-tick prefixes verified. For training, A→B covers each ordered pair six times overall, including 42 repeated trajectories. This balances first and second command frequencies equally for both datasets. Every recorded path uses eight native controls and a common camera and motor. The two models have identical training capacity, input format and fitted sample count within each family. Only native source cameras and issued commands may be used for fitting. Arm, jaw, source-target states and donor IDs are evaluation metadata.',
      model='Common seven-dimensional DINO motor transform fit in the previous source-only study. Fit regularized action-conditioned change from current camera, prior camera change, own prior/current commands and pair interaction; initialize from first-action mean. Simulate the model across all four-command sequences and replan after each physical four-tick movement. Terminal cost only. Fit a ridge direct inverse per source condition on identical one-/two-chunk targets. Ridge penalty shared within architecture using validation equally over both held-out calibration arms. Fit deterministic weights; no policy seed selection.',
      outcome='Native final hand XYZ error <=5mm AND jaw separation error <=5mm, with continuous errors and 3/8mm sensitivity. Main contrast mixed world minus repeat world across all 48 equally weighted goals, task-cluster bootstrap; break out 12 continuation, 12 orthogonal switches, 12 reversals and 12 lift/close. Count already-satisfied targets. Direct models, hold, and full demonstrated oracle share state, budgets, and goal. Include measured coordinate differences among each task’s goals and any near-duplicates; word “reversal” describes the demonstration, not a unique required route to its final image.',
      exposure='New servo initial-state ID 37 on six LIBERO-90 and six LIBERO-10 tasks. Task families overlap earlier studies; native starts and outcomes in this panel held out. This follows earlier goal-servo results; it is not an independent preregistration of the entire research program.')
    target=root/'protocol.json'
    if target.exists():assert json.loads(json.dumps(spec))==json.loads(target.read_text())
    else:save(target,spec)


if __name__=='__main__':register(Path(sys.argv[1]))
