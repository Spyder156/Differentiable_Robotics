"""Register a native, goal-equated physical path-order study."""
from pathlib import Path
import hashlib,json,sys
import numpy as np

LENGTH=64
PHASE=12
ARMS=['fixed_direct','ordered_direct','ordered_geometry','geometry_swapped','geometry_endpoint','geometry_scrambled','measured_reference','hold','demonstration']
NAMES=['AB','BA']

def save(p,x):
    p=Path(p);tmp=p.with_suffix('.part');tmp.write_text(json.dumps(x,indent=2,allow_nan=False));tmp.replace(p)

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def register(root):
    root.mkdir(exist_ok=True,parents=True);rng=np.random.default_rng(294602)
    cases=[]
    for split,suites,natives in [('train',['spatial','object','goal'],[4,27]),('validation',['spatial','object','goal'],[12]),('test',['90','10'],[6,32])]:
        for si,suite in enumerate(suites):
            ids=list(range(10)) if split=='train' else [0,2,4,6,8] if split=='validation' else [10,20,29,44,46,77,81,83] if suite=='90' else [0,1,3,4,5,6,8,9]
            for k,task in enumerate(ids):
                for j,init in enumerate(natives):
                    t=rng.uniform(0,2*np.pi);vertical=rng.uniform(.25,.65)*(-1 if rng.random()<.5 else 1)
                    a=np.array([np.cos(t),np.sin(t),vertical]);a/=np.linalg.norm(a)
                    b=np.array([-np.sin(t),np.cos(t),rng.uniform(-.55,.55)]);b-=b@a*a;b/=np.linalg.norm(b)
                    a*=rng.uniform(.030,.046);b*=rng.uniform(.030,.046)
                    family=('loop','excursions')[(k+j+si)%2]
                    warm=rng.uniform([-.22,-.22,.02],[.22,.22,.19],size=(3,3))
                    cases.append(dict(key=f'{split}_{suite}_t{task:02d}_i{init:02d}',split=split,suite=suite,task=task,init=init,family=family,a=a.tolist(),b=b.tolist(),jaw_corner=int(rng.integers(3)),warm=warm.tolist()))
    d=dict(cases=cases,arms=ARMS,source_counts=[60,15],test_starts=32,prompt='A physical reference video sampled every tick. Both orders are acquired independently from the same native start; for policy input, the final resting video frame is explicitly shared. No reference measured robot state, source command labels, task ID, preferred route ID or simulator objects may enter learned controllers. Measured current proprioception and the previous issued command are available. The labeled measured-reference ceiling is separate.',motor='Three-dimensional end-effector translation plus a timed, sometimes stationary, gripper. Two held-out orders share their corners and endpoints. Loop: 0,A,A+B,B,0 vs 0,B,A+B,A,0. Excursions: 0,A,0,B,0 vs 0,B,0,A,0. 12 controls per phase, then 16 additional controls settling to the same anchor, total 64; orientation commands zero. Source demonstration uses observed end-effector position to generate these inputs. Propagate no hidden state across forks.',
           endpoints='Report all starts and a predetermined physically endpoint-matched subset: final inter-order hand distance <=2 mm, unsigned jaw gap difference <=2 mm and exterior RGB MAE <=1.0 on 0–255 at 96px. Middle route separation must exceed 15 mm in mean XYZ between frames 6..42 for an informative order pair. Changes to the physical scene are retained. Do not create a matched endpoint by resetting a trajectory midway.',
           outcomes='Primary route-following: hand RMSE across all native ticks including settlement. Primary order effect: among genuinely endpoint-matched, separated pairs, mean hand RMSE for own vs other reference, and fraction of two actual trials at a start preferentially matching the prompted order. Report errors every tick, early/middle/terminal, jaw RMSE, angular error, whole-route success (all four corner positions within 12mm and final hand/jaw each within 5mm), final hit, normal task success, same-state shared prefixes; macros and task-cluster paired intervals. Test six- and eight-millimeter and separate jaw timing visibly.',
           controls='One frozen direct fixed-waypoint controller, same-width learned sequence-direct vs full-dimensional geometry controllers, within-start opposite-goal prompt, endpoint-only and order-erased temporal prompt, stationary, exact demonstration and explicitly privileged measured-route ceiling; archive any violations of comparator architecture assumptions. Matched one observed camera/proprio per control and same issued-control count. Visual order intervention available from the same initial anchor; semantic LIBERO task completion is a separate diagnostic.')
    f=root/'protocol.json'
    if f.exists():assert json.loads(f.read_text())==d
    else:save(f,d)
if __name__=='__main__':register(Path(sys.argv[1]))
