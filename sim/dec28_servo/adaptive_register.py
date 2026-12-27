"""Register the independent online-Jacobian test before viewing the first goal-servo scores."""
from pathlib import Path
from hashlib import sha256
import io,json,sys,tarfile
import numpy as np
from protocol import ACTIONS,FAMILIES,sha,save


ARMS=('global_static','local_static','local_online','local_online_half','global_online','raw_direct','hold','oracle')


def run(hdd):
    study=hdd/'dec28_servo';out=study/'adaptive';out.mkdir(exist_ok=True);r=np.random.default_rng(520831)
    cf=json.loads((hdd/'dec28_straight/counterfactual/protocol.json').read_text());source=[s for s in cf['rows'] if s['split']=='train']
    tasks=[('90',i) for i in [10,20,29,44,46,77,81,83]]+[('10',i) for i in [0,1,3,4,5,6,8,9]]
    cases=[];prefixes={}
    with tarfile.open(hdd/'dec28_straight/episodes.tar') as tar:
        for panel,init in [('independent',31),('replication',48)]:
            for suite,task in tasks:
                s=source[r.integers(len(source))];n=int(r.integers(16,37));fname=s['donor']
                with np.load(io.BytesIO(tar.extractfile('episodes/'+fname).read())) as f:prefix=f['a'][:n].astype('float32')
                a=int(r.choice([2,3,4,5]));rev={2:3,3:2,4:5,5:4}[a];b=int(r.choice([i for i in (2,3,4,5) if i not in (a,rev)]))
                goals=dict(zip(FAMILIES,[[a]*4,[a,a,b,b],[a,a,rev,b],[a,6,1,1],[1,1,a,b]]))
                for plant in ('normal','anisotropic'):
                    key=f'{panel}_{suite}_t{task:02d}_i{init:02d}_{plant}'
                    cases.append(dict(key=key,suite=suite,task=task,init=init,panel=panel,donor=fname,history_ticks=n+4,plant=plant,goal_sequences=goals))
                    prefixes[key]=np.concatenate([prefix,np.repeat(ACTIONS[:1],4,axis=0)])
    np.savez(out/'prefix_commands.npz',**prefixes)
    d=dict(cases=cases,arms=ARMS,actions=ACTIONS.tolist(),prefixes_sha=sha(out/'prefix_commands.npz'),primary_sha=sha(study/'launch.json'),register_sha=sha(Path(__file__)),
       population='Sixteen task IDs from the primary study, 2 fresh starts 31/48 × 2 physically different actuators. Five goal images each, four calls and sixteen native controls for each of eight policies. Only original source features and motor calibration may enter training or model selection. No new project task names are claimed.',
       actuator='Normal or hidden axis-dependent gain after the common predecision prefix. x*=1.65, y*=0.55, z*=1.25, jaw unchanged. Partners share identical starts and the same underlying command sequence; each regime generates its own physically attainable target image. Actors see only their issued primitive ID and exterior images. They receive no gain, actual warped action, task name, velocity, robot state, goal-state vector or simulator candidate endpoint.',
       fit='Within the frozen raw-DINO motor frame, fit local source-neighbor templates using 240 states × seven constant four/eight-step commands. Select k from 4,16,64,240 by 60-state validation error. The source control basis is [0.25 bias, signed XYZ command/.18, jaw-close]. A real observed innovation updates the response by a rank-one regularized Jacobian correction. Candidate strengths 0,.25,.5,.75,1 selected by source-only error on repeated next-command changes and counterfactual alternatives at the same validation state. A fixed strength 0.5 arm avoids disguising a null result if validation selects zero. The same local motor template and solver without corrections is the primary comparator. Global/static, global/online, direct inverse, hold and demonstrated oracle are controls.',
       endpoints='Primary local calibrated strength minus local static: physical hit with hand XYZ and jaw each within 5 mm; task bootstrap over 16 IDs with every nested case grouped. Report normal vs distorted; independent vs replication, nontrivial targets, continuous XYZ/jaw errors, same physical 3/3 and 8/8 checks. Receipt physical reference must reproduce exactly. Report whether feedback changed the next command, and observed next visual displacement prediction error; support disjoint physical endpoints from primary study.',
       scope='Additional fully prospective independent native experiment designed from source dynamics before examining primary test scores. No new pod; launch after main and penalty condition on each lane.')
    path=out/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==json.loads(json.dumps(d))
    else:save(path,d)


if __name__=='__main__':run(Path(sys.argv[1]))
