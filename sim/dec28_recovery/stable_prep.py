from pathlib import Path
from hashlib import sha256
import sys,shutil,json
import numpy as np
from destination import TwoPlates,PLATES
def prepare(root):
    env=TwoPlates(root/'destination/states');env.reset_layout(8,0)
    canonical=np.stack([env.sim.data.get_joint_qpos(env.joint(n)).copy()[2:]for n in PLATES]);env.env.close()
    for label in ['affected_replay','fresh_plates']:
        sub=root/label;dst=sub/'destination';folder=dst/'states';folder.mkdir(exist_ok=True,parents=True)
        for p in ['table_calibration.npz','reference_v2.npz']:shutil.copy2(root/'destination'/p,dst/p)
        shutil.copy2(root/'relative.npz',sub/'relative.npz');np.save(dst/'reference_pose.npy',canonical)
        if label=='affected_replay':shutil.copy2(root/'destination/states/base_states.npy',folder/'base_states.npy')
        else:
            env=TwoPlates(folder);states=[]
            for i in range(8):
                env.env.seed(120600+i);np.random.seed(120600+i);env.env.reset();states.append(env.env.get_sim_state().copy())
            env.env.close();np.save(folder/'base_states.npy',states)
            prev=np.load(root/'destination/states/base_states.npy')
            seen={sha256(s.tobytes()).digest()for s in prev};assert all(sha256(v.tobytes()).digest()not in seen for v in states)
            (dst/'fresh_receipt.json').write_text(json.dumps([dict(seed=120600+i,hash=sha256(s.tobytes()).hexdigest())for i,s in enumerate(states)],indent=2))
    print('source observed tabletop joint z, quaternion',canonical,flush=True)
if __name__=='__main__':prepare(Path(sys.argv[1]))
