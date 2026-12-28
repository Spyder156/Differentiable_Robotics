from pathlib import Path
import json,sys
from hashlib import sha256
import numpy as np
from world import World
r=Path(sys.argv[1]);folder=r/'test_states';folder.mkdir(exist_ok=True)
env=World(folder)
try:
    states=[]
    for g in range(10):
        env.env.seed(112800+g);np.random.seed(112800+g);env.env.reset();states.append(env.env.get_sim_state().copy())
    states=np.stack(states)
    ref={sha256(v.tobytes()).digest()for v in np.load(r/'source/base_states.npy')}
    assert len({sha256(v.tobytes()).digest()for v in states})==10
    assert not any(sha256(v.tobytes()).digest() in ref for v in states)
    np.save(folder/'base_states.npy',states);(folder/'layout_receipt.json').write_text(json.dumps([dict(group=j,seed=112800+j,digest=sha256(v.tobytes()).hexdigest())for j,v in enumerate(states)],indent=2))
finally:env.env.close()
