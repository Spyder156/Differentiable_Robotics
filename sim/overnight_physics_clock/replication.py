"""Register a new suite and test whether state-specific timing beats its own duration distribution."""
import json,sys,time
from pathlib import Path
BASE=Path('/media/raghav/HardDrive1/ActionTokenisation')
METHODS=('prefix_turn','prefix_direct','fixed6','full10','fixed_early','fixed_late','physical_turn','physical_direct','yoked_turn')
STARTS=(2,13,24,35,47)
def register(root):
    old=json.loads((root/'protocol.json').read_text())
    words=json.loads((BASE/'dec29_path_actor/transfer/native_language.json').read_text())['goal']
    assert not set(words)&{x['instruction'] for x in old['cases']}
    cases=[dict(suite='goal',task=k,init=i,condition='clean',split='replication',instruction=w,id=f'goal_t{k:02}_i{i:02}_clean')
           for k,w in enumerate(words) for i in STARTS]
    spec=dict(cases=cases,methods=METHODS,
        primary='Locked source-trained prefix_turn vs prefix_direct and fixed6 on every task in an entirely unused suite, 5 fresh starts each. Keep the models, preprocessing and selection frozen through replication.',
        cadence='Each schedule other than full10 issues two plans per completed twelve commands. Fixed early and fixed late test which unconditional ordering works. Yoked turn replays the sequence of early/late decisions made by the already locked prefix_turn policy on the next initial state of the same task in cyclic source-independent order. Repeat that donor sequence if its episode ends sooner. The donor is a different physical rollout, with no current-case outcome or future sensor provided to this controller.',
        exposure='All ten language strings are absent from the clock training, validation and primary test roster. The released motor and original frozen visual encoder may have seen the underlying tasks. This panel addresses transfer of the clock.',
        seeds='The primary three-checkpoint ensembles are reused byte for byte. No additional fits.')
    dest=root/'replication_protocol.json'
    if dest.exists():assert json.loads(dest.read_text())==json.loads(json.dumps(spec))
    else:dest.write_text(json.dumps(spec,indent=2))
def run(root,socket,shard,shards):
    import torch
    from multiprocessing.connection import Client
    import numpy as np
    from records import Sim,load_camera
    from rollout import execute,Rules
    cases=json.loads((root/'replication_protocol.json').read_text())['cases']
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');cam=load_camera(root)
    sim=Sim(port=23891+shard,server=str(root/'code/server.py'),log=str(root/f'replication_sim_{shard}.log'))
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for name in METHODS:
                folder=root/'replication'/name;folder.mkdir(parents=True,exist_ok=True);rule=Rules(root,name)
                for c in cases[shard::shards]:
                    schedule=None
                    if name=='yoked_turn':
                        donor=STARTS[(STARTS.index(c['init'])+1)%len(STARTS)]
                        path=root/'replication/prefix_turn'/f"goal_t{c['task']:02}_i{donor:02}_clean.npz"
                        while not path.exists():time.sleep(5)
                        with np.load(path) as f:
                            cut=set(f['cuts'].tolist());n=int(f['steps'])
                            schedule=[2 if t+2 in cut else 10 for t in range(0,n-11,12)]
                        if not schedule:raise ValueError('Donor ended before its first full block')
                    execute(root,c,name,sim,conn,cam,rule,group='replication',schedule=schedule)
                del rule;torch.cuda.empty_cache()
            conn.send(None)
    finally:sim.close()
    (root/f'replication_{shard}.complete').write_text('Full unused suite completed.\n')
if __name__=='__main__':
    if sys.argv[1]=='register':register(Path(sys.argv[2]))
    else:run(Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
