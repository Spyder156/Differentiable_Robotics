"""Measure the value of a locked geometric decision by executing both futures on new tasks."""
import json,sys
from pathlib import Path

def register(root):
    primary=json.loads((root/'protocol.json').read_text())
    cases=[c for c in primary['cases'] if c['split']=='test' and c['init'] in (9,27) and
       (c['suite'] not in ('spatial','object') or c['condition']==('clean' if c['init']==9 else 'force'))]
    assert len(cases)==24
    spec=dict(cases=cases,choices='Four source-independent quantile-selected opportunities on each fixed6 path when duration permits. The short disturbed cases also include the predeclared post-force opportunity. No learned score selects a probe.',
       primary='Prospective geometric credit on twelve independent task identities. Both physical futures are run for each identical prefix, using the same released motor and common noise. Compare fully trained prefix_turn against stop-gradient and within-source-case shuffled credit; compare to an unrestricted direct gate, always early, always late and the equally likely blind choice. Report number of terminal changes and realized utility/regret for all. Held-out validation is never reused for this test.',
       separation='Fixed-reference branch pairs measure credit at shared states. Full policy rollout outcomes separately test the distribution each clock creates. There is no model selection using either held-out result.')
    p=root/'credit_protocol.json'
    if p.exists():assert json.loads(p.read_text())==spec
    else:p.write_text(json.dumps(spec,indent=2))
def collect(root,socket,shard,shards):
    from multiprocessing.connection import Client
    import torch
    from records import Sim,reference,fork,load_camera
    assert (root/'fit.lock.json').is_file()
    cases=json.loads((root/'credit_protocol.json').read_text())['cases'][shard::shards]
    out=root/'credit_test'
    for group in ('reference','forks'):(out/group).mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2);cam=load_camera(root)
    sim=Sim(port=23931+shard,server=str(root/'code/server.py'),log=str(root/f'credit_sim_{shard}.log'))
    try:
        with Client(socket,family='AF_UNIX') as conn:
            for c in cases:
                reference(out,c,sim,conn,cam);fork(out,c,sim,conn,cam)
            conn.send(None)
    finally:sim.close()
    (root/f'credit_{shard}.complete').write_text('All registered new-task physical forks complete.\n')
if __name__=='__main__':
    if sys.argv[1]=='register':register(Path(sys.argv[2]))
    else:collect(Path(sys.argv[2]),sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
