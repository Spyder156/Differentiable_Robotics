"""Verify native control frequency and demonstration timestamp spacing, then refit using their true units."""
import hashlib,json,shutil,sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np

MODES=('prefix_turn','prefix_direct','physical_turn','physical_direct')
def register(root):
    import pyarrow.parquet as pq
    base=Path('/media/raghav/HardDrive1/ActionTokenisation/data/libero_subset');meta=base/'meta/info.json'
    rate=json.loads(meta.read_text())['fps'];files=sorted((base/'data').glob('*/*.parquet'))
    selected=[files[i] for i in np.linspace(0,len(files)-1,12,dtype=int)];checks={}
    for f in selected:
        ts=pq.read_table(f,columns=['timestamp'])['timestamp'].to_numpy()
        assert np.allclose(np.diff(ts),1/rate,rtol=.00015,atol=.00001)
        checks[f.name]=dict(n=len(ts),median_seconds=float(np.median(np.diff(ts))))
    d=dict(demo_hz=rate,metadata_sha256=hashlib.sha256(meta.read_bytes()).hexdigest(),archived_timestamp_checks=checks,
        native='Read the real simulator control_freq on each trajectory, independently. It was 20 Hz on the registered smoke check.',
        original='The first source clock used a nominal demo rate of 20 Hz. Its frozen checkpoints and results are kept under their original names.')
    primary=json.loads((root/'credit_protocol.json').read_text())['cases']
    fresh=json.loads((root/'active_protocol.json').read_text())['test'];new=[c for c in fresh if c['init']==7];assert len(new)==14
    spec=dict(modes=MODES,comparison=primary,new=new,
        fit='Only replace the assumed demonstration source timebase with its verified rate. Native source times remain measured at 20 Hz. Same 318 demonstrations, 52 native source references, 208 native fork pairs, 12 source validation references, source normalization, initial seeds, update schedule, ordered motor targets and geometric and direct heads.',
        physical='All four corrected models run on the 24 predeclared common test starts for a paired comparison to their original clocks. Both corrected prefix controls and the original direct control also run on 14 fresh starts from the separately registered active panel. No result from either physical cohort selects a corrected checkpoint.')
    for name,data in [('demo_timing.json',d),('time_protocol.json',spec)]:
        p=root/name
        if p.exists():assert json.loads(p.read_text())==json.loads(json.dumps(data))
        else:p.write_text(json.dumps(data,indent=2))
def fit(root):
    import torch
    from dataset import partition,read_ref,source_demos,forks
    from train import train_one,collate,pretrain,document
    torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');torch.cuda.set_per_process_memory_fraction(.09)
    base=root/'time_fit';md=base/'models';md.mkdir(parents=True,exist_ok=True)
    s=dict(np.load(root/'models/statistics.npz'));shutil.copyfile(root/'models/statistics.npz',md/'statistics.npz')
    lock=json.loads((root/'fit.lock.json').read_text());a=SimpleNamespace(**lock['args']);cases=partition(root)
    refs={c['id']:read_ref(root/'reference'/(c['id']+'.npz')) for spl in ('train','val') for c in cases[spl]}
    src=[refs[c['id']] for c in cases['train']];rows={s0:forks(root,refs,cases[s0],s) for s0 in ('train','val')}
    demos=source_demos(root,cases['train']);assert {v['rate'] for v in demos}=={10.} and {float(v['rate']) for v in src}=={20.}
    tr,va=[collate(rows[k]) for k in ('train','val')];y=tr[-1].cpu().numpy();scale=max(.05,float(np.sqrt(np.mean(y**2))))
    group=np.asarray([r['case'] for r in rows['train']]);files=[]
    for seed in (11,22,33):
        for mode in MODES:
            init=pretrain(base,demos+src,s,seed,mode,a)
            train_one(base,mode,seed,init,tr,va,y,scale,a,group);files.append(md/f'{mode}_s{seed}.pt')
    document(base/'fit.lock.json',dict(seeds=[11,22,33],modes=list(MODES),demo_hz=10,native_hz=20,
        sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files+[md/'statistics.npz']}))

def deploy(root,sock,shard,shards):
    import torch
    from multiprocessing.connection import Client
    from records import Sim,load_camera
    from rollout import Rules,execute
    protocol=json.loads((root/'time_protocol.json').read_text());torch.set_num_threads(2);torch.set_float32_matmul_precision('highest');cam=load_camera(root)
    sim=Sim(port=24621+shard,server=str(root/'code/server.py'),log=str(root/f'time_sim_{shard}.log'))
    try:
        with Client(sock,family='AF_UNIX') as conn:
            for panel in ('comparison','new'):
                designs=[('measured',k) for k in (MODES if panel=='comparison' else ('prefix_turn','prefix_direct'))]
                if panel=='new':designs.append(('nominal','prefix_direct'))
                for label,k in designs:
                    rule=Rules(root/'time_fit' if label=='measured' else root,k);group=f'time_rollout/{panel}/{label}'
                    (root/group/k).mkdir(exist_ok=True,parents=True)
                    for c in protocol[panel][shard::shards]:execute(root,c,k,sim,conn,cam,rule,group=group)
                    del rule;torch.cuda.empty_cache()
            conn.send(None)
    finally:sim.close()
    (root/f'time_eval_{shard}.complete').write_text('Calibrated timestamp trials complete.\n')
if __name__=='__main__':
    r=Path(sys.argv[2])
    if sys.argv[1]=='register':register(r)
    elif sys.argv[1]=='fit':fit(r)
    else:deploy(r,sys.argv[3],int(sys.argv[4]),int(sys.argv[5]))
