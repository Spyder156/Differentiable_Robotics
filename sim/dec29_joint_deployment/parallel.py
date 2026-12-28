"""Run a disjoint, prespecified block of the sealed queue on spare resources of the same worker."""
import argparse,json,time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import torch
from deployment import Camera,wave,key
from protocol import sha
from sim_client import Sim

@torch.inference_mode()
def run(root,work,seed,base,parallelism,phase_filter=None,kind_filter=None):
    plan=json.loads((work/'native_protocol.json').read_text())
    lock=json.loads((work/'native_lock.json').read_text())
    assert lock['code']['deployment.py']==sha(work/'code/deployment.py') and lock['protocol']==sha(work/'native_protocol.json')
    cam=Camera(root,work/'tasks.json');sims=[]
    def boot(j):
        return Sim(port=base+j,server=str(work/'code/sim_server.py'),log=str(work/'log'/f'seed{seed}_sim_{j}.log'))
    with ThreadPoolExecutor(max_workers=2*parallelism) as ex:
        try:
            sims=list(ex.map(boot,range(parallelism)))
            for phase in plan['phases']:
                if phase_filter and phase!=phase_filter:continue
                for kind in plan['kinds']:
                    if kind_filter and kind!=kind_filter:continue
                    name=f'{phase}_{kind}_{seed}';assert sha(root/'models'/(name+'.pt'))==lock['trained'][name]
                    assert sha(work/'parity'/(name+'.json'))==lock['parity'][name]
                    todo=[c for c in plan['cases'] if not (work/'records'/(key(c,name)+'.npz')).exists()]
                    print('run',name,len(todo),time.time(),flush=True);net=cam.attach(root,name)
                    wave(root,work,net,cam,sims,ex,todo,name)
                    print('done',name,time.time(),flush=True)
        finally:
            for s in sims:s.close()
    (work/f'seed_{seed}_{phase_filter or "all"}_{kind_filter or "all"}.complete').write_text('ok\n')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('work',type=Path);p.add_argument('seed',type=int);p.add_argument('base',type=int);p.add_argument('parallelism',type=int);p.add_argument('--phase',choices=['frozen','joint']);p.add_argument('--kind',choices=['fixed','direct','geometry']);a=p.parse_args();torch.set_num_threads(1);run(a.root,a.work,a.seed,a.base,a.parallelism,a.phase,a.kind)
