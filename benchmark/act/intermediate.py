"""The source-triggered, unchanged 10,000-step geometric motor under periodic openings."""
from pathlib import Path
import torch
from fit import R,dump,sha
from engine import load,read,wait
from physical import init_pool,collect
def main():
    dest=R/'intermediate_timing'
    for folder in ('profiles','runs','logs'):(dest/folder).mkdir(exist_ok=True,parents=True)
    wait(R/'profiles/inference_cost.json')
    torch.set_num_threads(1);torch.backends.cuda.matmul.allow_tf32=False
    roster=read(R/'registry/held.json')['cases'];goals=read(R/'stats.json')['goals'];path=R/'models/geometry_return_10000.pt'
    lock=dict(checkpoint=sha(path),roster=sha(R/'registry/held.json'),protocol=sha(dest/'code/intermediate_protocol.json'),count=80)
    if (dest/'weight_lock.json').exists():assert read(dest/'weight_lock.json')==lock
    else:dump(dest/'weight_lock.json',lock)
    m=load(path);pool,engines=init_pool(8,base_port=33860,evidence_root=dest)
    try:
        for i in range(0,80,8):
            if (R/'drain').exists():raise SystemExit('scoped drain')
            out=dest/'runs';cs=[c for c in roster[i:i+8] if not (out/(c['id']+'.json')).exists()]
            if cs:collect(m,cs,engines[:len(cs)],pool,1,'geometry_fixed10_10k',out,lock['checkpoint'],goals,force_fixed=True)
        dump(dest/'native_complete.json',dict(held=80))
    finally:list(pool.map(lambda s:s.close(),engines));pool.shutdown()
if __name__=='__main__':main()
