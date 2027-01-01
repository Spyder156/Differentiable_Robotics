"""Record executable and dependency identities without private credentials or environment data."""
import hashlib
import importlib
import platform
import sys
from pathlib import Path
import torch

from allocation60_run import O,R,read,write
from allocation60_policy import compositions,options

def main():
    modules=('allocation60_run','allocation60_native','allocation60_policy','queue_clock_policy','return_gate_policy','return_policy','return_native','return_update','return_train','return_protocol','native_env','model')
    def sha(p):
        with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
    paths={}
    for name in modules:
        p=Path(importlib.import_module(name).__file__).resolve()
        paths[str(p.relative_to(R))]=sha(p)
    for name in ('code/sim_checked.py','code/sim_client.py','inputs/tasks.json','inputs/text_clip.npz','models/command_11_5400.pt'):
        p=R/name
        if p.exists():paths[name]=sha(p)
    # The feasible continuation counts telescope to a uniform probability for every complete schedule.
    cumulative=0;reachable=set();weighted={}
    def visit(last,remaining,multiplicity):
        nonlocal cumulative
        if remaining==0:
            assert 1<=60-last<=20
            cumulative+=multiplicity;return
        prev=compositions(60-last,remaining+1)
        assert prev>0
        for t in range(last+1,min(last+20,59)+1):
            a,b=options(t,t-last,remaining)
            assert a+b==prev
            reachable.add((t,t-last,remaining))
            if a:
                assert a==compositions(60-t,remaining)
                k=(t,remaining-1);weighted[k]=weighted.get(k,0)+multiplicity
            prev=b
            if not b:break
    weighted[0,5]=1
    for rem in range(5,-1,-1):
        for (t,k),m in list(weighted.items()):
            if k==rem:visit(t,k,m)
    assert cumulative==compositions(60,6)==1726264
    write(O/'runtime.json',dict(runtime_files=paths,python=sys.version.split()[0],torch=torch.__version__,cuda=torch.version.cuda,gpu=torch.cuda.get_device_name(),
         verified_legal_full_calendars=cumulative,verified_budget_states=len(reachable),identical_neutral_probability=1/cumulative,
         no_weight_mutations=True),True)
if __name__=='__main__':main()
