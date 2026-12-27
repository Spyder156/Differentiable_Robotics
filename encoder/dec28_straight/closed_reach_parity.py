"""Check the registered online selector against its previously sealed offline costs."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np
from closed_reach import Servo


def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()


def run(root):
    here=root/'closed_reach';old=root/'offgrid';prior=json.loads((root.parent/'dec28_clock/continuous/protocol.json').read_text());plan=json.loads((here/'protocol.json').read_text())
    results={};presealed=old/'blind_costs.npz';keys=[r['key'] for r in prior['cases']]
    with np.load(here/'bank.npz') as bank,np.load(presealed) as costs:
        for enc in ('dino','inertia'):
            world=Servo(bank[enc+'_starts'],bank[enc+'_effects'],plan['commands_xy'])
            saved=costs[enc+'_white_euclidean_t8__local'];maximum=0;diff=0
            for i,k in enumerate(keys):
                with np.load(old/'features'/(k+'.npz')) as f:z=f[enc].astype(float)
                start=z[0];goals=z[1:].reshape(21,2,-1)[5:,1]
                templates=world.predicted(start)[1:] # the new hold is outside the old 16-way menu
                independent=((goals[:,None]-start-templates)**2).sum(-1)
                maximum=max(maximum,float(np.abs(independent-saved[i]).max()));diff+=int(np.sum(independent.argmin(-1)!=saved[i].argmin(-1)))
            assert diff==0 and maximum<1e-7
            results[enc]=dict(reproduced=16*len(keys),maximum_abs_cost_drift=maximum,changed_argmin=diff)
    out=dict(check='Original 66-start held-out benchmark. This verification does not open any new four-decision outcome.',old_costs=sha(presealed),new_bank=sha(here/'bank.npz'),runtime=sha(Path(__file__).with_name('closed_reach.py')),results=results)
    (here/'selector_parity.json').write_text(json.dumps(out,indent=2));print(results)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)

