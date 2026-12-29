"""Precommit the subsidiary on-policy source intervention on each trained timing actor."""
from pathlib import Path
from argparse import ArgumentParser
from datetime import datetime,timezone
import json
from protocol import sha,write


def register(root,models):
    source=json.loads((root/'protocol.json').read_text())
    for mode in ('turn','direct'):
        dest=root/'own'/mode;parent=models/(mode+'_11.pt');assert parent.is_file()
        rows=[r for r in source['rows'] if r['wave']==1];assert len(rows)==18
        spec=dict(root_source_protocol=sha(root/'protocol.json'),base_mode=mode,base_weights=sha(parent),rows=rows,
            purpose='Secondary native task-return learning on each actual independently fitted 1,800-update motor. At every non-intervention block, preserve the motor’s own original learned allocation, including after the fork. In the selected block force the two actual second launches at the same clock opportunity vs age15.',
            comparison='Compare the updated clock to the same full actor before the outcome update. Preserve the existing geometric vs direct readout, all sensor fusion and action motor weights, and its original offset at initialization (no recentering). Follow the primary expected native goal objective, KL coefficient, update grid and held-layout selection. If a source fit has zero informative outcomes require zero parameter change. Distinct actors may encounter different states or selected opportunities on the same layout.',
            target='Same prospective balanced 8 cases at init12, comparison to each immutable original actor, if native infrastructure is available after all required parent cohorts. No heldout outcome is consulted during fitting or allocation. If these deployments are infeasible, report measured source-validation physical forks separately.')
        write(dest/'protocol.json',spec,True)
        if not (dest/'protocol_lock.json').is_file():
            write(dest/'protocol_lock.json',dict(sha256=sha(dest/'protocol.json'),sealed=datetime.now(timezone.utc).isoformat()),True)

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('root',type=Path);p.add_argument('models',type=Path);a=p.parse_args();register(a.root,a.models)
