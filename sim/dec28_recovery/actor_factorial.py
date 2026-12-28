"""Disentangle training on real occlusions and causal memory at common actor weights."""
from pathlib import Path
import json,sys
import numpy as np
from validate import stats
def run(root):
    base=root/'validation_v2';alt=root/'validation_factorial';folders={'static_net_no_memory':alt/'v1_nomemory','static_net_memory':alt/'v1_memory','onpolicy_net_no_memory':alt/'v2_nomemory','onpolicy_net_memory':base/'relative','onpolicy_net_frozen':base/'relative_stale'}
    records={k:stats(p)for k,p in folders.items()};assert all(v['n']==64 and v['physical_histories']==32 for v in records.values());assert len({tuple(v['digests'])for v in records.values()})==1
    (root/'actor_factorial.json').write_text(json.dumps(records,indent=2))
if __name__=='__main__':run(Path(sys.argv[1]))
