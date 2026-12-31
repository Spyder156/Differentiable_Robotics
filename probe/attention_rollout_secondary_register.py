"""Freeze common-position native replication before seeing target rewards."""
from pathlib import Path
import json
from attention_rollout_protocol import NATIVE,digest
from attention_rollout_publication import put


def register():
    base=Path(__file__).parent
    lib=NATIVE/'protocol.json';p=json.loads(lib.read_text())
    parent=json.loads((NATIVE/'runtime_lock.json').read_text())['parent']
    arms=['rollingturn_refresh','rollinglatest_refresh']
    jobs=[dict(case=c,arm=a,model='two_11',depth=1,cadence=10) for c in p['live'] for a in arms]
    put(NATIVE/'manifests/rolling.json',dict(group='rolling',stage='live_secondary',jobs=jobs,
        model_sha={'two_11':parent},protocol=digest(lib.read_bytes()),
        producer=digest((base/'attention_rollout_secondary.py').read_bytes()),
        base_driver=digest((base/'attention_rollout_native.py').read_bytes()),
        supervision='Same locked source physical futures, source-validation price only. Direct latest vs signed turn using the last vector from each of three overlapping true camera histories. Both methods physically encode all three causal windows in addition to the standard current inspection. One fresh pi call each complete 40 at 4/14/24/34, independent of terminal results.'))


if __name__=='__main__':
    register()
