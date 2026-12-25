"""Compare legacy action/state records and an independent zero-adaptation rollout."""
import json
from pathlib import Path
import numpy as np

if __name__ == '__main__':
    root=Path('/workspace/aktok/multichunk')
    records=[]
    for suite in ('spatial','object','goal'):
        stem=f'{suite}_t00_i00'
        with np.load(root/f'legacy_root/sim_eval/anchor_reference_{suite}_t0_ep0.npz') as old, np.load(root/f'native/reference/anchor_reference/traces/{stem}.npz') as adapter, np.load(root/f'native/reference/zero_adapter_reference/traces/{stem}.npz') as zero:
            when=adapter['frame_steps'][:-1]
            row=dict(suite=suite,task=0,init=0,legacy_steps=len(old['actions']),native_steps=len(adapter['action']),
                     zero_steps=len(zero['action']),legacy_success=bool(old['success']),adapter_success=bool(adapter['success']),
                     zero_success=bool(zero['success']),identical_actions=bool(np.array_equal(old['actions'],adapter['action'])),
                     identical_states=bool(np.array_equal(old['states'],adapter['state'])),identical_frames=bool(np.array_equal(old['frames'][when//4],adapter['rgb'][:-1])),
                     zero_same_observation_action_max=float(zero['shadow_error'].max()),
                     zero_same_observation_action_mean=float(zero['shadow_error'].mean()))
            records.append(row)
    p=root/'native/reference/parity.json';p.write_text(json.dumps(records,indent=2))
    print(p.read_text())
    if not all(r['identical_actions'] and r['identical_frames'] and r['identical_states'] for r in records):
        raise ValueError('Stock causal adapter diverged from original')
