import json
from pathlib import Path
import numpy as np

h=Path('/media/raghav/HardDrive1/ActionTokenisation');dst=h/'continuity_foundation'
src=h/'dec29_path_clock';old=json.loads((h/'dec28_clock/protocol.json').read_text())
roster=[]
for initial in (12,26,45):
    roster.extend(dict(suite='10',task=i,init=initial) for i in range(10))
    if initial!=45:
        roster.extend(dict(suite=k,task=t,init=initial) for k,t in [('object',6),('object',8),('spatial',7),('spatial',9)])
spec=dict(roster=roster,modes=['fixed6','geo','raw_geometry','ema_geometry','adaptive_geometry','adaptive_direct'],
  primary='Complete all ten official LIBERO-10 tasks, three new initial indices each (30). Equal motor: released pi0.5 LIBERO, 10 denoising steps, original exterior + wrist cameras each plan. Two calls per 12 controls in each complete block. Score native terminal success. Compare adaptive vs always-smoothed camera and adaptive vs original full raw geometry. Compare to fixed6, published GeoAAC at matched budget and matched adaptive direct. No tuning on long task outcomes.',
  secondary='Four previously examined short task identities, two new initial indices each; one 6.5cm target displacement during approach following the previously registered trigger. Counts are descriptive with eight paired trials.',
  conditioning='80 source examples, 16 separate validation examples, source fixed median threshold, three seeds. Each new learned clock receives same goal+open-loop plan and normalized vision+proprio+previous command. At block phase 2 it chooses to query immediately or at phase 10. Fixed always at 6 and GeoAAC chooses issued-plan length clipped to [2,10].',
  changes='Causal EMA alpha .25 on the eight observed history frames, anchored at the oldest cached frame. Only clock visual representation is filtered. The adaptive model can restore elements of the same-step residual using a learned per-patch gate conditioned on that residual and current sensed state/history of command. Stock motor images remain current in all arms.',
  budgets='No conditioning on hidden state or future at decision time. Simulator predicates are post-episode diagnostic only. Short-task disturbance code uses privileged state to standardize the externally imposed experimental intervention.',
  population='Clock transfer; released policy training exposure to these tasks is uncontrolled. Conditional paired success and time/calls on mutual successes; cluster intervals by task.')
direct_sensitivity='Before any prospective native rollout: all three original adaptive direct readouts selected initialization on source validation. Retain them and add a separate end-to-end trained adaptive-direct comparator, using the best validation checkpoint from updates 25 through 300.'
(dst/'direct_sensitivity.json').write_text(json.dumps(dict(mode='trained_direct',rationale=direct_sensitivity),indent=2))
p=dst/'live_protocol.json'
if p.exists():assert json.loads(p.read_text())==spec
else:p.write_text(json.dumps(spec,indent=2))
(dst/'protocol.json').write_text(json.dumps({k:old[k] for k in ('geometry_dims','alpha','k_min')},indent=2))
with np.load(src/'inputs.npz') as d:
    mask=d['split']!='test'
    if not (dst/'inputs.npz').exists():
        np.savez_compressed(dst/'inputs.npz',**{k:d[k][mask] for k in d.files})
