"""Freeze capacity-prioritized checkpoints and group-balanced native case order before outcomes."""
import hashlib,json
from pathlib import Path
from native_roster import H

def save(path,val):
    raw=(json.dumps(val,indent=2,sort_keys=True)+'\n').encode();path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():assert path.read_bytes()==raw
    else:path.write_bytes(raw)
    return hashlib.sha256(raw).hexdigest()

def main():
    root=H/'native';base=json.loads((root/'roster.json').read_text());cases=base['nominal'];variants=[]
    for seed,budget in [(11,5400),(11,300),(11,1800),(22,5400),(33,5400)]:
        for schedule in ('fixed','geometry'):
            for kind in ('command','intention'):
                variants.append(dict(tag=f'{kind}_{seed}_{budget}_{schedule}',kind=kind,seed=seed,budget=budget,schedule=schedule,study='nominal',cases=[c['id'] for c in cases]))
    for t in (15,75):
        for depth in ('previous','sham','zero'):
            variants.append(dict(tag=f'swap_{depth}_t{t}',kind='intention',seed=11,budget=5400,schedule='fixed',study='swap',at=t,override=depth,reference='intention_11_5400_fixed',cases=[c['id'] for c in cases]))
    child=dict(variants=variants,checksums='A model path becomes physically eligible only after its corresponding source-training receipt matches the actual .pt SHA-256 and both action modes match exactly. No target result selects a model.',main='Three independent mature 5400-update fits, four physical policies each on 80 cases. 300 and 1800 additional budget checkpoints for seed11 on all80; mixed available scheduling is by frozen registration only. Actual split phases recorded per case. Physical cameras and native limits shared across all arms.',swaps='Separate 480 actual trajectories: previous own intention / same active / zero, two event times, all 80, mature seed11. Replay the actual nominal command prefix for the selected case and measure candidate physics, both camera hashes and robot state; compare all starts and strict reached. Switch at t15/t75, use its own t0/t60 former code, hold until t20/t80.',total=80*len(variants),adaptations='Separately fitted terminal-only or matched imitation deterministic actors use the same 80 nominal starts; give 44 reward-held cases priority followed by 36 reward-trained task identities on equally fresh layouts. All learned curves keep their prospective groups separate.')
    print('planned',child['total'],save(root/'panels.json',child))

if __name__=='__main__':main()
