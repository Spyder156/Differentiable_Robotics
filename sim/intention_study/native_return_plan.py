"""Enroll whole-trajectory return versus matched imitation comparison before any adapted tests."""
import json
from native_roster import H
from native_plan import save

def main():
    n=H/'native';cases=json.loads((n/'roster.json').read_text())['nominal'];ids=[c['id'] for c in cases if not c['source_reward_task']]+[c['id'] for c in cases if c['source_reward_task']];v=[]
    for name,seed in [('return_prior',11)]+[(f'return_{method}_{seed}',seed) for seed in (11,22,33) for method in ('pg','bc')]:
        v.append(dict(tag=name,kind='intention',seed=seed,budget=300,study='return',schedule='fixed',model_path=f'return/models/{name}.pt',cases=ids,required_siblings=[] if name=='return_prior' else [f'return/models/return_{m}_{seed}.json' for m in ('pg','bc')]))
    print(save(n/'return_panels.json',dict(variants=v,reference='return_prior uses the same frozen 300-update seed11 executor/issuer serialization/inference as both adaptations. Each branch uses deterministic mean and cadence10. Both adaptation checkpoint receipts of a given seed precede its first final exposure.',n=560)))
if __name__=='__main__':main()
