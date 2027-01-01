"""Freeze frame/chunk scheduled comparisons independently of arrival of physical endpoints."""
import json
from native_roster import H
from native_plan import save

def main():
    n=H/'native';s=json.loads((n/'roster.json').read_text());cs=s['nominal'];v=[]
    for seed in (11,22,33):
        for recipe in ('frame','chunk'):
            v.append(dict(tag=f'weight_{recipe}_{seed}_5400_pinned',kind='intention',seed=seed,budget=5400,study='weight',schedule='pinned',model_path=f'weighting/{recipe}/intention_{seed}_5400.pt',reference='intention_11_5400_geometry',cases=[c['id'] for c in cs],prior='Use the same teacher times on this same initial state for both independent fits. In any teacher block without a realized second launch before termination use phase10 throughout that block and require geometry bounds 5..15; every block starts at zero. No online untrained weighting head is used.'))
    print(save(n/'secondary.json',dict(variants=v,study='480 additional physical trajectories from equal-data frame vs equal-chunk losses across three converged source fits. Same frozen token per episode when it first opens, same ability to use live camera; weights differ between the two recipes. Only teacher timing is transferred across fits.')))
if __name__=='__main__':main()
