"""Compare policies to the entire fixed dose menu at identical enrolled starts."""
import json,sys
from collections import defaultdict
from pathlib import Path
import numpy as np
from score import sha
def main(folder):
    res={}
    for split in ('test','repeat'):
        rr=json.loads((folder/f'{split}_scores.json').read_text())['rows'];groups=defaultdict(list);strict=0
        for row in rr:
            key=f"{row['suite']}_t{row['task']:02d}_i{row['init']}";rdir=folder/split/str(row['seed']);physical=[];fingerprints=[]
            for arm in ('0','0.5','1'):
                p=rdir/f'{key}_{arm}.npz'
                with np.load(p) as z:
                    seq=z['actions'];idx=np.arange(len(seq));assert np.array_equal(seq,z['issued'][idx//8,idx%8]) and np.array_equal(z['starts'],idx[::8])
                    physical.append(int(z['goal']));fingerprints.append((z['initial'].tolist(),str(z['prefix_sha']),str(z['command_sha']),str(z['decision_fingerprint'])))
            strict+=int(all(v==fingerprints[0] for v in fingerprints) and row['pivot_prefix_exact'])
            groups[row['suite'],row['seed']].append((row,physical))
        result={}
        for sp in ('familiar','held'):
            cells=[v for (su,se),v in groups.items() if (su=='10')==(sp=='held')]
            pairs=[r for group in cells for r in group];y=np.array([p for _,p in pairs])
            obj=dict(n=len(y),constant_goals=y.sum(0).tolist(),hindsight_best_constant_per_episode=int(y.max(1).sum()))
            if split=='test':
                for arm in ('context','plan'):
                    expected=0.; correct=0
                    for g in cells:
                        dist=np.bincount([round(2*((row['arms'][arm]['selected'] or [0])[0])) for row,_ in g],minlength=3)/len(g)
                        expected+=float(np.array([p for _,p in g]).sum(0)@dist)
                        correct+=sum((p[round(2*((r['arms'][arm]['selected'] or [0])[0]))]==r['arms'][arm]['goal']) for r,p in g)
                    obj[arm]={'suite_seed_matched_random_expected':expected,'matching_selected_goal':int(correct),'live_goals':sum(r['arms'][arm]['goal'] for r,_ in pairs)}
            result[sp]=obj
        res[split]=dict(strict_reset_sensors_commands= strict,panels=result)
    path=folder/'dose_scores.json';path.write_text(json.dumps(res,indent=2)+'\n')
    (folder/'dose_verified.json').write_text(json.dumps(dict(added_trials=168,sha=sha(path)))+'\n')
if __name__=='__main__':main(Path(sys.argv[1]))
