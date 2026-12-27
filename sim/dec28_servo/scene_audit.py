"""Preserve equal weighting by registered task while perturbing whole physical scene or instruction clusters."""
from pathlib import Path
from collections import Counter,defaultdict
import json,sys
import numpy as np
from protocol import save


def main(root):
    m=json.loads((root/'task_metadata.json').read_text());rows=json.loads((root/'physical_rows.json').read_text());tasks=sorted({(r['suite'],r['task']) for r in rows});infos={t:m[t[0]+':'+str(t[1])] for t in tasks};out={}
    rs=defaultdict(list)
    for r in rows:rs[(r['suite'],r['task'])].append(r)
    for a,b in [('raw_metric','raw_euclidean'),('straight_metric','straight_euclidean'),('raw_metric','raw_direct'),('raw_metric','raw_openloop')]:
        pair={}
        for key in ['scene','normalized']:
            clusters=defaultdict(list)
            for t in tasks:clusters[infos[t][key]].append(t)
            vals=np.array([np.mean([int(r['arms'][a]['hit'])-int(r['arms'][b]['hit']) for r in rs[t]]) for t in tasks]);rng=np.random.default_rng(103847)
            rec=[np.array([tasks.index(t) for t in each]) for each in clusters.values()];n=np.array([len(ix) for ix in rec]);s=np.array([vals[ix].sum() for ix in rec]);samples=rng.integers(0,len(rec),(20000,len(rec)));boot=s[samples].sum(1)/n[samples].sum(1)
            pair[key]=dict(cluster_count=len(rec),equal_task_mean=float(vals.mean()),cluster_resampled95=np.quantile(boot,[.025,.975]).tolist(),equal_cluster_mean=float(np.mean(s/n)))
        out[a+'_minus_'+b]=pair
    save(root/'scene_audit.json',dict(tasks=len(tasks),distinct_instruction_strings=len({v['normalized'] for v in infos.values()}),distinct_physical_scenes=len({v['scene'] for v in infos.values()}),
         source_instruction_aliases=[{'suite':t[0],'id':t[1],'instruction':v['instruction']} for t,v in infos.items() if v['instruction_also_in_source']],
         source_bddl_aliases=[list(t) for t,v in infos.items() if v['bddl_bytes_also_in_source']],scene_counts=dict(Counter(v['scene']for v in infos.values())),paired=out))


if __name__=='__main__':main(Path(sys.argv[1]))
