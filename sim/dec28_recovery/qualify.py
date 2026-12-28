"""Relock actor and visual model on previously untouched source validation layouts."""
from pathlib import Path
from hashlib import sha256
import sys,json
from validate import stats
def choose(root):
    names=['relative','affine','neural','direct','stale'];base=root/'validation_v2';data={n:stats(base/n)for n in names}
    assert all(v['physical_histories']==32 and v['n']==64 for v in data.values());assert len({tuple(v['digests'])for v in data.values()})==1
    method=max(names[:-1],key=lambda n:data[n]['success']);weights=root/(method+'.npz') if method in ['relative','direct'] else root/'source'/(method+'.npz')
    entry=dict(chosen=method,selection='On new source layouts 36/37: maximum real placements over all 64 forced native retries for the four refreshed learned motors.',actor_sha=sha256(weights.read_bytes()).hexdigest(),locator_sha=sha256((root/'adapted_locator.pt').read_bytes()).hexdigest(),validation_folder='validation_v2',results=data)
    (root/'actor_v2.json').write_text(json.dumps(entry,indent=2));print(method,data[method]['success'],flush=True)
if __name__=='__main__':choose(Path(sys.argv[1]))
