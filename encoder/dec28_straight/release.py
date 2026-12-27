"""Create a portable, digest-checked frame-local runtime bundle on the research HDD."""
import argparse,hashlib,json,shutil
from pathlib import Path


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        while block:=f.read(1024*1024):h.update(block)
    return h.hexdigest()


def make(root,projections):
    dest=root/'runtime';dest.mkdir(exist_ok=True)
    files={'projections.npz':projections}
    for name in ['straight_runtime.py','straight_model.py','pixel_camera.py','metric_runtime.py','README.md']:
        files[name]=Path(__file__).with_name(name)
    for source in ['guarded/models/small_prediction_11.pt','guarded/models/small_straight_11.pt','models/small_straight_11.pt','transport/models/transport_11.pt','transport/models/same_site_11.pt','guarded/models/large_straight_11.pt','pixel/models/lastblock_straight_11.pt','counterfactual/models/paired_11.pt']:
        p=root/source
        if p.exists():files[source.replace('/','_')]=p
    hashes={}
    for name,p in files.items():
        target=dest/name;hashes[name]=digest(p)
        if not target.exists() or digest(target)!=hashes[name]:
            tmp=target.with_suffix('.part');shutil.copyfile(p,tmp);tmp.replace(target)
        assert digest(target)==hashes[name]
    (dest/'files.json').write_text(json.dumps(hashes,indent=2))
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('projections',type=Path);a=p.parse_args();make(a.root,a.projections)

