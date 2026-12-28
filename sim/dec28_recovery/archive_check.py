"""Validate every native trace and immutable evaluation artifact before releasing the worker."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
def verify(root):
    expect={'validation':(4,32,2),'validation_v2':(6,32,2),'validation_factorial':(3,32,2),'labels/train':(1,192,3),'labels/validation':(1,48,3),'labels/test':(1,200,3)}
    results={};total=0
    for name,(nfold,nrec,nb) in expect.items():
        folder=root/name;folders=sorted(x for x in folder.iterdir()if x.is_dir()) if name.startswith('validation') else [folder]
        assert len(folders)==nfold,(name,len(folders))
        for p in folders:
            rows=sorted(p.glob('g*.json'));assert len(rows)==nrec,(p,len(rows));ticks=0;dg=[]
            for f in rows:
                r=json.loads(f.read_text());assert len(r['branches'])==nb;dg.append(r['digest'])
                with np.load(p/(f.stem+'_prefix.npz'))as h:assert h['rgb'].shape==(32,128,128,3) and h['proprio'].shape==(32,8)
                for b in r['branches']:
                    with np.load(p/(f.stem+f'_b{b["chosen"]+1}.npz'))as z:
                        assert z['rgb'].shape[1:]==(128,128,3) and int(z['ticks'][-1])==len(z['action'])
                        assert np.isfinite(z['action']).all() and np.isfinite(z['q']).all()
                        assert z['diagnostic_xyz'].shape[1:]==(3,3)
                        ticks+=len(z['action'])
            results[str(p.relative_to(root))]=dict(prefixes=nrec,branches=nrec*nb,native_controls=ticks);total+=nrec*nb
    lc=json.loads((root/'gates/gate_lock.json').read_text())
    for name,digest in lc['weights'].items():assert hashlib.sha256((root/'gates'/name).read_bytes()).hexdigest()==digest
    for n in ['RESULTS.md','placement_view.html','actor_viewer_v1.html','actor_viewer_v2.html','paired_contrasts.json','actor_mechanism.json','test_states/layout_receipt.json']:assert (root/n).stat().st_size>20,n
    out=dict(native=results,total_branches=total,gate_checkpoints=len(lc['weights']),layout_hashes=json.loads((root/'test_states/layout_receipt.json').read_text()))
    (root/'archive_check.json').write_text(json.dumps(out,indent=2));print(total,len(lc['weights']),flush=True)
if __name__=='__main__':verify(Path(sys.argv[1]))
