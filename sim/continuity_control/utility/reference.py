"""Check query-history recomputation against canonical sensor encoding and full control replay."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
def check(root):
    out=root/'utility';receipt={}
    for old,new in [('raw_raw','raw_reference'),('smooth_ema','ema_reference')]:
        p=root/'sentinel'/('spatial_t00_i09_s11_'+old+'.npz');q=out/'sentinel'/('spatial_t00_i09_s11_'+new+'.npz')
        with np.load(p)as a,np.load(q)as b:
            for k in ('start','end','success','steps','q','a','img','rgb','frames'):assert np.array_equal(a[k],b[k]),(new,k)
            receipt[new]=dict(ticks=int(b['steps']),success=bool(b['success']),original=hashlib.sha256(p.read_bytes()).hexdigest(),reproduction=hashlib.sha256(q.read_bytes()).hexdigest())
    p=out/'sentinel.json';p.write_text(json.dumps(receipt,indent=2));(out/'sentinel.complete').write_text(hashlib.sha256(p.read_bytes()).hexdigest()+'\n')
if __name__=='__main__':check(Path(sys.argv[1]))
