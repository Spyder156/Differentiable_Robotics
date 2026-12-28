"""Require exact original action, proprioception and stored camera reproduction before testing."""
from pathlib import Path
import sys,numpy as np
from protocol import save,checksum

def verify(root,previous):
    data={}
    for name,branch in [('raw_raw','test/dino_11_fixed'),('smooth_ema','ema/ema_11_fixed')]:
        new=root/'sentinel'/('spatial_t00_i09_s11_'+name+'.npz');old=previous/branch/'spatial_0_9_r0.npz'
        with np.load(new)as a,np.load(old)as b:
            assert a['start'][0]==str(b['reset']) and bool(a['success'])==bool(b['success'])
            assert np.array_equal(a['a'],b['applied']) and np.array_equal(a['q'],b['q'])
            for t,im in zip(b['frames'],b['rgb']):
                assert np.array_equal(im,a['rgb'][np.flatnonzero(a['frames']==t)[-1]])
            assert np.any(a['touch']) and np.any(a['left']) and np.any(a['right'])
            data[name]=dict(controls=len(a['a']),success=bool(a['success']),reference=checksum(old),reproduction=checksum(new),read_digest=str(a['start'][0]),all_stored_camera_identical=True,all_commands_and_states_identical=True)
    save(root/'sentinel.json',data);(root/'sentinel.complete').write_text(checksum(root/'sentinel.json')+'\n')
if __name__=='__main__':verify(Path(sys.argv[1]),Path(sys.argv[2]))
