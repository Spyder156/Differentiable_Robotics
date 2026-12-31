import json,sys
from pathlib import Path
import numpy as np
from score import sha,stats

def main(root):
    d=root/'direction';rows=[];lock=json.loads((d/'source_lock.json').read_text());sources={}
    for seed in (11,22,33):
        path=d/'runs'/f'sensory_{seed}'/'step4800.msgpack'
        assert sha(path)==lock[str(seed)]['weights'][1]
        for suite in ('10','goal','spatial','object'):
            for task in (0,4):
                for init in (9,37):
                    arms={};first=None
                    for arm in ('stock','sensory','direction'):
                        p=d/'native'/str(seed)/f'{suite}_t{task:02d}_i{init}_nominal_{arm}_at8.npz'
                        with np.load(p) as z:
                            ii=np.arange(len(z['a']));assert np.array_equal(ii[::8],z['start']) and np.array_equal(z['a'],z['plans'][ii//8,ii%8])
                            if first is None:first=z['initial'].tolist()
                            assert z['initial'].tolist()==first
                            arms[arm]=dict(success=int(z['success']),ticks=len(ii),calls=len(z['start']),sha=sha(p))
                    arms['source_selected']=arms[lock[str(seed)]['candidate']].copy()
                    rows.append(dict(seed=seed,suite=suite,task=task,init=init,arms=arms))
    f=d/'scores.json';f.write_text(json.dumps(dict(rows=rows,score=stats(rows),source=lock),indent=2))
    (d/'verified.json').write_text(json.dumps(dict(score_sha=sha(f),paired=48,native=144))+'\n')
if __name__=='__main__': main(Path(sys.argv[1]))
