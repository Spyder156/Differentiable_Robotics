from pathlib import Path
import sys,json
import numpy as np
from identity_generate import restore
from twin import Twin,MUGS
folder,ident=map(Path,sys.argv[1:3]);shard=int(sys.argv[3]);folder.mkdir(exist_ok=True,parents=True)
env=Twin(ident)
try:
    for g in (range(46,50) if len(sys.argv)>4 else range(38,46)):
        for rep in (range(8,12) if len(sys.argv)>4 else range(4,8)):
            if (g*4+rep)%2!=shard:continue
            stem=f'i{g:03}_s{rep:02}';out=folder/(stem+'.json')
            if out.exists():continue
            rgb,q,a,_,digest=restore(env,g,rep)
            with (folder/(stem+'.npz')).open('wb') as f:np.savez_compressed(f,rgb=rgb,proprio=q,prev_action=a)
            outcomes=[];frames=[]
            for chosen in [None,*MUGS]:
                restore(env,g,rep,digest)
                outcomes.append(env.execute(chosen))
                frames.append(env.obs['agentview_image'][::-1,::-1].copy())
            np.savez_compressed(folder/(stem+'_terminal.npz'),rgb=frames)
            tmp=out.with_suffix('.part');tmp.write_text(json.dumps(dict(prefix=stem,digest=digest,success=outcomes)));tmp.replace(out)
finally:env.env.close()
