"""Render a command-matched physical example independently of any camera-model score."""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image

from mirror import BASE, write


H = BASE / 'contact'
OUT = BASE / 'reader'
SOURCE = BASE.parent / 'overnight_physics/evidence/data/newtask'


def build():
    with np.load(H / 'labels.npz') as data:
        ids, split, groups, modes, labels = (data[k] for k in ('id','split','group','mode','hold'))
        for group in sorted(set(groups[split == 'newtask'])):
            ix = np.flatnonzero(groups == group)
            nominal = next(i for i in ix if modes[i] == 'nominal')
            other = sorted((i for i in ix if labels[i] != labels[nominal]), key=lambda i:ids[i])
            if other:break
        selected = [nominal,other[0]]
    cutoff = json.loads((H/'source_lock.json').read_text())['group_decision_cutoff'][group]
    (OUT/'contact_example').mkdir(exist_ok=True,parents=True)
    result={'group':group,'selection':'First held-out instruction group in lexical order with a discordant nominal sibling, then first discordant sibling in lexical order. Independent of visual embeddings and score.','cutoff':cutoff,'members':[]}
    physical=[]
    for column,i in enumerate(selected):
        filename=SOURCE/(ids[i]+'.npz')
        with np.load(filename) as z:
            ticks=z['ticks'];end=np.flatnonzero(ticks==cutoff).item();target=int(z['truth_target']);physical.append(z['actions'][:end]);images={k:z[k] for k in ('rgb','wrist')}
            hand=z['q'];heights=1000*(z['truth_positions'][:,target,2]-z['truth_z0'][target]);grasp=z['truth_grasp'][:,target];frames=[]
            for t in sorted(set(list(range(0,end+1,2))+[end])):
                out=OUT/'contact_example'/f'{column}_{int(ticks[t]):04d}.webp'
                pair=Image.new('RGB',(256,128));pair.paste(Image.fromarray(images['rgb'][t]),(0,0));pair.paste(Image.fromarray(images['wrist'][t]),(128,0));pair.save(out,quality=92,method=4)
                frames.append(dict(tick=int(ticks[t]),file='contact_example/'+out.name,height=float(heights[t]),aperture=float(1000*abs(hand[t,-2]-hand[t,-1])),bilateral=bool(grasp[t])))
            result['instruction']=str(z['language']);result['members'].append(dict(id=str(ids[i]),mode=str(modes[i]),held=bool(labels[i]),target=str(z['truth_objects'][target]),frames=frames,source_sha=hashlib.sha256(filename.read_bytes()).hexdigest()))
    assert np.array_equal(*physical)
    result['controls_identical']=len(physical[0]);result['command_sha256']=hashlib.sha256(physical[0].tobytes()).hexdigest()
    a,b=[m['frames'] for m in result['members']];assert [r['tick'] for r in a]==[r['tick'] for r in b]
    write(OUT/'contact_example.json',(json.dumps(result,indent=2)+'\n').encode());write(OUT/'contact_example.js',('window.CONTACT_EXAMPLE='+json.dumps(result,allow_nan=False)+';\n').encode())


if __name__=='__main__':build()
