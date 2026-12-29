"""Create a portable, case-complete parser for visual observability and physical grasp."""
from pathlib import Path
from argparse import ArgumentParser
from PIL import Image
import numpy as np
import json
from common import read,save
from visibility import load


def build(root):
    out=root/'analysis/visibility';dest=root/'reader/visibility';media=dest/'photos';media.mkdir(parents=True,exist_ok=True)
    panels={}
    for split in ('old90','fresh54'):
        if not (out/(split+'_scores.json')).is_file():continue
        pred=read(out/(split+'_predictions.json'));stats=read(out/(split+'_scores.json'));y,meta=load(root,split,True)
        rows=[]
        for i,row in enumerate(meta['rows']):
            key=row['id'];t=pred['sensors']['source'][key]['tick'];file=root/'native/test/exposed'/(key+'_late.npz')
            if split=='old90':
                with np.load(file) as z:steps=z['ticks'];im=z['rgb'][[-9,-5,-1]];wr=z['wrist'][[-9,-5,-1]];times=steps[[-9,-5,-1]]
            else:
                with np.load(root/'coverage/test/carry'/(key+'.npz')) as z:
                    nums=z['frames'];ids=np.maximum(0,np.searchsorted(nums,[t-8,t-4,t],side='right')-1)
                    im=z['rgb'][ids];wr=z['wrist'][ids];times=nums[ids]
            imgs=[]
            for j,(ts,a,b) in enumerate(zip(times,im,wr)):
                names=[]
                for cam,v in [('ext',a),('wrist',b)]:
                    name=f'{split}_{key}_{j}_{cam}.webp';path=media/name
                    if not path.exists():Image.fromarray(v).save(path,'WEBP',quality=88,method=3)
                    names.append('photos/'+name)
                imgs.append(dict(tick=int(ts),files=names))
            rows.append(dict(**row,late=t,images=imgs,grasp=bool(y[i,0]),held_lift=bool(y[i,1]),scores={
                label:{p:s[i] for p,s in choices.items()} for label,choices in pred['scores'].items()}))
        panels[split]=dict(stats=stats,rows=rows)
        save(dest/(split+'-scores.json'),stats)
    save(dest/'protocol.json',read(out/'protocol.json'))
    save(dest/'source-models.json',read(out/'weights.json'))
    dest.joinpath('data.js').write_text('window.VISIBILITY='+json.dumps(panels,separators=(',',':'))+';')
    dest.joinpath('index.html').write_text(Path(__file__).with_name('visibility.html').read_text())
    save(dest/'receipt.json',{k:dict(n=len(x['rows']),prediction_sha=x['stats']['prospective_predictions'],excluded=x['stats']['excluded']) for k,x in panels.items()})


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('root',type=Path);build(p.parse_args().root)
