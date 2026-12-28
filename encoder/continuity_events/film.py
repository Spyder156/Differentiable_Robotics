"""Export paired lossless source images as browser quicklooks and exact demonstration labels."""
from pathlib import Path
import sys
import numpy as np
from PIL import Image
from core import write
from pixel_pairs import motion,shift
def run(root):
    dest=root/'films';dest.mkdir(exist_ok=True);index=[]
    for t in range(10):
        with np.load(root/'pixels'/f'task_{t}.npz') as f:ix=f['index'];rgb=f['rgb'];act=f['actions'];old=f['prev'];q=f['q']
        for j,(_,task,uid,start) in enumerate(ix):
            size=120;sheet=Image.new('RGB',(7*size,8*size))
            for i,frame in enumerate(rgb[j]):
                shifted=shift(frame,*motion(uid,start-4+i))
                for row,im in enumerate((frame,shifted)):
                    sheet.paste(Image.fromarray(im).resize((size,size),Image.Resampling.LANCZOS),((i%7)*size,(4*row+i//7)*size))
            name=f'{int(uid)}_{int(start)}';sheet.save(dest/(name+'.webp'),'WEBP',quality=88,method=2)
            g=act[j,:,6]>=0;oldg=old[j,4:,6]>=0
            index.append(dict(file=name,task=int(task),uid=int(uid),start=int(start),direction=[1 if v else 2 for v in g],switch=[[int(i),int(1 if g[i] else 2)] for i in np.flatnonzero(g!=oldg)],arm=act[j,:,:6].tolist(),aperture=(1000*(q[j,4:,6]-q[j,4:,7])).tolist()))
    write(dest/'index.json',index)
if __name__=='__main__':run(Path(sys.argv[1]))
