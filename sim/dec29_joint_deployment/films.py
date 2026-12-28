"""Render browser-size contact sheets from recorded native RGB on the same RunPod CPU."""
import sys,time
from pathlib import Path
import numpy as np
from PIL import Image

def sheet(src,out):
    p=out/(src.stem+'.webp')
    if p.exists():return
    with np.load(src) as f:images=f['images']
    canvas=Image.new('RGB',(8*144,((len(images)+7)//8)*144))
    for j,frame in enumerate(images):
        img=Image.fromarray(frame).resize((144,144),Image.Resampling.LANCZOS)
        canvas.paste(img,(144*(j%8),144*(j//8)))
    tmp=p.with_suffix('.part');canvas.save(tmp,'WEBP',quality=82,method=2);tmp.replace(p)

def run(root):
    out=root/'films';out.mkdir(exist_ok=True)
    while True:
        for p in sorted((root/'records').glob('*.npz')):sheet(p,out)
        if len(list(out.glob('*.webp')))==576:break
        time.sleep(20)
    (root/'films.complete').write_text('ok\n')
if __name__=='__main__':run(Path(sys.argv[1]))
