"""Render every geometry/free or geometry/fixed-eight native success disagreement."""
import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    family='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    try:
        return ImageFont.truetype(family,size)
    except OSError:
        return ImageFont.load_default()


def render(root, folder, name, other, first, second):
    horizon=first['horizon']
    ticks=np.rint(np.array([0,72,136,192,232,336,520])*horizon/520/8).astype(int)*8
    ticks[-1]=horizon
    picture=Image.new('RGB',(130+7*139,106+4*145),'#f6f7f4')
    draw=ImageDraw.Draw(picture)
    draw.text((12,8),first['instruction'].capitalize(),font=font(19,True),fill='#142533')
    draw.text((12,40),'Simulator step',font=font(14),fill='#142533')
    for j,t in enumerate(ticks):
        draw.text((137+j*139,40),str(t),font=font(15,True),fill='#142533')
    results=[]
    for i,(arm,record) in enumerate((('geometry',first),(other,second))):
        with np.load(folder/arm/(name+'.npz')) as sequence:
            for k,(camera,label) in enumerate((('rgb','External'),('wrist','Wrist'))):
                y=64+(i*2+k)*145
                draw.text((12,y+43),arm.title(),font=font(17,True),fill='#142533')
                draw.text((12,y+68),label,font=font(14),fill='#142533')
                for j,t in enumerate(ticks):
                    at=np.flatnonzero(sequence['frame_steps']<=t)[-1]
                    picture.paste(Image.fromarray(sequence[camera][at]),(132+j*139,y))
        status='goal' if record['success'] else 'timeout'
        results.append(f"{arm.title()} {status} at {record['steps']}")
    caption=' · '.join(results)+f" · Initial state {first['init']} · Terminal frames held after the last control."
    draw.text((12,picture.height-29),caption,font=font(14),fill='#142533')
    dest=root/'analysis'/(name+('_comparison' if other=='free' else '_vs_fixed8')+'.png')
    temp=dest.with_suffix('.part')
    picture.save(temp,format='PNG');temp.replace(dest)
    return dest.name


def main():
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    records=[]
    for folder in sorted((a.root/'native').glob('wave*')):
        for file in sorted((folder/'geometry').glob('*.json')):
            first=json.loads(file.read_text())
            for arm in ['free','fixed8']:
                path=folder/arm/file.name
                if not path.exists():continue
                second=json.loads(path.read_text())
                if first['success']==second['success']:continue
                name=render(a.root,folder,file.stem,arm,first,second)
                records.append(dict(geometry_success=first['success'],comparison_success=second['success'],
                    task=first['instruction'],init=first['init'],comparison=arm,image=name))
    out=a.root/'analysis/case_images.json'
    tmp=out.with_suffix('.part');tmp.write_text(json.dumps(records,indent=2));tmp.replace(out)


if __name__=='__main__':main()
