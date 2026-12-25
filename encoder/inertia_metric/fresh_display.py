"""Build the standalone physical replication article from the frozen new-task data."""
import argparse
import json
from pathlib import Path
import numpy as np
from event_display import crop_at_event,webp
from prepare import translated


def run(root,template):
    fresh=root/'physical/fresh';report=json.loads((fresh/'report.json').read_text());scenes=[]
    for row in report['scenes']:
        with np.load(fresh/'episodes'/f"{row['key']}.npz") as f:
            base=f['hold'];views=[base,f['close'],f['translate'],np.stack([translated(x,1,0) for x in base])];roi=crop_at_event(base[-1],views[1][-1]);images=[];diff=[]
            for seq in views:
                images.append([webp(frame) for frame in seq]);diff.append([webp((6*abs(frame.astype('int16')-ref.astype('int16'))).clip(0,255).astype('uint8')) for frame,ref in zip(seq,base)])
        scenes.append(dict(id=row['key'],rgb=images,diff=diff,models=row['methods'],physical=row['physical'],roi=roi))
    native=json.loads((fresh/'summary.json').read_text());previous=json.loads((root/'physical/exploratory_summary.json').read_text());motor=json.loads((root/'results/summary.json').read_text());obj=dict(scenes=scenes,new=native,old=previous,action=motor['table']);(root/'index.html').write_text(template.read_text().replace('/*MEASUREMENTS*/',json.dumps(obj,allow_nan=False,separators=(',',':')).replace('</','<\\/')))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);p.add_argument('template',type=Path);a=p.parse_args();run(a.root,a.template)
