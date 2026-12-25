"""Render matched arm footage around the first reuse of a relative destination token."""
import argparse
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image


def tiles(frames):
    w=112;out=Image.new('RGB',(w*len(frames),w))
    for i,frame in enumerate(frames):
        out.paste(Image.fromarray(frame).resize((w,w),Image.Resampling.LANCZOS),(w*i,0))
    b=io.BytesIO();out.save(b,format='WEBP',quality=86)
    return 'data:image/webp;base64,'+base64.b64encode(b.getvalue()).decode()


def build(root,cohort='control_pilot'):
    folder=root/'analysis'/cohort;plan=json.loads((folder/'comparison.json').read_text());choices={}
    for mf,source in plan['source_cohorts'].items():
        for raw in (root/mf).read_text().splitlines():
            scene=json.loads(raw);k=(scene['suite'],scene['task'])
            if k not in choices or scene['init']<choices[k][0]:
                choices[k]=(scene['init'],source['deployments'])
    all_cases=[]
    for (suite,task),(init,bank) in sorted(choices.items()):
        key=f'{suite}_t{task:02d}_i{init:02d}';views={}
        for n in ['fixed','previous']:
            tag=bank[n]['11']
            row=json.loads((root/'native/test'/tag/'rows'/(key+'.json')).read_text())
            with np.load(root/row['trace_path']) as f:
                ticks=f['frame_steps'];frames=f['rgb'];ii=[int(np.where(ticks==v)[0][0]) for v in [0,8,16,24,32]]
                prev=f['action'][9].astype(float);repl=f['action'][10].astype(float)
                views[n]=dict(image=tiles(frames[ii]),previous=prev[:3].tolist(),at_boundary=repl[:3].tolist(),
                            jump=float(np.linalg.norm(repl[:3]-prev[:3])),grip=float(repl[6]),success=row['success'])
        all_cases.append(dict(suite=suite,task=task,init=init,goal=row['instruction'],modes=views))
    counts=json.loads((folder/'destination-first-fork.json').read_text())['groups']['familiar']
    figure=Path(__file__).with_name('destination_visual.html').read_text()
    figure=figure.replace('@@CASES@@',json.dumps(all_cases,separators=(',',':'))).replace('@@PAIRS@@',str(counts['pairs']))
    (folder/'destination-first-fork.html').write_text(figure)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();build(a.root)
