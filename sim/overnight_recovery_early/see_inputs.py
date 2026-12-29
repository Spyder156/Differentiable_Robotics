"""Display the physical camera observations with identical source commands before any test outcome is opened."""
from pathlib import Path
import argparse,hashlib,json
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from register import sha,put
MODES=('nominal','offset_near','offset_far')
def make(root):
    records=[json.loads(x) for x in (root/'cases.jsonl').read_text().splitlines()]
    dest=root/'input_figures';dest.mkdir(exist_ok=True)
    fonts=[]
    for size in [26,19,16]:
        try:fonts.append(ImageFont.truetype('DejaVuSans.ttf',size))
        except OSError:fonts.append(ImageFont.load_default())
    registry=[]
    for split in ('cal','test'):
        for name in sorted({r['task_name'] for r in records if r['split']==split}):
            rows=[r for r in records if r['split']==split and r['task_name']==name]
            group=min({r['group'] for r in rows},key=lambda s:hashlib.sha256(('early-visible-v1/'+s).encode()).digest())
            cases={r['mode']:r for r in rows if r['group']==group};W,H=832,592;im=Image.new('RGB',(W,H),'#f6f7f3');g=ImageDraw.Draw(im);left=112;width=226;pix=208
            measures=[]
            for col,m in enumerate(MODES):
                r=cases[m];x=left+col*width
                with np.load(root/'exposed'/(r['id']+'.npz')) as f:
                    if col==0:
                        g.text((18,13),str(f['instruction']),font=fonts[0],fill='#192e2b')
                        g.text((18,52),f"Official layout {r['init']}  |  Control {int(f['decision'])}  |  Six controls before reference closure",font=fonts[1],fill='#4d5d59')
                    g.text((x,89),m.replace('_',' '),font=fonts[1],fill='#172f2a')
                    for row,v in enumerate(('rgb','wrist')):
                        frame=Image.fromarray(f[v][-1]).resize((pix,pix),Image.Resampling.NEAREST);im.paste(frame,(x,126+row*216))
                    measures.append({'id':r['id'],'last_gripper_joints':f['q'][-1,-2:].tolist(),'previous_seven':f['prev'][-1].tolist(),'exposed':sha(root/'exposed'/(r['id']+'.npz'))})
            g.text((13,211),'Exterior',font=fonts[1],fill='#283e37');g.text((13,425),'Wrist',font=fonts[1],fill='#283e37')
            g.text((18,560),'One native observation per physical placement, same instruction, source command and phase.',font=fonts[2],fill='#4d5d59')
            p=dest/f'{split}_{name}.png';im.save(p);registry.append(dict(file=p.name,group=group,cases=measures,png=sha(p)))
    put(dest/'sources.json',registry)
if __name__=='__main__':
    import sys
    make(Path(sys.argv[1]))
