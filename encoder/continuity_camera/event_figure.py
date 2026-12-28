"""Show each camera's two actual event probabilities on one preselected withheld switch window."""
import base64,hashlib,io,json
from pathlib import Path
import numpy as np
from PIL import Image

def event_figure(root):
    a=np.load(root/'evaluation/augment_11_fixed_withheld.npz')
    cand=np.flatnonzero(np.any(a['events']!=0,axis=1))
    if not len(cand):return
    k=int(cand[0]);idx=int(a['ids'][k]);plan=json.loads((root/'data_lock.json').read_text())['plan']
    info=plan[idx];t=info['task'];j=sum(r['task']==t for r in plan[:idx]);directions=a['events'][k]
    event=int(np.flatnonzero(directions)[0]);sign=int(directions[event]);f=event+4
    with np.load(root.parent/'dec29_joint_pixels/shards'/f'task_{t}.npz') as original:frames=original['rgb'][j]
    out=['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1020 460" role="img" aria-label="Three real frames and timelines of same-direction gripper switch probability"><rect width="1020" height="460" fill="#fffef9"/>']
    def text(x,y,s,size=14,fill='#193335'):
        return f'<text x="{x}" y="{y}" fill="{fill}" font-family="system-ui,sans-serif" font-size="{size}">{s}</text>'
    out.append(text(10,22,f'Withheld task {t} · demo {info["ep"]} · first window with a gripper command switch',17))
    for i,fi in enumerate([max(0,f-2),f,min(27,f+2)]):
        im=Image.fromarray(frames[fi]).resize((118,118));b=io.BytesIO();im.save(b,format='JPEG',quality=85)
        x=148+i*162;url=base64.b64encode(b.getvalue()).decode()
        out.append(f'<image x="{x}" y="33" width="118" height="118" href="data:image/jpeg;base64,{url}"/>')
        out.append(text(x,169,f't = {info["start"]-4+fi}'))
    x0,x1=160,935;getx=lambda pos:x0+(x1-x0)*pos/23
    out.append(text(645,75,'The vertical bar marks the recorded command.'))
    out.append(text(645,100,'Solid lines use the clean frame sequence.'))
    out.append(text(645,125,'Dashed lines use a fresh ±1 px shift each tick.'))
    for n,(m,title,col) in enumerate([('frozen','Frozen','#607581'),('augment','Pixel augmentation','#008575'),('uniform','All-time penalty','#ba612b'),('selective','Same-time penalty','#64529a')]):
        b=np.load(root/'evaluation'/f'{m}_11_fixed_withheld.npz')
        assert int(b['ids'][k])==idx
        prob=b['probs'][k,:,4:,sign];yb=222+n*62
        out.append(text(10,yb-10,title));out.append(f'<line x1="{x0}" y1="{yb}" x2="{x1}" y2="{yb}" stroke="#c6d5d1"/>')
        out.append(f'<line x1="{getx(event)}" y1="{yb-42}" x2="{getx(event)}" y2="{yb+2}" stroke="#273832" stroke-width="2"/>')
        for view in (0,1):
            pts=' '.join(f'{getx(j):.1f},{yb-40*float(s):.1f}' for j,s in enumerate(prob[view]))
            dash='' if view==0 else ' stroke-dasharray="4 3"'
            out.append(f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="2.3"{dash}/>')
        out.append(text(947,yb,'0',11));out.append(text(947,yb-35,'1',11))
    out.append(text(160,449,'Control step 0'));out.append(text(867,449,'Control step 23'));out.append('</svg>')
    (root/'heldout-command.svg').write_text(''.join(out))
    return f"First withheld window with any demonstrated switch, selected by archive order; histories are paired across all cameras. The example displays seed 11 and the probability of the command direction actually recorded."

