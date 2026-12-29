"""Measure what changed in the actual sensors before and after an unannounced physical disturbance."""
import sys,json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
from register import sha,put
def run(r):
    rows=[json.loads(x) for x in (r/'cases.jsonl').read_text().splitlines()];metrics=[]
    for x in rows:
        k=x['id'];nom=x['group']+'_nominal'
        for phase,parent in [('early','recovery_early'),('late','recovery_timing')]:
            p=r/phase/'exposed'/(k+'.npz');ref=r.parent/parent/'exposed'/(nom+'.npz')
            if not p.is_file():continue
            info={}
            with np.load(p) as a,np.load(ref) as b:
                for field in ('rgb','wrist','q','prev'):
                    gap=np.abs(a[field].astype('f')-b[field]);info[field]={'identical':bool(np.all(gap==0)),'mean_abs':float(gap.mean()),'max_abs':float(gap.max())}
            metrics.append(dict(id=k,split=x['split'],phase=phase,mode=x['mode'],fields=info,source=sha(p),nominal=sha(ref)))
    stats={}
    for split in ('cal','test'):
        for phase in ('early','late'):
            for mode in ('slip','slick'):
                xs=[v for v in metrics if (v['split'],v['phase'],v['mode'])==(split,phase,mode)]
                if xs:stats[f'{split}/{phase}/{mode}']={key:dict(n=len(xs),identical=sum(v['fields'][key]['identical'] for v in xs),median_mae=float(np.median([v['fields'][key]['mean_abs'] for v in xs]))) for key in ('rgb','wrist','q','prev')}
    put(r/'sensor_contrast.json',dict(measurements=metrics,groups=stats))
    # The case and its clean reference are chosen without consulting terminal labels.
    chosen=min((x for x in rows if x['split']=='test' and x['mode']=='slip'),key=lambda x:__import__('hashlib').sha256(('disturbance-film-v1/'+x['group']).encode()).hexdigest())
    folder=r/'input_figures';folder.mkdir(exist_ok=True);group=chosen['group']
    try:font=ImageFont.truetype('DejaVuSans.ttf',19)
    except OSError:font=ImageFont.load_default()
    for view in ('rgb','wrist'):
        out=Image.new('RGB',(765,643),'#f4f6f1');g=ImageDraw.Draw(out)
        g.text((14,12),f"{group}   ·   {'Exterior camera' if view=='rgb' else 'Wrist camera'}",font=font,fill='#172c27')
        for i,(stage,base) in enumerate([('early','recovery_early'),('late','recovery_timing')]):
            for j,mode in enumerate(('nominal','slick','slip')):
                p=r.parent/base/'exposed'/(group+'_nominal.npz') if mode=='nominal' else r/stage/'exposed'/(group+'_'+mode+'.npz')
                if not p.is_file():return
                with np.load(p) as z:
                    y=89+i*252;x=22+j*249;im=Image.fromarray(z[view][-1]).resize((224,224),Image.Resampling.NEAREST);out.paste(im,(x,y))
                    if i==0:g.text((x,50),mode,font=font,fill='#172c27')
                    g.text((x,y+225),f"{stage}  ·  actual tick {int(z['ticks'][-1])}",font=font,fill='#43554f')
        g.text((15,609),'Same task, initial layout, source command sequence and planned closure.',font=font,fill='#43554f')
        out.save(folder/(view+'.png'))
if __name__=='__main__':run(Path(sys.argv[1]))
