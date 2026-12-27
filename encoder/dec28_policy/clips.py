"""Export real, synchronized same-start camera clips and state how each example was chosen."""
import json
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont


def render(a,b,dst,label_a,label_b):
    with np.load(a) as x,np.load(b) as y:
        if str(x['reset'])!=str(y['reset']) or str(x['camera'])!=str(y['camera']):raise ValueError('Unpaired clip cameras')
        data=[{k:f[k] for k in ('frames','rgb','steps','success','calls','q','suite','task','init','seed')} for f in (x,y)]
    try:font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',14)
    except OSError:font=ImageFont.load_default()
    end=max(int(d['steps']) for d in data);times=sorted({0,end,*range(0,end,12)})
    imgs=[];w=256
    for t in times:
        frame=Image.new('RGB',(2*w+18,w+90),'#101e25');draw=ImageDraw.Draw(frame)
        case=f"{data[0]['suite']} task {data[0]['task']}  ·  init {data[0]['init']}  ·  fit {data[0]['seed']}  ·  control {t}"
        draw.text((6,5),case,fill='#e8edea',font=font)
        for j,(d,name) in enumerate(zip(data,(label_a,label_b))):
            offset=6+j*(w+6);pos=max(0,np.searchsorted(d['frames'],t,side='right')-1)
            im=Image.fromarray(d['rgb'][pos]).resize((w,w),Image.Resampling.BILINEAR);frame.paste(im,(offset,50))
            draw.text((offset,29),name,fill=('#a6ecb4','#ffce83')[j],font=font)
            tick=min(t,int(d['steps']));ready='goal reached' if d['success'] else 'time limit'
            state=ready if t>=int(d['steps']) else 'executing'
            actual=int(np.sum(d['calls']<tick));draw.text((offset,54+w),f'{state}  ·  {actual} proposals',fill='#dae6e7',font=font)
            for q in d['calls']:
                xpos=offset+int(q*w/end);draw.line((xpos,w+77,xpos,w+85),fill=('#a6ecb4','#ffce83')[j])
        imgs.append(frame)
    imgs[0].save(dst,save_all=True,append_images=imgs[1:],duration=[130]*(len(imgs)-1)+[1200],loop=0,optimize=True)
    return dict(suite=str(data[0]['suite']),task=int(data[0]['task']),init=int(data[0]['init']),seed=int(data[0]['seed']),
                first_success=int(data[0]['success']),second_success=int(data[1]['success']),first=str(a),second=str(b))


def make(root):
    folder=root/'figures/clips';folder.mkdir(parents=True,exist_ok=True)
    conditions=[('test','straight_{s}_signed','straight_{s}_fixed','Signed timing','Fixed timing'),
                ('joint','joint_{s}_learned','stopped_{s}_learned','Full placement credit','Stopped placement credit'),
                ('reward','full_{s}_learned','blocked_{s}_learned','Full terminal credit','Clock input blocked'),
                ('breakdown','straight_{s}_live_1','straight_{s}_fixed_1','Live prediction error','Fixed timing')]
    result=[]
    for cohort,lhs,rhs,la,lb in conditions:
        seen=set()
        for seed in (11,22,33):
            aroot=root/'native'/cohort/lhs.format(s=seed);broot=root/'native'/cohort/rhs.format(s=seed)
            for a in sorted(aroot.glob('*.npz')):
                b=broot/a.name
                if not b.exists():continue
                with np.load(a) as x,np.load(b) as y:
                    key=int(x['success'])-int(y['success'])
                    if key in seen or str(x['reset'])!=str(y['reset']) or str(x['camera'])!=str(y['camera']):continue
                seen.add(key);label={1:'gain',-1:'loss',0:'tie'}[key];dst=folder/f'{cohort}_{label}.gif'
                row=render(a,b,dst,la,lb);row.update(cohort=cohort,outcome=label,file=str(dst.relative_to(root)),first_label=la,second_label=lb)
                row['first']=str(Path(row['first']).relative_to(root));row['second']=str(Path(row['second']).relative_to(root));result.append(row)
                if len(seen)==3:break
            if len(seen)==3:break
    (folder/'selection.json').write_text(json.dumps(dict(rule='First exact start by fit seed then file name in each available measured gain, loss and tie category. These clips show mechanisms; panel tables supply success rates.',trials=result),indent=2))
