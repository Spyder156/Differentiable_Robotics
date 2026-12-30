"""Build outcome-balanced illustrative films from the entire completed paired cohort."""
import argparse
import hashlib
import html
import json
from pathlib import Path

import numpy as np
from PIL import Image,ImageDraw,ImageFont

from audit import write


def face(size,bold=False):
    name='DejaVuSans-Bold.ttf' if bold else 'DejaVuSans.ttf'
    return ImageFont.truetype(name,size=size)


def read(p):
    with np.load(p)as d:
        return dict(frames=d['frames'],front=d['rgb'],wrist=d['wrist_rgb'],ticks=d['launch'],steps=int(d['steps']),
                    goal=bool(d['success']),task=str(d['task_name']).replace('_',' '),shift=json.loads(str(d['shift'])),id=str(d['id']),q=d['q'])


def evidence(left,right,name,dest):
    A=read(left);B=read(right);tmax=max(A['steps'],B['steps']);frames=[];times=list(range(0,tmax+1,6))
    if times[-1]!=tmax:times.append(tmax)
    for t in times:
        canvas=Image.new('RGB',(832,322),'#f6f4ed');g=ImageDraw.Draw(canvas)
        g.text((14,9),name,font=face(16,True),fill='#173b35');g.text((14,34),A['task'][:95],font=face(13),fill='#465550')
        for i,(m,key)in enumerate([(A,left.parent.name),(B,right.parent.name)]):
            off=14+i*411;end=min(t,m['steps']);where=np.searchsorted(m['frames'],end,side='right')-1;camera_t=int(m['frames'][where]);age=end-int(m['ticks'][np.searchsorted(m['ticks'],end,side='right')-1]);paid=int((m['ticks']<=end).sum())
            g.text((off,61),key.replace('_11_',' / ').replace('_',' '),font=face(14,True),fill='#163b34')
            for j,(imgs,label)in enumerate(((m['front'],'EXTERIOR'),(m['wrist'],'WRIST'))):
                im=Image.fromarray(imgs[where]).resize((146,146),Image.Resampling.BICUBIC);x=off+j*151;canvas.paste(im,(x,89));g.text((x,239),label,font=face(10),fill='#465550')
            pulse=m['shift'];note='Pulse at 1.10 s' if pulse and end>=22 else ''
            g.text((off+303,94),f'{end/20:.2f} s',font=face(14,True),fill='#173b35');g.text((off+303,121),f'{paid} calls',font=face(12),fill='#173b35')
            if end==m['steps']:
                g.text((off+303,146),'Goal met' if m['goal'] else 'Timed out',font=face(12,True),fill='#1a705a' if m['goal'] else '#9d5044')
            else:
                near=bool(np.any((m['ticks']>t-6)&(m['ticks']<=t)));g.text((off+303,147),'New plan' if near else 'Plan held',font=face(12),fill='#a04f2e' if near else '#465550');g.text((off+303,170),f'Age {age}',font=face(12),fill='#465550')
            if note:g.text((off+298,200),note,font=face(10),fill='#973f30')
            y=268;length=390;g.line((off,y,off+length,y),fill='#a6b7ac',width=2)
            for q in m['ticks']:
                x=off+int(length*q/tmax);g.line((x,y-5,x,y+5),fill='#398571')
            x=off+int(length*end/tmax);g.line((x,y-9,x,y+9),fill='#b94d30',width=3)
            g.text((off,283),f'Observed frame {camera_t}   ·   native endpoint {m["steps"]} ticks',font=face(10),fill='#465550')
        frames.append(canvas)
    durations=[max(30,int(50*(v-u)))for u,v in zip(times,times[1:])]+[1200]
    frames[0].save(dest,save_all=True,append_images=frames[1:],duration=durations,loop=0,quality=72,method=3)
    with Image.open(dest)as im:assert im.n_frames>1 and im.size==(832,322)
    return dict(id=A['id'],task=A['task'],first=left.parent.name,second=right.parent.name,goals=[A['goal'],B['goal']],
                paid=[len(A['ticks']),len(B['ticks'])],steps=[A['steps'],B['steps']],filename=dest.name,
                left_sha256=hashlib.sha256(left.read_bytes()).hexdigest(),right_sha256=hashlib.sha256(right.read_bytes()).hexdigest(),
                film_sha256=hashlib.sha256(dest.read_bytes()).hexdigest())


def create(root,group,a,b,expected,label):
    src=root/group/'trials';x={p.stem:p for p in (src/a).glob('*.npz')};y={p.stem:p for p in (src/b).glob('*.npz')};common=sorted(set(x)&set(y))
    if len(common)!=expected:return []
    folder=root/'reader/films';folder.mkdir(parents=True,exist_ok=True);prefix='__'.join([group.replace('/','-'),a,b]);rc=folder/(prefix+'.json')
    if rc.exists():return json.loads(rc.read_text())['examples']
    def key(s):return hashlib.sha256(('fair-motion-case-film-v1|'+s).encode()).hexdigest()
    candidates={s:[] for s in ('only_first','only_second','both','neither')}
    for k in common:
        with np.load(x[k])as f,np.load(y[k])as g:
            aa=bool(f['success']);bb=bool(g['success']);c='both' if aa and bb else 'only_first'if aa else 'only_second'if bb else 'neither'
            candidates[c].append(k)
    selected={min(common,key=key):'Prespecified ID-hash example'}
    for k,ids in candidates.items():
        if ids:selected.setdefault(min(ids,key=key),k.replace('_',' ').capitalize())
    examples=[]
    for k,description in selected.items():
        name=prefix+'__'+k+'.webp';record=evidence(x[k],y[k],label+' · '+description,folder/name)
        examples.append(dict(**record,sampling=description,contrast=label,group=group))
    write(rc,dict(cases=expected,outcome_categories={k:len(v)for k,v in candidates.items()},selection='Examples chosen by a fixed ID hash within each outcome category, plus the smallest hash regardless of outcome.',examples=examples));return examples


def build(root):
    experiments=[('pilot','reward_fixed_turn_11_live','reward_fixed_turn_11_donor',16,'Historical shared motor'),('final/9600','turn_11_live','turn_11_donor',80,'Live turn and other-layout clock'),('stress/9600','turn_11_live','turn_11_donor',24,'Displaced target with live and donated timing'),('stress/9600','turn_11_live','turn_11_at10',24,'Displaced target with live and periodic timing'),('stress/9600','turn_11_live','turn_11_opposite',24,'Opposite physical target displacement'),('native_rate/final/9600','turn_11_live','turn_11_donor',80,'Cost-calibrated turn and donor'),('rate_replication/final/9600','turn_11_live','turn_11_donor',80,'Unseen layout replication'),('literal/final/9600','magnitude_11_live','magnitude_stop_11_live',16,'Literal curvature gradient'),('reserve/final/2400','turn_11_live','turn_11_donor',16,'Full-width camera replication')]
    experiments.extend([('native_rate/stress/9600','turn_11_live','turn_11_opposite',24,'Rate-calibrated timing and opposite physical displacement'),
                        ('native_rate/stress/9600','turn_11_live','turn_11_donor',24,'Rate-calibrated timing and the other layout'),
                        ('native_rate/stress/9600','turn_11_live','direct_11_live',24,'Rate-calibrated directed turn and scalar clocks')])
    rows=[]
    for args in experiments:rows.extend(create(root,*args))
    folder=root/'reader/films';folder.mkdir(parents=True,exist_ok=True)
    doc=['<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Paired native camera recordings</title><style>body{max-width:1040px;margin:32px auto;padding:0 16px;background:#f6f4ed;color:#193b34;font:16px/1.5 system-ui}h1,h2{font-family:Georgia,serif;font-weight:500}a{color:#006457}img{width:min(100%,832px)}section{margin:32px 0;border-top:1px solid #bdcbc0}</style><main><a href="../report.html">Return to the scientific report</a><h1>Paired native camera recordings</h1><p>Each film shows two real rollouts from the same enrolled start. The exterior and eye-in-hand images are photographed every sixth 20-Hz control and at termination. Colored marks are real plan launches. Examples are chosen by a fixed ID hash within each observed paired outcome category. The full reader gives all cases.</p>']
    for r in rows:
        name=html.escape(r['filename']);doc.append('<section><h2>'+html.escape(r['contrast'])+' · '+html.escape(r['sampling'])+'</h2><p>'+html.escape(r['id'])+' · official goals '+str(tuple(r['goals']))+' · actual queries '+str(tuple(r['paid']))+'</p><a href="'+name+'"><img loading="lazy" src="'+name+'" alt="Observed native robot trajectories"></a></section>')
    (folder/'index.html').write_text(''.join(doc)+'</main></html>')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);build(p.parse_args().root)
