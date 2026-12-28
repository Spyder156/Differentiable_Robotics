"""Camera figure at matched native times using the same motor with live or frozen vision."""
from pathlib import Path
import json,sys
from PIL import Image,ImageDraw,ImageFont
import numpy as np
def font(n,bold=False):
    for p in ['/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold'if bold else '')+'.ttf','/usr/share/fonts/truetype/liberation2/LiberationSans-'+('Bold' if bold else 'Regular')+'.ttf']:
        if Path(p).exists():return ImageFont.truetype(p,n)
    return ImageFont.load_default()
def figure(root):
    cases=['nominal_approached_mug_shift','empty_plate_shift'];titles=['The approached mug moves after release','The destination moves after the lift'];v=root/'validation_v2'
    image=Image.new('RGB',(1640,1350),'#f6f7f2');d=ImageDraw.Draw(image);ink='#173c32';weak='#465c53'
    d.text((38,24),'Does the robot use what it sees after the plan?',font=font(45,True),fill=ink)
    d.text((40,85),'Same learned motor, physical start and target color. Only visual feedback changes.',font=font(24),fill=weak)
    for i,(case,title)in enumerate(zip(cases,titles)):
        candidate=[]
        for f in sorted((v/'relative').glob('*_'+case+'.json')):
            L=json.loads(f.read_text());S=json.loads((v/'relative_stale'/f.name).read_text());assert L['digest']==S['digest']
            for g in [0,1]:
                if case.startswith('nominal') and g!=L['initial']['approach_color']:continue
                a=next(b for b in L['branches']if b['chosen']==g);b=next(b for b in S['branches']if b['chosen']==g)
                if a['success'][g] and not b['success'][g] and a['events']:candidate.append((f.stem,g,a['events'][0]))
        stem,g,event=candidate[0];y=159+i*564
        d.text((40,y),title,font=font(34,True),fill=ink)
        d.text((40,y+50),f"Requested {['white','red'][g]} mug  ·  physical shift at control {event['t']}  ·  {stem}",font=font(22),fill=weak)
        desired=([0,36,48,96,144,230] if i==0 else [0,108,132,168,204,230])
        for row,method in enumerate(['relative','relative_stale']):
            yy=y+105+row*205;d.text((40,yy+59),'Live vision' if row==0 else 'Frozen vision',font=font(24,True),fill=ink)
            d.text((40,yy+98),'Placed'if row==0 else 'Missed',font=font(21),fill='#27674d'if row==0 else '#9b4332')
            with np.load(v/method/(stem+f'_b{g+1}.npz'))as f:
                for k,target in enumerate(desired):
                    j=int(np.argmin(abs(f['ticks']-target)));frame=Image.fromarray(f['rgb'][j]).resize((172,172),Image.Resampling.NEAREST);x=268+k*220;image.paste(frame,(x,yy))
                    d.text((x,yy+173),'t = '+str(int(f['ticks'][j])),font=font(17),fill=weak)
    d.text((40,1307),'First discordant trial with the requested physical displacement. All 64 paired requests appear in the accompanying table.',font=font(19),fill=weak)
    image.save(root/'learned_recovery_camera.png');image.save(root/'learned_recovery_camera.pdf',resolution=145)
if __name__=='__main__':figure(Path(sys.argv[1]))
