"""Render linked control interventions from the portable timing viewer's native RGB frames."""
import argparse
import base64
import io
import json
import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from evaluate import uniform


def render(report):
    markup=report.read_text()
    match=re.search(r'<script type="application/json" id="archive">(.*?)</script>',markup,re.S)
    archive=json.loads(match.group(1))
    rows=archive['trials']
    cases=[]
    specs=[
        ('Earlier refresh succeeds',lambda y:y[1] and not y[4]),
        ('Later refresh succeeds',lambda y:y[4] and not y[1]),
        ('Refresh time is immaterial',lambda y:len(set(y[1:]))==1),
    ]
    for title,condition in specs:
        cohort=[e for e in rows if condition([x[0] for x in e['native']])]
        if cohort:
            cases.append((title,len(cohort),min(cohort,key=lambda e:uniform(e['id'],'timing_plate'))))
    def font(size):
        try:return ImageFont.truetype('DejaVuSans.ttf',size)
        except OSError:return ImageFont.load_default()
    bg='#f7f7f1';ink='#18312c';muted='#465c53'
    cols=['Observed at lift step 1','Continue','Refresh at step 1','Refresh at step 3','Refresh at step 5','Refresh at step 8']
    margin=26;cell=176;gap=16
    canvas=Image.new('RGB',(2*margin+6*cell+5*gap,145+len(cases)*252),bg)
    draw=ImageDraw.Draw(canvas)
    draw.text((margin,14),'When does refresh timing change the outcome?',font=font(31),fill=ink)
    draw.text((margin,66),'Identical starting scene. Each final frame comes from a separate physical simulator execution.',font=font(18),fill=muted)
    for i,title in enumerate(cols):draw.text((margin+i*(cell+gap),110),title,font=font(16),fill=ink)
    for j,(title,count,trial) in enumerate(cases):
        top=145+j*252
        label=f"{title}   ·   {trial['id']}   ·   {count} of {len(rows)} meet this criterion"
        draw.text((margin,top),label,font=font(17),fill=ink)
        frames=[(trial['frames'][0],None)]+[(x[1],x[0]) for x in trial['native']]
        for i,(uri,success) in enumerate(frames):
            x=margin+i*(cell+gap);y=top+30
            payload=base64.b64decode(uri.split(',',1)[1],validate=True)
            with Image.open(io.BytesIO(payload)) as frame:
                canvas.paste(frame.convert('RGB').resize((cell,cell),Image.Resampling.BICUBIC),(x,y))
            text='Decision prefix' if success is None else ('Task succeeded' if success else 'Task failed')
            color=muted if success is None else ('#176243' if success else '#963c36')
            draw.text((x,y+cell+4),text,font=font(15),fill=color)
    canvas.save(report.with_name('timing-interventions.png'))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('report',type=Path)
    render(p.parse_args().report)
