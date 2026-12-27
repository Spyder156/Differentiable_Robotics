"""One-page internal brief with images and hand paths from a measured simulator trial."""
import argparse
import base64
import html
import io
import json
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_text())


def photograph(frame,label):
    out=io.BytesIO()
    Image.fromarray(frame).save(out,format='JPEG',quality=94)
    encoded=base64.b64encode(out.getvalue()).decode()
    return f'<figure><img src="data:image/jpeg;base64,{encoded}" alt="{label}"><figcaption>{label}</figcaption></figure>'


def path_plot(trace,origin,target):
    paths=(np.array(trace)[:2,:,:2]-origin[:2])*1000
    target=(target[:2]-origin[:2])*1000
    pts=np.vstack([paths.reshape(-1,2),target,np.zeros(2)])
    lo=pts.min(0);hi=pts.max(0);center=(hi+lo)/2
    scale=min(124/max(hi[0]-lo[0],10),79/max(hi[1]-lo[1],10))
    def xy(p):
        x,y=(p-center)*scale
        return 76+x,52-y
    def line(p):
        return ' '.join(f'{x:.1f},{y:.1f}' for x,y in map(xy,p))
    svg='<svg role="img" aria-label="Measured horizontal path of the robot hand" viewBox="0 0 152 111">'
    for path,color in zip(paths,['#78547d','#087365']):
        svg+=f'<polyline points="{line(np.vstack([np.zeros(2),path]))}" stroke="{color}" fill="none" stroke-width="2"/>'
        for pt in path[7::8]:
            x,y=xy(pt);svg+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="2.1" fill="{color}"/>'
    x,y=xy(target);svg+=f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="none" stroke="#15292b" stroke-width="1.6"/>'
    x,y=xy(np.zeros(2));svg+=f'<rect x="{x-2:.1f}" y="{y-2:.1f}" width="4" height="4" fill="#15292b"/>'
    return svg+'</svg>'


def build(h):
    camera=h/'dec28_straight/confirm_reach'
    study=read(camera/'decisions.json');classifications=study['rows']
    informative=[r for r in classifications if r['inertia_mm'][-1]<=10<r['dino_mm'][-1]]
    def difference(r):
        return r['dino_mm'][-1]-r['inertia_mm'][-1]
    median=np.median([difference(r) for r in informative])
    case=min(informative,key=lambda r:(abs(difference(r)-median),r['key']))
    with np.load(camera/'scenes'/(case['key']+'.npz')) as f:
        assert f['arms'].tolist()==['dino','inertia','replay']
        illustration=path_plot(f['q'],f['q_start'],f['reference_q'][-1])
        frames=''.join([photograph(f['rgb_start'],'Shared start'),photograph(f['rgb_target'],'Requested goal'),
            photograph(f['rgb'][0,-1],'DINO endpoint'),photograph(f['rgb'][1,-1],'INERTIA endpoint')])
    second=h/'dec28_timing_values/summary.json'
    if second.is_file():
        report=read(second);r=report['rates'];c=report['paired']['signed minus direct']['mm'];ci=c['interval']
        timing=(f'On 72 fresh goal requests across 24 task IDs, the signed-turn reader finished '
                f'{r["signed"]["mm"]["mean"]:.1f} mm from the goal, the direct reader {r["direct"]["mm"]["mean"]:.1f} mm, '
                f'and fixed timing {r["fixed8"]["mm"]["mean"]:.1f} mm. Signed minus direct was '
                f'{c["mean"]:+.2f} mm (95% task interval {ci[0]:+.2f} to {ci[1]:+.2f}).')
    else:
        timing='On 132 held-out reaches, the outcome-trained signed-turn and direct readers both averaged 19.5 mm error. Fixed timing averaged 18.9 mm. Choosing the best observed schedule in hindsight gave 16.5 mm.'
    camera_text='The new encoder aligned neighboring visual displacements before context mixing. At fixed timing, prediction alone solved 68/72 familiar trials. Adding straightening solved 64/72, as did DINO. All three scored 0/24 on withheld long tasks. The original INERTIA reaching gain combines several losses and adaptation to robot images.'
    matched=h/'dec28_straight/paired_camera/cross/summary.json'
    if matched.is_file():
        r=read(matched)['all'];arms=r['arms'];lo,hi=r['task_interval_mm']
        camera_text=(f'On all 156 reaches and three matched fits, prediction alone averaged {arms["prediction"]["mm"]:.1f} mm. '
                     f'Adding straightening before mixing gave {arms["straight"]["mm"]:.1f} mm (difference interval {lo:+.1f} to {hi:+.1f} mm). '
                     'At fixed timing, prediction alone solved 68/72 familiar manipulation trials and adding straightening solved 64/72. Both scored 0/24 on withheld long tasks.')
    template=Path(__file__).with_name('dec28_brief.html').read_text()
    values=dict(FRAMES=frames,PATH=illustration,CASE=html.escape(case['key']),DINO=f'{case["dino_mm"][-1]:.1f}',INERTIA=f'{case["inertia_mm"][-1]:.1f}',TIMING=timing,CAMERA=camera_text)
    for key,value in values.items():template=template.replace('{{'+key+'}}',value)
    doc=h/'dec28-brief.html';doc.write_text(template)
    output=h/'dec28-brief.pdf'
    with tempfile.TemporaryDirectory(dir=h,prefix='brief-render-') as tmp:
        dest=Path(tmp)/'research.pdf'
        subprocess.run(['google-chrome','--headless=new','--no-sandbox','--disable-gpu','--disable-background-networking','--disable-dev-shm-usage','--no-first-run','--no-pdf-header-footer',
            '--user-data-dir='+tmp,'--print-to-pdf='+str(dest),doc.as_uri()],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        info=subprocess.check_output(['pdfinfo',str(dest)],text=True)
        if not any(line.split()==['Pages:','1'] for line in info.splitlines()):raise ValueError(info)
        content=subprocess.check_output(['pdftotext',str(dest),'-'],text=True)
        for needle in ('156','INERTIA','Next experiment','GeoAAC'):
            if needle not in content:raise ValueError(needle)
        dest.replace(output)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('hdd',type=Path)
    build(p.parse_args().hdd.resolve())
