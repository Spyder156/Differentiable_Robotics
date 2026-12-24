"""Build a local interactive research report from actual policy decisions and images."""
import argparse
import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image


def read(path):
    return json.loads(path.read_text())


def image(frame):
    f=io.BytesIO()
    Image.fromarray(frame).save(f,format='PNG')
    return 'data:image/png;base64,'+base64.b64encode(f.getvalue()).decode()


def table(headers, lines):
    return '<table><thead><tr>'+''.join('<th>'+s+'</th>' for s in headers)+'</tr></thead><tbody>'+''.join(
        '<tr>'+''.join('<td>'+str(x)+'</td>' for x in line)+'</tr>' for line in lines)+'</tbody></table>'


def build(root, template):
    identity=root/'identity'
    twin=read(identity/'results.json')
    lock=read(identity/'seal.json')
    studies=[read(root/p/'analysis/outcomes.json') for p in ['evaluation','vision-target/evaluation','fresh-vision/evaluation']]
    names={'random':'Random, seeded','aperture':'Measured finger opening','inertia_detached_both':'INERTIA turn, no outcome gradient',
           'none_geometry_proprio':'Robot state + command, learned turn','raw_geometry_both':'DINO, learned turn',
           'inertia_geometry_both':'INERTIA, learned turn','raw_value_both':'DINO, free value gate','inertia_value_both':'INERTIA, free value gate'}
    values=lambda d:{x['policy']:x['successful'] for x in d['results'] if x['budget']==.5 and x['mode']=='exact_budget'}
    native=table(['Decision at lift','Native target','Camera before release','Camera after release'],
                 [['Always continue · 0 retries',*[j['always_continue'] for j in studies]],
                  *[[v,*[values(j)[k] for j in studies]] for k,v in names.items()],
                  ['Always retry · 96 retries',*[j['always_replan'] for j in studies]],
                  ['Best of two outcomes per trial',*[j['oracle'] for j in studies]]])
    names2={'continue':'Always continue','random48':'Random, 48 calls','goal_red_only':'Retry only on “red”',
            'none_value_proprio':'Robot state + goal','raw_geometry_both':'Raw DINO turn','inertia_geometry_both':'INERTIA turn',
            'relation_detached_both':'Object-relative turn without outcome credit','relation_geometry_both':'Object-relative learned turn',
            'relation_value_both':'Object-relative free value gate','always_retry':'Always retry'}
    for k,v in twin['visual']['results'].items():
        if v['secondary']:names2[k]=k.replace('_',' ').replace('pixel to turn/','RGB to turn · ').replace('matched ranking/','Matched loss · ')
    lines=[]
    for k,name in names2.items():
        a,b=[twin[s]['results'][k] for s in ['native','visual']]
        lines.append([name,a['retries'],a['success'],b['success'],str(b['both_goals'])+' / 48'])
    identity_table=table(['Decision rule','Retry calls','Native target','Camera target','Both goals placed¹'],lines)
    trials={}
    for uid in sorted({r['id'].rsplit('_',1)[0] for r in lock['rows']}):
        with np.load(identity/'visual'/(uid+'.npz')) as z:
            frames=z['rgb']
        with np.load(identity/'prefixes'/(uid+'.npz')) as z:
            prefix=[image(z['rgb'][t]) for t in [0,11,21,31]]
        met=read(identity/'visual'/(uid+'.json'))
        trials[uid]=dict(prefix=prefix,terminal=[image(f) for f in frames[1:]],success=met['success'],choices={})
        for name in ('relation_geometry_both','inertia_geometry_both','none_value_proprio','relation_detached_both'):
            bits=lock['policies'][name]
            trials[uid]['choices'][name]=[bool(bits[next(j for j,r in enumerate(lock['rows']) if r['id']==uid+'_'+c)]) for c in ['white','red']]
    timing=read(root/'timing/analysis/outcomes.json')
    timing_rows=[[x['policy'].replace('_',' '),x['calls'],x['successes'],
                 ' / '.join(str(x['time_distribution'][str(t)]) for t in (1,3,5,8))]
                 for x in timing['results'] if x['mode']=='sequential']
    tr=table(['Causal first crossing','Calls','Placed / 96','Calls at steps 1 / 3 / 5 / 8'],timing_rows)
    links={'evaluation/report/prospective-report.html':'Single-mug native target',
           'vision-target/evaluation/report/prospective-report.html':'Pre-release camera',
           'fresh-vision/evaluation/report/prospective-report.html':'Post-release camera'}
    for p in sorted((root/'timing/report').glob('*.html')):links[str(p.relative_to(root))]='Four-opportunity native playback'
    sections=[f'<a href="{p}">{s} ↗</a>' for p,s in links.items() if (root/p).is_file()]
    body=template.read_text()
    slots=dict(SINGLE=native,IDENTITY=identity_table,TIMING=tr,CLOCKCOUNT=str(timing['refresh_time_changes_outcome']),
               CLOCKCEILING=str(timing['best_unconstrained']),CLOCKCONT=str(timing['never']),
               CEILING=str(twin['visual']['upper_bound']),GALLERY=json.dumps(trials,separators=(',',':')),
               MANIFOLD=json.dumps(read(identity/'trajectory_display.json'),separators=(',',':')),LINKS=' &nbsp; '.join(sections))
    for k,v in slots.items():body=body.replace('@@'+k+'@@',v)
    if '@@' in body:raise ValueError('Unresolved data slot')
    (root/'index.html').write_text(body)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args()
    build(a.root,Path(__file__).with_name('overview.html'))
