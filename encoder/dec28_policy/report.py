"""Portable local report with native camera, actually applied controls and frozen counts."""
import argparse
import base64
import io
import json
import re
from pathlib import Path

import numpy as np
from PIL import Image


def jpg(frames):
    def pack(image):
        stream=io.BytesIO();Image.fromarray(image).save(stream,format='JPEG',quality=84)
        return base64.b64encode(stream.getvalue()).decode()
    return [pack(im) for im in frames]


def films(root):
    out={}
    for group,init,task,seed,suites in [('test',9,0,11,('object','10')),('disturbance',18,0,11,('object',)),
            ('follower',12,0,11,('object',)),('transfer',23,None,11,('90',)),('breakdown',11,1,11,('object',)),('joint',6,1,11,('object',)),('reward',19,3,11,('object',)),('ema',9,0,11,('object','10'))]:
        for p in sorted((root/'native'/group).glob('*/*.npz')):
            name=p.parent.name
            if not re.search(f'_{seed}_',name):continue
            if task is None:
                frozen=root/'transfer/protocol.json'
                if not frozen.is_file():continue
                selected=json.loads(frozen.read_text())['instructions'][0]['task']
            else:selected=task
            if p.stem not in {f'{su}_{selected}_{init}_r0' for su in suites}:continue
            with np.load(p) as f:
                out[group+' / '+name+' / '+str(f['suite'])+' '+str(f['task'])]=dict(rgb=jpg(f['rgb']),at=f['frames'].tolist(),
                    calls=f['calls'].tolist(),success=int(f['success']),steps=int(f['steps']),stress=bool(f['stress']),
                    gripper=np.round(np.abs(f['q'][:,6]-f['q'][:,7]),4).tolist(),overridden=np.flatnonzero(np.max(abs(f['applied']-f['proposed']),axis=1)>1.e-6).tolist(),file=str(p.relative_to(root)))
    return out


def make(root):
    audit=json.loads((root/'audit/summary.json').read_text())
    compact={k:v for k,v in audit.items() if k not in ('routers','episodic','contrasts')}
    compact['adaptation']={k:{field:r[field] for field in ('selection','native_training_episodes','effective_reward_nonzero','validation_base','validation_adapted')} for k,r in audit['episodic'].items()}
    compact['expert']={k:v['offline'] for k,v in audit['routers'].items()}
    compact['contrasts']=[c for c in audit['contrasts'] if c['collection'] in ('test','transfer','disturbance','follower','breakdown','joint','reward','ema')]
    selection=root/'figures/clips/selection.json'
    compact['clips']=json.loads(selection.read_text()) if selection.exists() else None
    tpl=Path(__file__).with_name('report_template.html').read_text()
    pipeline=root/'figures/pipeline.png'
    tpl=tpl.replace('/*PIPELINE*/',json.dumps('data:image/png;base64,'+base64.b64encode(pipeline.read_bytes()).decode() if pipeline.exists() else ''))
    content=tpl.replace('/*FIGURES*/',json.dumps(films(root),separators=(',',':'))).replace('/*DATA*/',json.dumps(compact,separators=(',',':')))
    geom=root/'geometry/example.json'
    if geom.exists() and (root/'geometry/frame_000.jpg').exists():
        g=json.loads(geom.read_text())
        g['camera']=[base64.b64encode((geom.parent/f'frame_{i:03}.jpg').read_bytes()).decode() for i in range(0,210,3)]
        section=Path(__file__).with_name('geometry_snippet.html').read_text()
        js=Path(__file__).with_name('geometry_ui.js').read_text().replace('/*GEOMETRY*/',json.dumps(g,separators=(',',':')))
        content=content.replace('<section><h2>Watch an actual',section+'<section><h2>Watch an actual').replace('</script></html>',js+'</script></html>')
    path=root/'index.html';tmp=path.with_suffix('.part');tmp.write_text(content);tmp.replace(path)
    print('Portable report bytes',path.stat().st_size)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);make(p.parse_args().root)
