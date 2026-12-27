"""Render every held-out native intervention, its two actual continuations and the frozen decisions."""
import argparse
import base64
import io
import json
from pathlib import Path
import numpy as np
from PIL import Image


def pic(frame):
    b=io.BytesIO();Image.fromarray(frame).save(b,format='JPEG',quality=77);return base64.b64encode(b.getvalue()).decode()


def build(h):
    root=h/'dec28_clock';cases=json.loads((root/'protocol.json').read_text())['forks']['test']
    if len(list((root/'branches_test').glob('*.npz')))!=4*len(cases):return False
    out=h/'dec28-forks';(out/'cases').mkdir(exist_ok=True,parents=True)
    menu=[];readers={}
    if (root/'readers.json').exists():
        r=json.loads((root/'readers.json').read_text())
        for i,row in enumerate(r['rows']):
            if row['part']=='test':
                readers[(row['key'],row['shock'])]={k:int(r['selection'][k][i]) for k in ('straight_signed','straight_direct','straight_forecast_signed','straight_forecast_direct')}
    for case in cases:
        key='{suite}_t{task:02}_i{init:02}'.format(**case)
        with np.load(root/'prefixes'/(key+'.npz')) as f:
            d=dict(key=key,instruction=str(f['name']),issued=int(f['query'][-1]),at=int(f['at']),eligible=bool(f['eligible']),
                   plan=f['plan'][-1].tolist(),k=int(f['geo'][-1]),before=pic(f['issue_rgb']),variants={})
        decisions=[];outcome=[]
        for shock in (0,1):
            prior=None;res=[]
            for early in ('late','early'):
                with np.load(root/'branches_test'/(key+f'_s{shock}_{early}.npz')) as f:
                    signal=tuple(f[k].tobytes() for k in ('decision_rgb','decision_wrist','decision_q'))
                    if prior is not None and prior!=signal:raise ValueError('Different pre-action observations')
                    prior=signal
                    if early=='late':decisions.append(f['decision_rgb'].copy())
                    result=dict(success=bool(f['success']),n=int(f['n']),cuts=f['queries'].tolist(),ticks=f['ticks'].tolist(),
                                rgb=[pic(fr) for fr in f['rgb']],wrist=[pic(fr) for fr in f['wrist']])
                    d['variants'][f'{shock}_{early}']=result;res.append(result['success'])
            outcome.append(res)
        diff=np.abs(decisions[1].astype(float)-decisions[0]).mean(-1)
        d['difference']=pic(np.uint8(np.clip(8*diff,0,255)))
        d['reader']=[readers.get((key,s),{}) for s in (0,1)];d['outcome']=outcome
        text='window.showNativeCase('+json.dumps(d,separators=(',',':'))+');'
        dest=out/'cases'/(key+'.js');tmp=dest.with_suffix('.part');tmp.write_text(text);tmp.replace(dest)
        menu.append(dict(key=key,goal=d['instruction'],outcome=outcome))
    page=Path(__file__).with_name('dec28_fork_view.html.in').read_text().replace('/*MENU*/',json.dumps(menu,separators=(',',':')))
    dest=out/'index.html';tmp=dest.with_suffix('.part');tmp.write_text(page);tmp.replace(dest)
    return True


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hdd',type=Path);build(p.parse_args().hdd)
