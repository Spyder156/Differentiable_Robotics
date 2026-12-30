"""Photograph the same scene under two opposite displacements at real native ticks."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from audit import digest, write


def render(root, rebuild=False):
    folder=root/'reader/figures'
    folder.mkdir(parents=True,exist_ok=True)
    prefix=folder/'opposite_physical_pulse'
    receipt=prefix.with_suffix('.json')
    if not rebuild and receipt.exists() and all(prefix.with_suffix(ext).is_file() for ext in ('.png','.pdf')):
        return
    response=root/'physical_pulse_response.json'
    if not response.is_file():
        return
    scores=json.loads(response.read_text())['cohorts'].get('stress/9600',{}).get('turn',{})
    rows=[r for r in scores.get('rows',[]) if r['tag']=='turn_11_live']
    if len(rows)!=12:
        return
    row=min(rows,key=lambda r:hashlib.sha256(('fair-motion-pulse-figure-v1|'+r['case']).encode()).hexdigest())
    base=root/'stress/9600/trials/turn_11_live'
    positive=base/row['positive']
    negative=base/row['negative']
    query=row['first_different_query']
    with np.load(positive) as p,np.load(negative) as m:
        frames=np.intersect1d(p['frames'],m['frames'])
        event=query if query is not None else int(frames[-1])
        after=frames[frames>=event]
        last=int(after[0] if len(after) else frames[-1])
        selected=[18,24,last]
        fig=plt.figure(figsize=(11.2,11.5),facecolor='#faf9f4')
        fig.subplots_adjust(left=.12,right=.98,top=.80,bottom=.12,wspace=.16,hspace=.31)
        gr=fig.add_gridspec(4,3)
        fig.text(.05,.961,'Does the clock react to the side of a physical displacement?',fontsize=18,
                 fontfamily='DejaVu Serif',weight='bold',color='#163a32')
        fig.text(.05,.922,row['task'].replace('_',' '),fontsize=12,color='#183f37')
        fig.text(.05,.891,'Same starting scene and motor. The target moves +30 mm or −30 mm in world y after control 22.',
                 fontsize=10,color='#435750')
        fig.text(.05,.865,'The first changed camera can reach the actor at control 23. Archived photographs are sampled every six controls.',
                 fontsize=10,color='#435750')
        headings=['Before either displacement','First stored post-shift view',
                  'At/after first different query' if query is not None and len(after) else 'Last common stored view']
        for j,tick in enumerate(selected):
            for i,(tape,field,name) in enumerate([(p,'rgb','Exterior · +30 mm'),(m,'rgb','Exterior · −30 mm'),
                                                  (p,'wrist_rgb','Wrist · +30 mm'),(m,'wrist_rgb','Wrist · −30 mm')]):
                ax=fig.add_subplot(gr[i,j])
                k=int(np.flatnonzero(tape['frames']==tick)[0])
                ax.imshow(tape[field][k],interpolation='nearest')
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_color('#b8c5bb')
                if i==0:
                    ax.set_title(f'{headings[j]}\nTick {tick}  ·  {tick/20:.2f} s',fontsize=10,color='#173a32')
                if j==0:
                    ax.set_ylabel(name,fontsize=10,color='#173a32')
        qtext=f'First different query at tick {query}.' if query is not None else 'The two schedules agree until the shorter episode ends.'
        fig.text(.06,.072,qtext+'  The comparison above uses the first common stored camera frame at or after that query when available.',
                 fontsize=9,color='#354c43')
        fig.text(.06,.044,'All 12 seed-11 task/layout pairs were eligible. A fixed hash of the case ID chose this example.',
                 fontsize=9,color='#354c43')
        fig.savefig(prefix.with_suffix('.png'),dpi=120,facecolor=fig.get_facecolor())
        fig.savefig(prefix.with_suffix('.pdf'),facecolor=fig.get_facecolor(),metadata={'CreationDate':None,'ModDate':None})
        plt.close(fig)
    write(receipt,dict(case=row['case'],task=row['task'],positive=str(positive.relative_to(root)),
                       negative=str(negative.relative_to(root)),positive_sha256=digest(positive),negative_sha256=digest(negative),
                       selection='Minimum SHA256 of fair-motion-pulse-figure-v1| followed by case ID across all 12 seed-11 pairs.',
                       recorded_ticks=selected,first_different_query=query,png_sha256=digest(prefix.with_suffix('.png')),
                       pdf_sha256=digest(prefix.with_suffix('.pdf'))))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('native',type=Path)
    p.add_argument('--rebuild',action='store_true')
    a=p.parse_args()
    render(a.native,a.rebuild)
