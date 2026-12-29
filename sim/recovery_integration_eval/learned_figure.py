"""Show a gained and a lost native ACT case beside all registered teaching groups."""
import argparse
import hashlib
from pathlib import Path
from textwrap import fill

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import digest, read, save


def draw(root):
    table=read(root/'analysis/live_native.json')
    logs=read(root/'analysis/live_cases.json')
    assert set(table['motor_vs_ordinary'])=={'11','22','33'}
    wins=[];losses=[]
    for seed in table['motor_vs_ordinary']:
        ordinary=logs[f'ordinary_{seed}_fixed'];corrected=logs[f'corrected_{seed}_fixed']
        for identifier in sorted(ordinary):
            a=ordinary[identifier];b=corrected[identifier]
            if a['goal']!=b['goal']:
                (wins if b['goal'] else losses).append((seed,identifier))
    def key(x):
        return hashlib.sha256(('/'.join(('three-seed-motor-figure',*x))).encode()).digest()
    out=root/'reader/evidence';fig=plt.figure(figsize=(13.6,8.3),facecolor='#fbfaf6')
    grid=fig.add_gridspec(2,4,left=.035,right=.975,top=.81,bottom=.065,
                         height_ratios=[1,1],width_ratios=[1,1,1,1.25],hspace=.5,wspace=.16)
    fig.text(.035,.951,'What changed when ACT learned the recovery commands?',fontsize=21,color='#183c38',weight='bold')
    fig.text(.035,.904,'Identical fixed-ten deployment on 90 physical starts. Each row shows a matched adaptation seed. The aggregates use all three seeds.',fontsize=12,color='#425e57')
    manifest=[]
    for i,(title,pool) in enumerate((('A gained goal',wins),('A lost goal',losses))):
        seed,identifier=min(pool,key=key);row=logs[f'ordinary_{seed}_fixed'][identifier]
        header_y=.852-i*.419
        fig.text(.035,header_y,f'{title}   ·   seed {seed}, layout {row["init"]}, {row["mode"].replace("_"," ")}',fontsize=12,weight='bold',color='#183c38')
        fig.text(.45,header_y,row['instruction'].capitalize(),fontsize=10,color='#425e57')
        record={'example':title,'seed':seed,'id':identifier,'eligible':len(pool),'frames':[]}
        for j,(family,when,caption) in enumerate((('ordinary',0,'Shared start'),('ordinary',-1,'Ordinary ACT'),('corrected',-1,'Recovery-trained ACT'))):
            path=root/'native/test/live'/f'{family}_{seed}_fixed'/(identifier+'.npz')
            with np.load(path) as z:
                img=z['rgb'][when];wrist=z['wrist'][when];tick=int(z['frames'][when]);goal=bool(z['success'])
            ax=fig.add_subplot(grid[i,j]);ax.imshow(img);ax.set_axis_off()
            inset=ax.inset_axes([.62,.015,.36,.36]);inset.imshow(wrist);inset.set_xticks([]);inset.set_yticks([])
            for spine in inset.spines.values():spine.set_color('white')
            ax.set_title(caption,fontsize=11,pad=4)
            status='Start' if when==0 else ('Goal reached' if goal else 'Timed out')
            ax.text(.5,-.06,f'{status}  ·  tick {tick}',ha='center',va='top',transform=ax.transAxes,fontsize=10)
            record['frames'].append(dict(policy=family,tick=tick,archive=digest(path),status=status))
        manifest.append(record)
        if i==0:
            source=fig.add_subplot(grid[i,3]);source.set_axis_off()
            lines=[('Unique paired starts','90'),('Adaptation seeds','3'),('Corrected-only goals',str(len(wins))),('Ordinary-only goals',str(len(losses)))]
            source.text(0,.98,'Across all 270 pairs',size=14,weight='bold',va='top',color='#183c38')
            for j,(label,value) in enumerate(lines):
                y=.77-.15*j;source.text(0,y,label,fontsize=11);source.text(1,y,value,ha='right',fontsize=12,weight='bold')
            source.text(0,.08,fill('The two photosets were selected by a fixed hash from all gains and losses. Camera insets show the matching wrist view.',47),size=9,va='top',color='#425e57')
        else:
            source=fig.add_subplot(grid[i,3]);source.set_axis_off()
            source.text(0,.98,'Where the gains occurred',size=14,va='top',weight='bold',color='#183c38')
            for j,(scope,label) in enumerate([('taught','Successful teaching'),('enrolled_without_positive','Enrolled, zero successes'),('withheld','Unseen instructions')]):
                rec=table['paired_across_seeds'][scope];y=.73-.24*j
                source.text(0,y,label,size=11,weight='bold')
                source.text(0,y-.1,f"Ordinary {rec['b']} → corrected {rec['a']} of {rec['n']}",size=10)
    fig.text(.035,.017,'Source coverage is fixed by instruction. Both motors share one pretrained ACT, ordinary training data, recovery-state inputs and update budget.',fontsize=9,color='#425e57')
    for ext in ('png','pdf'):fig.savefig(out/f'learned-motor-native.{ext}',dpi=155,facecolor=fig.get_facecolor())
    plt.close(fig);save(out/'learned-motor-native.json',dict(selection='Smallest SHA-256 of three-seed-motor-figure/seed/id within each discordant outcome',cases=manifest,groups=table['paired_across_seeds']))

if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('root',type=Path);draw(parser.parse_args().root)
