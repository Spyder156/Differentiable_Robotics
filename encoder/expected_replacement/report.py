"""Render paired cameras and all fresh counterfactual costs for the corrective timing study."""
import argparse
import base64
import io
import json
from pathlib import Path
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from donor_collect import image


def make(root):
    s=json.loads((root/'registration.json').read_text());result=json.loads((root/'results.json').read_text())
    lock=json.loads((root/'heads/lock.json').read_text());records=[]
    for i,w in enumerate(s['test']):
        with np.load(root/'windows'/(w['name']+'.npz')) as packet:
            im={}
            for view in ['front','wrist']:
                frames=[]
                for j in range(6):
                    buffer=io.BytesIO()
                    Image.fromarray(image(packet,view,j)).resize((192,192),Image.Resampling.BILINEAR).save(buffer,format='JPEG',quality=78)
                    frames.append(base64.b64encode(buffer.getvalue()).decode())
                im[view]=frames
            text=str(packet['task'])
        curves=[]
        for d in [1,2]:
            with np.load(root/'test_draws'/f"{w['name']}_{d}.npz") as f:curves.append(f['cost'].tolist())
        records.append(dict(**im,name=w['name'],task=w['task'],instruction=text,frame=w['frame'],episode=w['episode'],cost=curves,
                            cuts={k:v[i]+6 for k,v in lock['choices'].items()}))
    data=dict(records=records,result=result)
    (root/'evidence.js').write_text('window.study='+json.dumps(data,separators=(',',':'))+';')
    shutil.copy2(Path(__file__).with_name('expected.html'),root/'index.html')
    fig=plt.figure(figsize=(11.6,8.1),layout='constrained');grid=fig.add_gridspec(3,4,height_ratios=[1.2,.85,1])
    row=records[0]
    for j,k in enumerate([0,1,3,5]):
        ax=fig.add_subplot(grid[0,j]);img=Image.open(io.BytesIO(base64.b64decode(row['front'][k])));ax.imshow(img);ax.set_xticks([]);ax.set_yticks([])
        ax.set_title(('A    ' if j==0 else '')+f"Expert tick {s['query_offsets'][k]}",loc='left',fontsize=10)
    ax=fig.add_subplot(grid[1,:2]);x=np.arange(6,11)
    for cost,col,label in zip(row['cost'],['#aa5e43','#1c6375'],['Fresh pair 1','Fresh pair 2']):
        ax.plot(x,cost,'o-',color=col,label=label)
    ax.axvline(8,c='#999',lw=1,ls='--');ax.set_xticks(x);ax.set_xlabel('Second plan at command');ax.set_ylabel('Normalized command error');ax.legend(frameon=False,fontsize=8)
    ax.set_title('B    Two independent public motor draws',loc='left',fontsize=11)
    ax=fig.add_subplot(grid[1,2:]);ax.axis('off')
    for j,(kind,count,draws,calls) in enumerate([('One draw',240,1,1440),('Expected utility',240,3,3840),('Source breadth',640,1,3840)]):
        ax.text(.01,.7-j*.22,f'{kind:18} {count:>3}       {draws}        {calls:>4}',family='monospace',fontsize=10,transform=ax.transAxes)
    ax.text(.01,.94,'Source target        Windows  Draws   Calls',family='monospace',fontsize=9,transform=ax.transAxes)
    ax.set_title('C    Which use of a planning budget transfers?',loc='left',fontsize=11)
    for j,mode in enumerate(['geometry','free']):
        ax=fig.add_subplot(grid[2,j*2:j*2+2])
        for k,peer in enumerate(['single','breadth','fixed8']):
            v=result['contrasts'][mode+'_expected_vs_'+peer];m=v['mean'];lo,hi=v['task95']
            ax.errorbar(m,k,xerr=[[max(0,m-lo)],[max(0,hi-m)]],fmt='o',ms=7,c=['#1b6573','#a85e43','#646184'][k],capsize=4)
        ax.axvline(0,c='#909797',ls='--',lw=.8);ax.set_yticks([0,1,2],['One draw','Source breadth','Fixed eight']);ax.invert_yaxis();ax.set_xlabel('Command error saved by averaging source targets')
        ax.set_title(('D    Geometric turn' if j==0 else 'E    Direct scalar gate')+' · paired by task',loc='left',fontsize=11)
    fig.suptitle('Training on expected replacement utility',fontsize=18,x=.02,ha='left',weight='bold')
    fig.supxlabel(f"A–B: first registered target example, episode {row['episode']}, frame {row['frame']}. C–E: 18 trained heads, three seeds per arm, 80 fresh windows in 79 demonstrations,\n10 held-out tasks, two independent released π0.5 draws. The original plan is held fixed while averaging replacement actions only in source training.",ha='left',x=.02,fontsize=9)
    for fmt in ['pdf','svg','png']:fig.savefig(root/('expected_utility.'+fmt),dpi=160)
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('root',type=Path);a=p.parse_args();make(a.root)

