"""Show actual images from the first registered primary contact opportunity."""
from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from score import key

def draw(root):
    cases=json.loads((root/'design.json').read_text())['cases'];first=None
    for c in cases:
        with np.load(root/'native'/(key(c)+'_smooth_ema.npz'))as f:
            if int(f['touch_at'])>=0:first=(c,int(f['touch_at']));break
    if first is None:raise ValueError('no observed tactile event across registered roster')
    c,contact=first;fig,ax=plt.subplots(4,5,figsize=(11.3,8.2));fig.subplots_adjust(left=.19,right=.985,top=.88,bottom=.09,hspace=.22,wspace=.025)
    names={'raw':'Unfiltered camera','ema':'Continuous EMA','touch':'Fast on contact','touch_late':'Fast after 20 ticks'}
    for j,(mode,label) in enumerate(names.items()):
        with np.load(root/'native'/(key(c)+'_smooth_'+mode+'.npz'))as f:
            q=f['q'];frames=f['frames'];ims=f['rgb'];n=len(f['a']);ticks=[max(0,contact-8),contact,contact+10,contact+20,contact+40];ax[j,0].text(-.10,.5,label+'\n'+('Task completed'if f['success']else'Horizon')+f' · {n} steps',transform=ax[j,0].transAxes,ha='right',va='center',fontsize=9,color='#2b453b')
            for i,tick in enumerate(ticks):
                t=min(tick,n);ind=np.flatnonzero(frames<=t)[-1];obs=int(frames[ind]);k=min(obs,n-1);a=ax[j,i];a.imshow(ims[ind]);a.set_xticks([]);a.set_yticks([])
                pulse=bool(f['pulse'][k]);tact=bool(f['touch'][k]);a.set_title(f'{obs}'+(' · touch' if tact else '')+(' · fast' if pulse else ''),fontsize=8,color='#984923'if pulse else '#355c4b');a.patch.set_edgecolor('#a04c2e'if pulse else '#315a49');a.patch.set_linewidth(1.5)
    fig.suptitle('What the same ACT motor saw around first contact',x=.03,ha='left',fontfamily='serif',fontsize=21,color='#253c32')
    fig.text(.03,.927,f"{c['suite'].upper()} task {c['task']}, state {c['init']}, seed {c['seed']}. The earliest registered EMA trajectory with a measured fingertip contact is shown, independent of success.",fontsize=8.6,color='#43584d')
    fig.text(.03,.025,'All rows use the same EMA-trained motor and the same initial physics. Columns use the reference contact time. Captions give the actual recorded camera tick.',fontsize=9,color='#43584d')
    fig.savefig(root/'native_contact.png',dpi=175,bbox_inches='tight');fig.savefig(root/'native_contact.pdf',bbox_inches='tight');plt.close(fig)
if __name__=='__main__':draw(Path(sys.argv[1]))
