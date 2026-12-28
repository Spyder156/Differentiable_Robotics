"""A reproducible contact sheet of paired physical roll-ins and transfers."""
from pathlib import Path
import json,sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

def make(root):
    spec=json.loads((root/'protocol.json').read_text());src=spec['source'][0];tst=spec['test'][0]
    k=lambda c:f"{c['suite']}_t{c['task']:02d}_i{c['init']:02d}"
    rows=[('Expert roll-in',root/'source'/(k(src)+'_expert.npz')),('Teacher after cold roll-in',root/'source'/(k(src)+'_mixed.npz')),('ACT teacher',root/'test'/(k(tst)+'_teacher.npz')),('Teacher-visit student',root/'test'/(k(tst)+'_expert_fixed_11.npz')),('Corrective student',root/'test'/(k(tst)+'_corrective_fixed_11.npz'))]
    fig,axes=plt.subplots(5,5,figsize=(11,9.1));fig.subplots_adjust(left=.175,right=.995,top=.91,bottom=.07,hspace=.21,wspace=.035)
    for j,(label,path)in enumerate(rows):
        with np.load(path)as z:
            ticks=z['rgb_tick'];ims=z['rgb'];ac=z['applied'];end=len(ac);axes[j,0].text(-.14,.5,label+'\n'+('Success'if z['success']else'Horizon')+f' · {end} controls',ha='right',va='center',transform=axes[j,0].transAxes,fontsize=9,color='#203b39')
            wanted=[0,16,32,48,end] if j<2 else [0,30,50,70,end]
            for n,t in enumerate(wanted):
                ax=axes[j,n];i=np.flatnonzero(ticks<=t)[-1];tt=int(ticks[i]);ax.imshow(ims[i]);ax.set_xticks([]);ax.set_yticks([])
                who='';color='#3d5559'
                if j<2 and tt<end:
                    if z['is_teacher'][tt]:who=' · ACT';color='#2e7662'
                    else:who=' · cold student';color='#a84f31'
                ax.set_title(f't = {tt}'+who,fontsize=8,color=color,pad=2)
                for sp in ax.spines.values():sp.set_color(color);sp.set_linewidth(.7)
    fig.suptitle('Corrective imitation on the robot’s own physical states',x=.04,ha='left',fontsize=18,fontfamily='serif',color='#183533')
    fig.text(.04,.942,'Same scene and seed within each comparison. Source rows share the first registered training state. Deployment rows share the first registered test state.',fontsize=8.8,color='#405c55')
    fig.text(.04,.025,'Exterior native camera. The two students use an identical fixed launch clock. Times label the last recorded frame at or before each target tick.',fontsize=8.8,color='#405c55')
    fig.savefig(root/'native_recovery.png',dpi=165,bbox_inches='tight');fig.savefig(root/'native_recovery.pdf',bbox_inches='tight');plt.close(fig)
if __name__=='__main__':make(Path(sys.argv[1]))
