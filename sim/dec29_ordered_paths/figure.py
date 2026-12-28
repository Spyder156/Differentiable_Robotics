"""Publication asset drawn only from the first registered native start."""
from pathlib import Path
import sys,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from viewer import LABEL

def render(root,single):
    r=next(x for x in json.loads((root/'protocol.json').read_text())['cases']if x['split']=='test')
    with np.load(root/'test'/(r['key']+'.npz'))as f:
        g=f['goal_q'];q=f['q'];im=f['rgb'];gi=f['goal_rgb'];m=f['methods'].tolist();geo='geometry_token' if single else 'ordered_geometry';dr='direct_token' if single else 'ordered_direct';ig=m.index(geo);id=m.index(dr)
        fig=plt.figure(figsize=(12,7.7));layout=GridSpec(4,6,figure=fig,width_ratios=[1,1,1,1,1,2.2],wspace=.04,hspace=.15)
        ticks=[0,12,24,36,64];rows=[('Requested order',gi[0]),('Opposite order',gi[1]),(LABEL[geo],im[0,ig]),(LABEL[dr],im[0,id])]
        for j,(label,cams)in enumerate(rows):
            for k,t in enumerate(ticks):
                ax=fig.add_subplot(layout[j,k]);ax.imshow(cams[t]);ax.set_xticks([]);ax.set_yticks([])
                if j==0:ax.set_title(f'Tick {t}',fontsize=9)
                if k==0:ax.set_ylabel(label,fontsize=8)
                for sp in ax.spines.values():sp.set_color('#d1d7ce')
        ax=fig.add_subplot(layout[:3,5],projection='3d')
        for v,tag,col,ls in [(g[0],'Requested','#137263','-'),(g[1],'Opposite','#b16348','--'),(q[0,ig],LABEL[geo],'#304e73','-'),(q[0,id],LABEL[dr],'#805398',':')]:
            p=(v[:,:3]-g[0,0,:3])*1000;ax.plot(*p.T,color=col,lw=1.8,ls=ls,label=tag);ax.scatter(*p[[12,24,36]].T,color=col,s=9)
        ax.set_xlabel('X, mm',fontsize=8);ax.set_ylabel('Y, mm',fontsize=8);ax.set_zlabel('Z, mm',fontsize=8);ax.tick_params(labelsize=7);ax.set_title('Measured hand positions',fontsize=10);ax.legend(loc='upper left',bbox_to_anchor=(-.01,-.11),fontsize=7,frameon=False)
        fig.suptitle('One whole-route token' if single else 'Following a pictured route',x=.07,ha='left',fontsize=17,fontfamily='serif')
        fig.text(.07,.02,f"First registered native start: LIBERO-{r['suite']} task {r['task']}, initialization {r['init']}. Both physical programs return to the same nominal goal. Every image is a simulator observation.",fontsize=8)
        fig.subplots_adjust(left=.08,right=.98,top=.91,bottom=.08);fig.savefig(root/'native_paths.pdf',bbox_inches='tight');fig.savefig(root/'native_paths.png',dpi=150,bbox_inches='tight');plt.close(fig)
if __name__=='__main__':render(Path(sys.argv[1]),'--single' in sys.argv)
