"""Publication figures using the actual held-out cameras, codes and physical outcomes."""
import argparse,base64,io,json
from pathlib import Path
import numpy as np
from PIL import Image
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec


def save(fig,root,name):
    for ext in ('png','pdf'):fig.savefig(root/(name+'.'+ext),bbox_inches='tight',dpi=165,facecolor='#fbfcf8')
    plt.close(fig)


def run(root):
    e=json.loads((root/'example.json').read_text());data=json.loads((root/'summary.json').read_text())
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'font.family':'DejaVu Sans','text.color':'#19373b','axes.labelcolor':'#19373b'})
    fig=plt.figure(figsize=(13.3,7.5),layout='constrained');gs=GridSpec(2,4,height_ratios=[1.,1.18],figure=fig)
    for j,i in enumerate(np.linspace(0,len(e['frames'])-1,4).astype(int)):
        ax=fig.add_subplot(gs[0,j]);ax.imshow(Image.open(io.BytesIO(base64.b64decode(e['images'][i]))));ax.axis('off');ax.set_title('Camera frame '+str(e['frames'][i]),loc='left',fontsize=11)
    names=['DINO','INERTIA v1c','Straightened with mild guard','Straightened with covariance guard']
    for j,(name,title) in enumerate(zip(names,['Frozen DINO','INERTIA v1c','Mild guard + straightening','Covariance guard + straightening'])):
        ax=fig.add_subplot(gs[1,j],projection='3d');m=e['models'][name];p=np.asarray(m['pc']);ax.plot(*p.T,color='#287680',lw=1.5)
        ax.scatter(*p[0],c='#238a57',s=23);ax.scatter(*p[-1],c='#b34c29',s=25)
        ax.set_title(title+'\n'+f"rank {m['rank']:.2f} · top 3 {m['top3']*100:.1f}%",fontsize=10)
        ax.set_xlabel('PC1',fontsize=8,labelpad=-3);ax.set_ylabel('PC2',fontsize=8,labelpad=-3);ax.set_zlabel('PC3',fontsize=8,labelpad=-3);ax.tick_params(labelsize=7,pad=-2);ax.view_init(16,-52)
    fig.suptitle('The same held-out robot trajectory under four visual representations',fontweight='bold',fontsize=19,x=.02,ha='left')
    fig.supxlabel('Separate axes fitted on source scenes. Green and orange denote start and end. Rank and top-three energy use the full scene-token covariance of this episode.',fontsize=10)
    save(fig,root,'heldout_trajectory')
    fig=plt.figure(figsize=(12,6.4),layout='constrained');gs=GridSpec(2,4,height_ratios=[1.,1.05],figure=fig)
    key='fresh_spatial_0_23'
    with np.load(root/'physical/episodes'/(key+'.npz')) as f:
        ims=[f['history'][-1],f['hold'][-1],f['close'][-1],f['translate'][-1]];ref=f['hold_q'][-1]
        titles=['Shared starting state','Hold','Close gripper','Translate arm']
        for j,(im,name) in enumerate(zip(ims,titles)):
            ax=fig.add_subplot(gs[0,j]);ax.imshow(im);ax.axis('off')
            if j:
                q=f[['hold_q','close_q','translate_q'][j-1]][-1];jaw=1000*abs((q[6]-q[7])-(ref[6]-ref[7]));hand=1000*np.linalg.norm(q[:3]-ref[:3]);name+=f'\nΔjaw {jaw:.1f} mm · Δhand {hand:.1f} mm'
            ax.set_title(name,fontsize=10)
    names=[x for x in ['Raw DINO','Causal EMA','INERTIA v1c','Guarded small prediction','Guarded small straight','Spatial transport'] if x in data['methods']]
    y=np.arange(len(names));metrics=[('physical_event_accuracy','Recognize a physical event'),('goal_planning_accuracy','Select a command for a goal image')]
    for j,(m,label) in enumerate(metrics):
        ax=fig.add_subplot(gs[1,2*j:2*j+2]);vals=np.array([data['methods'][k][m]['value'] for k in names]);ci=np.array([data['methods'][k][m]['interval'] for k in names])
        ax.errorbar(100*vals,y,xerr=100*np.stack([vals-ci[:,0],ci[:,1]-vals]).clip(0),fmt='o',color='#246975',capsize=3)
        ax.axvline(100/3,ls=':',color='#a45531');ax.set_yticks(y,names if not j else ['']*len(names));ax.set_xlim(0,100);ax.set_xlabel('Accuracy (%)');ax.set_title(label,loc='left',fontsize=12);ax.invert_yaxis();ax.grid(axis='x',alpha=.12)
    fig.suptitle('Reading an action from two images and planning one are different tests',x=.02,ha='left',fontweight='bold',fontsize=17)
    fig.supxlabel('Sixteen fresh native starts in eight tasks; paired registers, three model seeds. Intervals resample tasks. Both balanced event classification and 3-way goal matching have a 33.3% chance level.',fontsize=9)
    save(fig,root,'physical_readout_vs_planning')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();run(a.root)

