"""Paper figure using one real successful manipulation and its actual enriched representations."""
from pathlib import Path
import sys
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch

def make(root):
    sample=root/'joint/native/turn_11_turn/spatial_t00_i18.npz'
    checkpoint=root/'joint/models/turn_11.pt'
    if not sample.exists() or not checkpoint.exists():return
    with np.load(sample) as f:
        frames=f['frames'];rgb=f['rgb'];cuts=f['launch'];q=f['q'];z=f['z'].astype('f')
        path=f['enriched_at_two'].astype('f');ticks=f['boundary_ticks'][f['boundary_ticks']%12==2];n=int(f['steps'])
    state=torch.load(checkpoint,map_location='cpu',weights_only=True)['state']
    ref=(z-state['vm'].numpy())/state['vs'].numpy()
    raw=np.stack([ref[t-2:t+1] for t in ticks]);assert raw.shape==path.shape
    cloud=np.concatenate([raw.reshape(-1,2304),path.reshape(-1,2304)])
    mean=cloud.mean(0);_,s,basis=np.linalg.svd(cloud-mean,full_matrices=False)
    origin=(raw-mean)@basis[:3].T;mixed=(path-mean)@basis[:3].T
    colors=['#34756d','#b0623d','#54769a','#897298']
    ink='#1b3037';gray='#52666c';pale='#d7dedb'
    fig=plt.figure(figsize=(14.1,8),facecolor='white')
    board=fig.add_axes([0,0,1,1]);board.set(xlim=(0,1),ylim=(0,1));board.axis('off')
    def label(x,y,s,size=10,weight='normal',color=ink,**kw):board.text(x,y,s,fontsize=size,weight=weight,color=color,transform=board.transAxes,**kw)
    label(.045,.939,'Learning an action clock from visual motion',27,'bold')
    label(.046,.893,'A goal-conditioned representation connects observed physical change to the timing and content of the next motor plan.',13,color=gray)
    boxes=[(.046,.175,'Observe','Exterior RGB, measured pose, fingers,\nand the previous applied command.'),
           (.252,.186,'Encode','INERTIA maps each image to a scene\nvector and a 4 × 4 spatial grid.'),
           (.469,.222,'Mix the observed history','Attention combines frames, commands\nand the task in a shared 2,304-D path.'),
           (.722,.233,'Choose and execute','A full-space turn can trigger a new plan.\nThe decoder issues an ordered sequence.')]
    for i,(x,w,title,desc) in enumerate(boxes):
        board.add_patch(FancyBboxPatch((x,.706),w,.133,boxstyle='round,pad=.006,rounding_size=.01',lw=1,edgecolor=pale,facecolor='#f4f7f3'))
        label(x+.009,.794,title,13,'bold');label(x+.009,.734,desc,9.2,color=gray,linespacing=1.35)
        if i<3:board.add_patch(FancyArrowPatch((x+w+.007,.77),(boxes[i+1][0]-.008,.77),arrowstyle='-|>',mutation_scale=14,color=gray,lw=1.2))
    label(.046,.639,'One recorded bowl placement',16,'bold')
    label(.046,.605,'LIBERO-Spatial 0 · start 18 · geometric timing, seed 11 · 74 applied controls · native goal completed',10,color=gray)
    label(.046,.545,'A  |  Camera observations',12,'bold')
    label(.366,.545,'B  |  Representation at decision time',12,'bold')
    label(.70,.545,'C  |  Executed chunks',12,'bold')
    for j,t in enumerate((0,32,64)):
        ix=int(np.searchsorted(frames,t,side='right')-1)
        ax=fig.add_axes([.046+j*.095,.319,.089,.175]);ax.imshow(rgb[ix]);ax.axis('off');ax.set_title(f'Tick {frames[ix]}',fontsize=9,color=gray)
    # Show both paths in one set of axes. Draw only consecutive observed triples.
    ax=fig.add_axes([.366,.295,.297,.214],projection='3d')
    for a,color,marker in [(origin,'#a2b3af','o'),(mixed,'#1c7265','o')]:
        for tri in a:ax.plot(*tri.T,color=color,marker=marker,ms=2.8,lw=1.5)
    ax.view_init(elev=22,azim=-57);ax.set_axis_off()
    label(.382,.286,'●  INERTIA',9,color='#69847d');label(.482,.286,'●  Goal-conditioned mixer',9,color='#1c7265')
    ax=fig.add_axes([.702,.283,.25,.232],projection='3d')
    for j,(a,b) in enumerate(zip(cuts,list(cuts[1:])+[n])):
        tr=q[a:min(b+1,n),:3];ax.plot(*tr.T,lw=2.7,color=colors[j%4]);ax.scatter(*q[a,:3],s=12,color=colors[j%4])
    ax.view_init(elev=25,azim=-50);ax.set_axis_off()
    label(.047,.236,'The robot approaches the bowl, lifts it,\nand places it on the plate.',9.5,color=gray,linespacing=1.4)
    label(.366,.236,'Each segment shows three adjacent observations.\nBoth paths share the same three plotting axes.',9.5,color=gray,linespacing=1.4)
    label(.70,.236,'Colors identify successive issued plans on the\nmeasured end-effector path. Dots mark replans.',9.5,color=gray,linespacing=1.4)
    board.plot([.046,.955],[.178,.178],lw=.8,color=pale)
    label(.046,.129,'Training signal',12,'bold')
    label(.171,.131,'Joint motor',10.5,'bold');label(.171,.074,'An error at any control inside a chunk\ncan train the mixer and the decoder.',10,color=gray,linespacing=1.4)
    label(.565,.131,'Frozen motor',10.5,'bold');label(.565,.074,'Replay the same physical prefix. Compare whole-task outcomes\nafter requesting a new π0.5 sequence early or late.',10,color=gray,linespacing=1.4)
    out=root/'reader';out.mkdir(exist_ok=True)
    fig.savefig(out/'architecture.png',dpi=165);fig.savefig(out/'architecture.pdf');plt.close(fig)
if __name__=='__main__':make(Path(sys.argv[1]))
