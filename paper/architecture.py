"""Publication-scale system diagram of signal flow and training credit."""
from matplotlib import pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def architecture(out):
    fig,ax=plt.subplots(figsize=(8.1,3.45))
    fig.subplots_adjust(0,0,1,1);ax.set(xlim=(0,12.3),ylim=(0,5));ax.axis('off')
    ink='#21443c';green='#daebe4';light='#f1f0e8';rust='#9a4b2c'
    def box(x,y,w,h,title,sub,fill):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=0.035,rounding_size=0.13',lw=1,ec=ink,fc=fill))
        ax.text(x+w/2,y+.65*h,title,ha='center',va='center',fontsize=8.8,fontweight='bold',color=ink)
        ax.text(x+w/2,y+.28*h,sub,ha='center',va='center',fontsize=7.3,color=ink,linespacing=1)
    def line(points,color=ink,dashed=False):
        xs,ys=zip(*points)
        ax.plot(xs[:-1],ys[:-1],lw=1.2,color=color,ls='--' if dashed else '-')
        ax.add_patch(FancyArrowPatch(points[-2],points[-1],arrowstyle='-|>',mutation_scale=10,lw=1.15,
                                     color=color,linestyle='--' if dashed else '-',shrinkA=0,shrinkB=1))
    box(.12,3.40,2.20,.95,'Camera + instruction','Task-conditioned scene',light)
    box(.12,2.13,2.20,.95,'Pose + gripper','Measured state, prior action',light)
    box(2.94,2.72,1.9,1.00,'Causal mixer','Enriched history',green)
    box(5.47,2.72,2.06,1.00,'Fixed turn rule','Latent angle + token age',light)
    box(8.14,2.72,1.98,1.00,'New destination','Prior + learned residual',green)
    box(8.14,.85,1.98,1.00,'Feedback decoder','Scene + destination',light)
    box(10.74,.85,1.39,1.00,'Robot','7-D command',light)
    line([(2.35,3.85),(2.59,3.85),(2.59,3.45),(2.90,3.45)])
    line([(2.35,2.61),(2.59,2.61),(2.59,2.97),(2.90,2.97)])
    line([(4.87,3.22),(5.44,3.22)])
    line([(7.56,3.22),(8.12,3.22)])
    ax.text(7.84,3.44,'cut',ha='center',fontsize=7,color=ink)
    line([(9.13,2.68),(9.13,1.90)])
    ax.text(9.27,2.30,'held within a chunk',ha='left',va='center',fontsize=7,color=ink)
    line([(10.15,1.35),(10.71,1.35)])
    line([(1.15,4.39),(1.15,4.68),(10.47,4.68),(10.47,1.68),(10.17,1.68)])
    ax.text(5.90,4.69,'Fresh visual observation at every control tick',ha='center',va='bottom',fontsize=7.5,color=ink)
    line([(3.89,2.67),(3.89,2.35),(8.25,2.35),(8.25,2.67)])
    ax.text(6.05,2.36,'Mixed state supplies token content',ha='center',va='bottom',fontsize=7,color=ink)
    ax.text(.13,1.40,'Training signal',fontsize=8.8,color=rust,fontweight='bold')
    ax.text(.13,1.04,'Action error and the cost of\nrefreshing versus continuing',fontsize=7.6,color=rust,va='top')
    line([(2.58,1.20),(3.44,1.20),(3.44,2.67)],rust,True)
    line([(2.58,.95),(2.85,.95),(2.85,.49),(7.83,.49),(7.83,2.08),(8.69,2.08),(8.69,2.67)],rust,True)
    ax.text(5.16,.17,'Dashed paths show which learned components receive credit during training.',fontsize=7.2,ha='center',color=rust)
    fig.savefig(out/'architecture.pdf',bbox_inches='tight',pad_inches=.03)
    fig.savefig(out/'architecture.png',dpi=320,bbox_inches='tight',pad_inches=.03)
    fig.savefig(out/'architecture.svg',bbox_inches='tight',pad_inches=.03)
    plt.close(fig)
