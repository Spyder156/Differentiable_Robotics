"""Publication-size vector summary of the actual joint route and its exact gradient intervention."""
from pathlib import Path
import sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch,FancyArrowPatch


def make(out):
    out.mkdir(parents=True,exist_ok=True)
    fig,ax=plt.subplots(figsize=(13.2,6.2),layout='constrained')
    ax.set(xlim=(0,13.2),ylim=(0,6.2));ax.axis('off')
    dark='#142a34';green='#276858';amber='#9d571d';slate='#55717b'
    def panel(x,y,w,h,title,body,bg='#eff4f2',edge='#79948c'):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.07,rounding_size=.1',facecolor=bg,edgecolor=edge,linewidth=1.35))
        ax.text(x+.13,y+h-.19,title,weight='bold',color=dark,fontsize=10.5,va='top')
        ax.text(x+.13,y+h-.56,body,fontsize=9.3,color=dark,va='top',linespacing=1.35)
    def arrow(x,y,X,Y,c=slate,ls='-',rad=0.):
        ax.add_patch(FancyArrowPatch((x,y),(X,Y),arrowstyle='-|>',mutation_scale=12,color=c,
                      connectionstyle=f'arc3,rad={rad}',lw=1.6,linestyle=ls,shrinkA=2,shrinkB=2))
    ax.text(.05,6.02,'Learning where a robot should refresh its action plan',fontsize=20,weight='bold',color=dark,va='top')
    ax.text(.06,5.55,'Single-frame visual geometry feeds a causal, task-conditioned policy. Boundary credit can reach the image encoder.',fontsize=11,color=slate)
    ax.text(.06,5.11,'A   Inference on a live robot observation',fontsize=12,weight='bold',color=green)
    panel(.10,3.62,2.04,1.19,'External camera','Frozen DINO + PCA\n17 spatial cells × 32')
    panel(2.50,3.62,2.01,1.19,'Unmixed frame','Trainable visual encoder\nNo task or robot input')
    panel(4.95,3.62,2.09,1.19,'Per-frame fusion','Instruction, arm, fingers,\nprevious applied action')
    panel(7.52,4.04,2.10,.97,'Learned clock','GRU → signed turn or scalar',bg='#e5f2ed',edge=green)
    panel(7.52,2.66,2.10,.97,'Six-frame ACT','20 arm–gripper controls',bg='#e5f2ed',edge=green)
    panel(10.19,3.62,2.73,1.19,'LIBERO physics','Execute one command\nand observe the next frame')
    for a,b in [(2.18,2.45),(4.54,4.90)]:arrow(a,4.21,b,4.21)
    arrow(7.09,4.27,7.48,4.49);arrow(7.05,4.0,7.47,3.18);arrow(8.57,4.01,8.57,3.66,green)
    arrow(9.67,3.16,10.14,3.95)
    ax.plot([11.55,11.55,1.11],[3.57,2.28,2.28],lw=1.25,color=slate)
    arrow(1.11,2.28,1.11,3.55)
    ax.text(4.64,2.36,'One camera and measured robot state per control',ha='center',size=8.8,color=slate)
    ax.text(.06,1.98,'B   Joint training from the cost of a refresh',fontsize=12,weight='bold',color=amber)
    panel(.10,.42,3.80,1.20,'Counterfactual action costs','Compare all nine split phases (6–14).\nKeep the original plan before each split.',bg='#fff5e9',edge=amber)
    panel(4.50,.42,3.42,1.20,'Differentiable first crossing','Weight the nine costs by the probability\nof the clock first firing at that phase.',bg='#fff5e9',edge=amber)
    panel(8.55,.42,4.37,1.20,'Where placement gradients flow','Full: clock → mixer → frame encoder.\nStopped: clock learns, gradient ends at its input.',bg='#fff5e9',edge=amber)
    arrow(3.95,1.02,4.44,1.02,amber);arrow(7.99,1.02,8.49,1.02,amber)
    ax.text(.12,.09,'At deployment every complete 20-control block requests exactly two plans. Fixed timing places the second call at control 10.',fontsize=9.1,color=slate)
    for fmt in ('svg','pdf','png'):fig.savefig(out/('pipeline.'+fmt),dpi=180,facecolor='#ffffff',bbox_inches='tight',pad_inches=.1)
    plt.close(fig)


if __name__=='__main__':make(Path(sys.argv[1]))
