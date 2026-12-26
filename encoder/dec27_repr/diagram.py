"""Publication figure for the causal-fusion and destination ablations."""
from pathlib import Path
import argparse,json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle,FancyBboxPatch,FancyArrowPatch
from PIL import Image


def draw(root):
    fig,ax=plt.subplots(figsize=(13,6.1));ax.set_xlim(0,13);ax.set_ylim(0,6.2);ax.axis('off')
    def box(x,y,w,h,title,body,fill):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.07,rounding_size=.10',facecolor=fill,edgecolor='#607877',linewidth=1))
        ax.text(x+.13,y+h-.21,title,ha='left',va='top',fontsize=11.8,fontweight='bold',color='#152f36')
        ax.text(x+.13,y+h-.57,body,ha='left',va='top',fontsize=9.1,color='#344a4d',linespacing=1.35)
    def arrow(x,y,xx,yy):
        ax.add_patch(FancyArrowPatch((x,y),(xx,yy),arrowstyle='-|>',mutation_scale=12,color='#516d72',lw=1.4,shrinkA=1,shrinkB=1))
    ax.text(.04,5.9,'Can a single causal scene representation drive action directly?',fontsize=20,fontweight='bold',color='#153a43')
    ax.text(.04,5.46,'Cross the representation architecture with the action output rule. Every condition receives the same measured inputs and predicts seven control channels.',fontsize=10.1)
    image=Image.open(root/'example/frame_000.jpg')
    ax.imshow(image,extent=[.18,1.61,3.45,4.88],aspect='auto')
    for p in range(5):
        x=.18+p*1.43/4;y=3.45+p*1.43/4
        ax.plot([x,x],[3.45,4.88],color='white',lw=.7,alpha=.8);ax.plot([.18,1.61],[y,y],color='white',lw=.7,alpha=.8)
    ax.text(.13,3.2,'One real camera frame',fontsize=9.8)
    box(.15,1.01,2.64,1.54,'Causal inputs','16 image cells + global token\nInstruction embedding\nMeasured pose + gripper','\x23f4f3ec')
    arrow(1.48,3.08,1.48,2.68)
    box(3.73,3.50,3.13,1.48,'A  ·  Two-stage','Current spatial attention\n→ causal GRU, h = 96','\x23e2eff0')
    box(3.73,1.02,3.13,1.57,'B  ·  Single-pass','One joint attention over recent\nvisual cells, measured robot state\nand instruction. No second GRU.','\x23e2eff0')
    for y in [4.19,1.76]:arrow(2.92,1.86,3.55,y)
    for y in [4.19,1.76]:arrow(7.00,y,7.51,2.96)
    ax.plot([7.54,8.04],[2.96,2.96],color='#516d72',lw=1.4)
    for y in [4.19,1.76]:arrow(8.00,2.96,8.52,y)
    box(8.66,3.50,3.96,1.48,'1  ·  Fixed-ten destination','Predict at launch, hold ten controls.\nThe decoder uses current state,\ndestination residual and elapsed time.','\x23f3eade')
    box(8.66,1.02,3.96,1.57,'2  ·  Dense action state','Predict the motor command from\neach newly enriched state. There is\nno destination, age or chunk boundary.','\x23f3eade')
    ax.text(.15,.4,'Training-only control: a dense teacher may see four future observations. Its causal student and all native actors see only current and previous observations.',fontsize=9.5,color='#344a4d')
    fig.subplots_adjust(left=.015,right=.995,bottom=.015,top=.99)
    for ext in ['pdf','png','svg']:fig.savefig(root/('fusion_architecture.'+ext),dpi=170,facecolor='white')
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();draw(a.root)

