"""Draw the two geometries and the paired native source of boundary credit."""
import argparse
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch,FancyBboxPatch


def build(root):
    fig,ax=plt.subplots(figsize=(12.3,5.65))
    fig.patch.set_facecolor('#fbfcf9');ax.set_facecolor('#fbfcf9')
    fig.subplots_adjust(left=.015,right=.986,bottom=.025,top=.975)
    ax.set(xlim=(0,12),ylim=(0,5.5));ax.axis('off')
    def box(x,y,w,h,title,detail,color):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.045,rounding_size=.09',edgecolor=color,facecolor='white',lw=1.3))
        ax.text(x+.12,y+h-.17,title,fontsize=10.4,weight='bold',ha='left',va='top',color=color)
        ax.text(x+.12,y+h-.45,detail,fontsize=8.9,ha='left',va='top',color='#253842',linespacing=1.28)
    def arrow(a,b,color='#536975',connection=0):
        ax.add_patch(FancyArrowPatch(a,b,arrowstyle='-|>',mutation_scale=10,color=color,lw=1.3,connectionstyle=f'arc3,rad={connection}'))
    blue='#275b78';green='#286a60';red='#925132'
    ax.text(.12,5.14,'Where does a robot measure a turn?',fontsize=19,weight='bold',color='#182c31')
    ax.text(.13,4.79,'A physical observation trajectory and a denoising trajectory unfold on different time axes.',fontsize=11,color='#45565c')
    ax.text(.13,4.38,'PHYSICAL TIME   ·   Each new control tick supplies another camera frame',fontsize=9.6,weight='bold',color=green)
    box(.12,2.95,1.57,1.08,'Camera','External image\nat tick t',green)
    box(2.02,2.95,2.20,1.08,'Unmixed image state','One scene token +\n16 spatial cells¹',green)
    box(4.63,2.95,2.28,1.08,'Causal mixer','Goal, robot state,\nrecent commands, plan',green)
    box(7.31,2.95,2.02,1.08,'Boundary reader','Signed turn or\nmatched direct gate',green)
    box(9.74,2.95,2.10,1.08,'Execute / replan','Continue the plan or\nquery the motor',green)
    for a,b in [(1.74,1.97),(4.27,4.58),(6.96,7.26),(9.38,9.69)]:arrow((a,3.48),(b,3.48),green)
    ax.text(.13,2.47,'FLOW TIME   ·   Multiple denoising steps inside one motor call',fontsize=9.6,weight='bold',color=blue)
    box(.12,1.11,2.55,1.04,'Frozen π0.5 motor','Current observation →\nten planned commands',blue)
    box(3.05,1.11,2.57,1.04,'GeoAAC','Denoising velocities over\ncandidate action prefixes',blue)
    box(6.01,1.11,2.03,1.04,'Issue horizon','Choose how far to\nexecute this proposal',blue)
    arrow((2.72,1.64),(3.,1.64),blue);arrow((5.67,1.64),(5.96,1.64),blue)
    box(8.72,.9,3.12,1.38,'Training credit','Run both futures from the same\nphysical state. Difference in\nterminal success trains the mixer.',red)
    arrow((8.66,1.82),(8.26,2.89),red,.16)
    ax.text(.13,.52,'¹ 1 scene + 16 spatial cells. During pretraining, commands predict later visual states. The straightened variant also regularizes adjacent visual directions.',fontsize=8.7,color='#4d6066')
    ax.text(.13,.19,'In the forecast variant, the mixer compares the observed direction with the direction predicted from the active commands.',fontsize=8.7,color='#4d6066')
    for ext in ('png','pdf'):fig.savefig(root/f'dec28-architecture.{ext}',dpi=165,facecolor=fig.get_facecolor())
    plt.close(fig)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hdd',type=Path);build(p.parse_args().hdd)
