"""Paper-scale architecture diagram using a real synchronized native camera pair."""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch


def render(root):
    source=root/"trials/turn_11/spatial_t00_i12.npz"
    with np.load(source) as f:
        j=np.searchsorted(f["frames"],40,side="right")-1;images=[f["rgb"][j],f["wrist_rgb"][j]]
    fig=plt.figure(figsize=(15,6.4),facecolor="#faf9f5")
    ax=fig.add_axes([0,0,1,1]);ax.set_xlim(0,15);ax.set_ylim(0,6.4);ax.axis("off")
    def box(x,y,w,h,title,body,face,edge):
        ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=.055,rounding_size=.12",linewidth=1.3,
                                   edgecolor=edge,facecolor=face,zorder=1))
        ax.text(x+.16,y+h-.22,title,fontsize=12.4,weight="bold",va="top",color="#192e32",zorder=2)
        ax.text(x+.16,y+h-.62,body,fontsize=9.7,va="top",linespacing=1.38,color="#284047",zorder=2)
    def arrow(xy,tar,**kw):
        ax.add_patch(FancyArrowPatch(xy,tar,arrowstyle="-|>",mutation_scale=13,linewidth=1.45,
                                    color=kw.get("color","#52726d"),connectionstyle=kw.get("arc","arc3"),zorder=3))
    ax.text(.42,6.02,"Two-camera action timing under an equal planner budget",fontsize=24,weight="bold",color="#1c3337")
    ax.text(.43,5.64,"The robot receives the current observations before deciding whether to replace the remainder of its motor queue.",
            fontsize=12,color="#485c5d")
    for j,image in enumerate(images):
        sub=fig.add_axes([.029+j*.087,.56,.079,.184]);sub.imshow(image);sub.set_axis_off()
    ax.text(.43,3.36,"Exterior and wrist RGB",fontsize=10,weight="bold")
    ax.text(.43,3.08,"Synchronized physical tick",fontsize=9,color="#455e62")
    box(3.10,3.17,2.39,1.7,"Visual coordinates","Frozen ordered camera\nSeparate view projections\n17 regions × 32 per view","#e5efea","#7b9c8a")
    box(6.00,3.17,2.65,1.70,"Causal surface","Goal, q and prior action\nattend to image regions\n8-frame mix → 96D state","#e3edf1","#7396a1")
    box(9.19,2.97,2.71,2.05,"Boundary rule","Fixed · refresh at age 10\nDirect · current state score\nTurn · directed change of\ntwo 96D unit secants","#f8ecdc","#b99974")
    box(12.45,3.17,2.1,1.70,"Motor decoder","One genuine new\n20-command queue\nper selected launch","#e5efea","#7b9c8a")
    arrow((2.79,4.13),(3.03,4.13));arrow((5.55,4.05),(5.92,4.05));arrow((8.69,4.05),(9.12,4.05));arrow((11.95,4.07),(12.39,4.07))
    box(1.20,.79,3.25,1.28,"Robot and instruction","Measured hand pose and fingers,\nlast applied command, instruction","#fffaf1","#b8ac96")
    arrow((4.5,1.47),(6.9,3.10),arc="arc3,rad=.12")
    box(6.05,.79,3.29,1.28,"Outstanding motor queue","Actual previous proposal, its age\nand commands still available","#fffaf1","#b8ac96")
    arrow((9.40,1.55),(10.50,2.87),arc="arc3,rad=.14")
    box(11.28,.79,3.26,1.28,"LIBERO physics · 20 Hz","Apply one command, then observe\nthe resulting state and both views","#e7eeeb","#73998e")
    arrow((13.49,3.08),(13.49,2.14))
    ax.text(.43,.27,"Every complete 20-control cycle buys two decoder calls. The first occurs at phase 0 and the second must occur between phases 5 and 15.",
            fontsize=10,color="#526164")
    for ext in ("png","pdf","svg"):
        fig.savefig(root/("architecture."+ext),dpi=150,facecolor=fig.get_facecolor())
    plt.close(fig)

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);render(p.parse_args().root)
