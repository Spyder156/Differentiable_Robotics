"""Display one fixed unexposed demonstration and the measured content of its camera changes."""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Line3DCollection
import numpy as np


COLORS = {"ordered":"#007869", "static":"#b4582e"}
NAMES = {"ordered":"Ordered camera objective", "static":"Spatial and semantic objectives"}


def draw(folder,out):
    tapes={arm:np.load(folder/f"{arm}_example.npz",allow_pickle=False) for arm in COLORS}
    assert np.array_equal(tapes["ordered"]["rgb"], tapes["static"]["rgb"])
    truth=tapes["ordered"]["physical"]
    assert np.array_equal(truth,tapes["static"]["physical"])
    fig=plt.figure(figsize=(12,8),layout="constrained")
    grid=fig.add_gridspec(4,8,height_ratios=[1.3,3,1.5,1.5])
    rgb=tapes["ordered"]["rgb"];ticks=np.arange(len(truth))[::max(1,len(truth)//8)][:8]
    for i,(frame,tick) in enumerate(zip(rgb,ticks)):
        axis=fig.add_subplot(grid[0,i]);axis.imshow(frame);axis.axis("off");axis.set_title(f"{tick/10:.1f} s",fontsize=9)
    for i,(arm,tape) in enumerate(tapes.items()):
        axis=fig.add_subplot(grid[1,4*i:4*(i+1)],projection="3d")
        xyz=tape["projected"];pieces=np.stack([xyz[:-1],xyz[1:]],axis=1)
        line=Line3DCollection(pieces,cmap="viridis",linewidth=2);line.set_array(np.arange(len(pieces))/10)
        axis.add_collection3d(line);axis.auto_scale_xyz(*xyz.T)
        axis.scatter(*xyz[0],color="#182a38",s=22);axis.scatter(*xyz[-1],color="#eeb443",marker="s",s=25)
        axis.set(xlabel="PC 1",ylabel="PC 2",zlabel="PC 3");axis.tick_params(labelsize=7)
        pct=100*float(tape["source_axis_fraction"].sum())
        axis.set_title(NAMES[arm]+f" · first three axes explain {pct:.1f}% of training change variance",size=10)
    for row,label,metric in [(2,"Hand displacement (mm)",lambda d:np.linalg.norm(d[:,:3],axis=1)),
                             (3,"Finger aperture change (mm)",lambda d:d[:,3])]:
        axis=fig.add_subplot(grid[row,:]);sec=np.arange(1,len(truth))/10
        axis.plot(sec,metric(np.diff(truth,axis=0)),color="#192638",lw=1.8,label="Robot measurement")
        for arm,tape in tapes.items():
            axis.plot(sec,metric(tape["predicted_delta"]),color=COLORS[arm],lw=1.2,label=NAMES[arm])
        axis.set_ylabel(label,size=9);axis.grid(axis="y",alpha=.18);axis.spines[["right","top"]].set_visible(False)
        if row==2:axis.legend(loc="upper right",ncol=3,fontsize=8)
        else:axis.set_xlabel("Demonstration time (seconds)")
    ep=int(tapes["ordered"]["episode"])
    fig.suptitle(f"What a change in the camera features says about the robot · held-out episode {ep}",size=15)
    for ext in ("png","pdf"):fig.savefig(out/f"camera-motion.{ext}",dpi=160,bbox_inches="tight")
    plt.close(fig)
    for tape in tapes.values():tape.close()


if __name__=="__main__":
    h=Path(sys.argv[1])
    draw(h/"encoder_ablation/motion_readout",h/"reader")
