"""Illustrate the same solver trajectory and paired finite differences in physical time."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def draw(root):
    folder=root/"encoder_ablation/substep"
    results=json.loads((folder/"scores.json").read_text())
    name=results["example_case"];dt=results["audits"][name]["solver_dt"]
    with np.load(folder/"plot_case.npz") as eg:
        valid=np.flatnonzero(eg["mask"]);t=eg["time"][valid[0] if len(valid) else len(eg["time"])//2]
    with np.load(folder/"capture"/(name+".npz")) as cap:
        ix=np.flatnonzero(np.isclose(cap["seconds"],t,atol=1e-7,rtol=0))[0]
        rgb=cap["rgb"];pose=cap["xyz"];neighbors=(1,8)
        fig=plt.figure(figsize=(11,7),layout="constrained")
        grid=fig.add_gridspec(2,6,height_ratios=[1,1.2])
        cli=fig.add_subplot(grid[0,:2]);cli.imshow(rgb[ix]);cli.axis("off");cli.set_title(f"Actual exterior frame · {t:.3f} s",fontsize=10)
        for i,h in enumerate(neighbors,1):
            delta=np.abs(rgb[ix+h].astype(float)-rgb[ix].astype(float)).max(axis=-1)
            distance=1000*np.linalg.norm(pose[ix+h]-pose[ix])
            ax=fig.add_subplot(grid[0,2*i:2*i+2]);ax.imshow(delta,cmap="magma",vmin=0,vmax=30);ax.axis("off")
            ax.set_title(f"{1000*h*dt:.0f} ms later · hand travel {distance:.2f} mm",fontsize=10)
        for j,prec in enumerate(("fp32","bf16")):
            ax=fig.add_subplot(grid[1,3*j:3*j+3]);x=np.asarray(results["solver_steps"])*1000*dt
            for label,color,arm in (("Measured hand","#243340","hand"),("Released DINO","#7651a6","dino"),
                    ("Ordered INERTIA","#007869","ordered"),("Spatial and semantic control","#b4582e","static")):
                prefix=arm if arm=="hand" else arm+"/"+prec
                y=[results["arm_summary"][f"{prefix}/moving_straight/{h}"]["mean_episode_degrees"] for h in results["solver_steps"]]
                ax.plot(x,y,color=color,lw=2,marker="o",ms=4,label=label)
            ax.set_title("Full 32-bit inference" if prec=="fp32" else "Deployed bfloat16 inference",fontsize=11)
            ax.set(xlabel="Time on each side of the central observation (ms)",ylabel="Mean turning angle (degrees)")
            ax.set_xticks(x);ax.set_ylim(bottom=0);ax.spines[["right","top"]].set_visible(False)
            ax.grid(axis="y",alpha=.2)
            if j==0:ax.legend(fontsize=8,loc="best")
        fig.suptitle("How the camera trajectory turns during measured straight hand motion",fontsize=15)
        for ext in ("png","pdf"):fig.savefig(root/"reader"/f"solver-geometry.{ext}",dpi=160,bbox_inches="tight")
        plt.close(fig)


if __name__=="__main__":draw(Path(sys.argv[1]))
