"""Record all observed feature coordinates and issue an illustrated scientific figure."""
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

COLORS={"raw":"#627483","learned":"#D07B30","enriched":"#126655","alternate":"#78609D"}
LABELS={"raw":"INERTIA input","learned":"Mixer contribution","enriched":"Enriched token","alternate":"Other goal"}


def streams(root):
    parts=root/"joint/representation_parts";stem="goal_t08_i18"
    src=root/"joint/native/turn_11_turn"/(stem+".npz")
    report=json.loads((parts/"traces.json").read_text())[stem]
    assert report["native_file"]==hashlib.sha256(src.read_bytes()).hexdigest() and report["success"]
    assert report["max_error_on_recorded_boundary_bend"]<1e-5
    with np.load(parts/(stem+".npz")) as f:z=dict(f)
    with np.load(src) as f:
        n={k:f[k] for k in ("frames","rgb","q","a","grasp","rise","terminals","launch","proposal")}
    data={k:z[k]-z[k][0] for k in COLORS}
    ref=np.concatenate([data[k] for k in ("raw","learned","enriched")]);ref-=ref.mean(0)
    _,s,v=np.linalg.svd(ref,full_matrices=False)
    xyz={k:x@v[:3].T for k,x in data.items()};variance=float((s[:3]**2).sum()/(s**2).sum())
    return n,z,xyz,variance


def figure(out,n,z,xyz,var):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    ticks=np.arange(len(z["turn"]));targets=n["terminals"]
    grasp=n["grasp"][:,targets].any(1);lift=(n["grasp"][:,targets]&(n["rise"][:,targets]>=.025)).any(1)
    assert grasp.any() and lift.any()
    events=[("Start",0),("First grasp",int(np.flatnonzero(grasp)[0])),("First 25 mm held lift",int(np.flatnonzero(lift)[0])),("Goal satisfied",len(ticks))]
    fig=plt.figure(figsize=(11.8,6.8),layout="constrained",facecolor="#fafbf7")
    grid=fig.add_gridspec(2,4,height_ratios=[1,1.65])
    for i,(caption,tick) in enumerate(events):
        ax=fig.add_subplot(grid[0,i]);frames=n["frames"];idx=int(np.argmin(abs(frames-tick)))
        ax.imshow(n["rgb"][idx]);ax.axis("off");ax.set_title(caption,loc="left",fontsize=11,color="#172628",fontweight="bold")
        ax.text(.02,.025,f"camera {frames[idx]} · event {tick}",transform=ax.transAxes,color="white",fontsize=8,bbox=dict(facecolor="#172628",alpha=.85,edgecolor="none",pad=2))
    ax=fig.add_subplot(grid[1,:2],projection="3d")
    for k in ("learned","raw","enriched"):
        ax.plot(*xyz[k].T,label=LABELS[k],c=COLORS[k],lw=3.8 if k=="learned" else 1.5,alpha=.78 if k=="learned" else 1)
    ax.set_title("Change from the starting token",loc="left",fontsize=12,fontweight="bold")
    ax.set(xlabel="PC 1",ylabel="PC 2",zlabel="PC 3");ax.tick_params(labelsize=7,pad=0);ax.view_init(23,-60);ax.set_box_aspect((1.65,1,.8))
    ax.legend(loc="upper left",bbox_to_anchor=(-.1,.93),fontsize=8,frameon=False)
    ay=fig.add_subplot(grid[1,2:]);ay.set_facecolor("#fafbf7")
    ay.plot(ticks,z["turn"],c=COLORS["enriched"],lw=1.8,label="Actual goal · bowl to plate")
    delta=np.diff(z["enriched"],axis=0);unit=delta/np.maximum(1e-6,np.linalg.norm(delta,axis=1,keepdims=True))
    online=.5*np.linalg.norm(np.diff(unit,axis=0),axis=1)
    ay.plot(ticks[2:],online,c="#426b98",lw=1.35,label="Bend of successively emitted tokens")
    ay.plot(ticks,z["alternate_turn"],c=COLORS["alternate"],lw=1.4,ls="--",label="Same observations · bowl to stove")
    ay.scatter(n["launch"],np.full(len(n["launch"]),-.04),marker="|",s=105,c="#1e343a",label="Actual plan request")
    ay.legend(fontsize=8,loc="upper right",frameon=False);ay.set(xlabel="Native control tick (20 Hz)",ylabel="Full-space bend",ylim=(-.08,1.05))
    ay.spines[["top","right"]].set_visible(False);ay.grid(axis="y",alpha=.16);ay.set_title("What the cutter reads",loc="left",fontsize=12,fontweight="bold")
    fig.suptitle("How the mixer transforms a bowl placement",fontsize=17,fontweight="bold",color="#172628")
    for ext in ("png","pdf"):fig.savefig(out/("mixer-trace."+ext),dpi=170,facecolor=fig.get_facecolor())
    plt.close(fig)


def recording(out,n,z,xyz,var):
    import rerun as rr
    import rerun.blueprint as bp
    rec=rr.RecordingStream("INERTIA · source of a learned turn")
    top=bp.Horizontal(bp.Spatial2DView(origin="/camera",name="Executed bowl-to-plate task"),
                      bp.Spatial3DView(origin="/latent",name="Shared 3D view of full-space features"))
    bottom=bp.Tabs(bp.TimeSeriesView(origin="/timing",name="Plan requests and both goal scores"),
        bp.TensorView(origin="/features",name="All coordinates at each tick"),
        bp.TensorView(origin="/history",name="Three enriched frames used by the cutter"),
        bp.TensorView(origin="/plan",name="Entire ordered plan"),bp.TimeSeriesView(origin="/controls",name="Actions and held lift"))
    view=bp.Blueprint(bp.Vertical(top,bottom),collapse_panels=True)
    tmp=out/"mixer-trace.part.rrd";rec.save(tmp,default_blueprint=view);rec.send_blueprint(view)
    rec.log("/source",rr.TextDocument(f"The geometric policy ran the bowl-to-plate episode. Bowl-to-stove is an alternative instruction on the same observations. Three shared principal components explain {100*var:.1f}% of displayed variance. Full-space bends use 2,304 coordinates. Tensor rows are INERTIA, learned contribution, enriched token and alternative-goal enriched token."),static=True)
    for tick,im in zip(n["frames"],n["rgb"]):
        rec.set_time("control",sequence=int(tick));rec.log("/camera",rr.Image(im).compress(jpeg_quality=92))
    ticks=np.arange(len(z["turn"]))
    for i in ticks:
        rec.set_time("control",sequence=int(i))
        for k in COLORS:
            color=tuple(bytes.fromhex(COLORS[k][1:]))
            rec.log("/latent/"+k,rr.LineStrips3D([xyz[k][:i+1]],colors=[color]))
        rec.log("/features",rr.Tensor(np.stack([z[k][i] for k in COLORS]),dim_names=["Stream","Feature coordinate"]))
        rec.log("/history",rr.Tensor(z["revised_triple"][i],dim_names=["Observed frame","Feature coordinate"]))
    def scalar(path,values,tx=ticks):
        rec.send_columns(path,indexes=[rr.TimeColumn("control",sequence=tx)],columns=rr.Scalars.columns(scalars=values))
    cut=np.zeros(len(ticks));cut[n["launch"]]=1
    scalar("/timing/plan_requested",cut);scalar("/timing/bowl_to_plate",z["turn"]);scalar("/timing/same_input_bowl_to_stove",z["alternate_turn"])
    for i,a in enumerate(("dx","dy","dz","rx","ry","rz","jaw")):scalar("/controls/"+a,n["a"][:,i])
    target=n["terminals"];lift=(n["grasp"][:,target]&(n["rise"][:,target]>=.025)).any(1)
    scalar("/controls/named_held_lift",lift.astype("f"),np.arange(len(lift)))
    for t,plan in zip(n["launch"],n["proposal"]):
        rec.set_time("control",sequence=int(t));rec.log("/plan",rr.Tensor(plan,dim_names=["Future command","Action coordinate"]))
    rec.flush();rec.disconnect()
    subprocess.run(["rerun","rrd","verify",str(tmp)],check=True);tmp.replace(out/"mixer-trace.rrd")


if __name__=="__main__":
    root=Path(sys.argv[1]);data=streams(root);figure(root/"reader",*data);recording(root/"reader",*data)

