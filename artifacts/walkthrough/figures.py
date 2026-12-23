"""Paper figures for the offline edition. Empirical panels use archived arrays only."""
import base64

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import patches
import numpy as np


INK, GREEN, GOLD, BLUE, GRID = "#173b35", "#197457", "#a05b16", "#305d90", "#c7d6ce"
COLORS = [GREEN, BLUE, GOLD]


def plate(height):
    return plt.figure(figsize=(12, height), facecolor="white", layout="constrained")


def heading(ax, text):
    ax.set_title(text, loc="left", fontweight="semibold", color=INK, fontsize=12)


def card(ax, title, subtitle):
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")
    ax.text(.035, .94, title, color=INK, fontsize=14, weight="bold", va="top")
    ax.text(.035, .065, subtitle, color=INK, fontsize=10, va="bottom", linespacing=1.45)
    ax.add_patch(patches.FancyBboxPatch((.005,.01),.985,.98,boxstyle="round,pad=0,rounding_size=.025",
                                        facecolor="#f4f8f5",edgecolor=GRID,zorder=-2))


def architecture(images):
    fig = plt.figure(figsize=(12,6.8),facecolor="white")
    fig.subplots_adjust(left=.018,right=.982,bottom=.085,top=.915,wspace=.025,hspace=.025)
    grid=fig.add_gridspec(3,5,width_ratios=[1,.035,1,.035,1],height_ratios=[1,.10,1])
    a,b,c,d,e,f=[fig.add_subplot(grid[row,col]) for row in [0,2] for col in [0,2,4]]
    for row in [0,2]:
        for col in [1,3]:
            connector=fig.add_subplot(grid[row,col]);connector.axis("off")
            connector.annotate("",(.98,.53),(.02,.53),xycoords="axes fraction",
                               arrowprops=dict(arrowstyle="-|>",color=GREEN,lw=1.5))
    connector=fig.add_subplot(grid[1,:]);connector.axis("off")
    connector.plot([.84,.84,.16,.16],[1,.53,.53,0],color=GREEN,lw=1.3,transform=connector.transAxes)
    connector.plot(.16,.04,marker="v",color=GREEN,transform=connector.transAxes,clip_on=False)
    card(a,"A   Observation sequence","External RGB observations at successive\ncontrol steps, paired with an instruction.")
    for k,idx in enumerate([0,len(images)//2,len(images)-1]):
        inside=a.inset_axes([.04+.315*k,.33,.29,.45])
        inside.imshow(images[idx]); inside.axis("off")
    card(b,"B   Visual encoder","INERTIA maps each frame to a state eₜ.\nSmoothed DINO supplies a baseline.")
    for j in range(6):
        b.scatter(np.linspace(.11,.89,8),np.full(8,.42+j*.055),c=np.sin(np.arange(8)*.7+j*.5),
                  vmin=-1,vmax=1,cmap="BrBG",s=54,marker="s",edgecolors="none")
    card(c,"C   Temporal mixing","History and instruction condition hₜ.\nMotion traces a path on a latent manifold.")
    def surface(u,v):
        return .49+.32*u+.13*v, .53+.09*u+.13*v+.12*(u*u-.5*v*v)
    for q in np.linspace(-1,1,11):
        r=np.linspace(-1,1,60)
        for u,v in [(r,q),(q,r)]:
            c.plot(*surface(u,v),color="#afc7b9",lw=.8)
    r=np.linspace(-.92,.92,40)
    c.plot(*surface(r,.58*np.tanh(4*r)),color=GREEN,lw=3,marker=".",markevery=4)
    card(d,"D   Geometric partition","Accumulated turning allocates time to tokens.\nSoft boundaries carry the training gradient.")
    for y,ends,label in [(.67,[0,.33,.66,1],"Fixed clock"),(.43,[0,.56,.69,1],"Motion clock")]:
        d.text(.055,y+.06,label,fontsize=9,color=INK)
        for j,(left,right) in enumerate(zip(ends,ends[1:])):
            d.add_patch(patches.Rectangle((.055+.89*left,y-.04),.89*(right-left)-.005,.075,color=COLORS[j]))
    card(e,"E   Movement-token mixing","Tokens encode anchor, duration and latent\ndisplacement. Attention mixes their context.")
    for j in range(3):
        for k in range(3):
            e.plot([.2+j*.30,.2+k*.30],[.46,.68],color=GRID,lw=1)
    for j,color in enumerate(COLORS):
        e.scatter([.2+j*.30]*2,[.46,.68],s=145,color=color,zorder=3,marker="s")
    card(f,"F   Action readout","Broadcast token context to the frame stream.\nPredict motor commands from both scales.")
    f.text(.075,.70,"Mixed tokens",fontsize=10,color=GREEN)
    f.text(.075,.47,"Frame states",fontsize=10,color=BLUE)
    for y in [.72,.49]:
        f.annotate("",(.61,.59),(.46,y),arrowprops=dict(arrowstyle="->",color=INK))
    f.text(.63,.59,"Action head",va="center",fontsize=10,weight="bold",color=INK)
    fig.suptitle("Motion-based action tokenization",fontsize=21,color=INK,fontweight="semibold")
    fig.supxlabel("Forward computation   A → B → C → D → E → F        |        Training   action loss → token membership → mixer → encoder",fontsize=11,color=INK)
    return fig


def pipeline(images):
    """A single computation graph showing both readouts of the shared frame stream."""
    fig, ax = plt.subplots(figsize=(15, 6.35), facecolor="white")
    fig.subplots_adjust(left=.015, right=.985, top=.98, bottom=.035)
    ax.set(xlim=(0, 15), ylim=(0, 6))
    ax.axis("off")

    def label(x, y, text, size=10, color=INK, bold=False, align="center"):
        ax.text(x, y, text, ha=align, va="center", fontsize=size, color=color,
                weight="semibold" if bold else "normal")

    def box(x, y, w, h, title, detail, fill):
        ax.add_patch(patches.FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=.10",
                                            fc=fill, ec=GRID, lw=1.3))
        label(x+w/2, y+h*.66, title, 13, bold=True)
        label(x+w/2, y+h*.30, detail, 10)

    def arrow(points, color=INK):
        x, y = zip(*points)
        ax.plot(x[:-1], y[:-1], color=color, lw=1.65, solid_capstyle="round")
        ax.annotate("", xy=points[-1], xytext=points[-2],
                    arrowprops=dict(arrowstyle="-|>", color=color, lw=1.65, shrinkA=0, shrinkB=1))

    label(.15, 5.64, "Learning an action representation from video", 21, bold=True, align="left")
    label(.15, 5.24, "One contextual state per control step. A second readout can group these states into movements.",
          12, align="left")
    for j, idx in enumerate([0, len(images)//4, len(images)//2]):
        x = .13 + .53*j
        ax.imshow(images[idx], extent=(x,x+.51,3.52,4.15), aspect="auto", zorder=2)
    label(.92, 3.22, "RGB history", 11, bold=True)
    box(2.18, 3.34, 1.82, 1, "INERTIA", "visual encoder", "#ebf2f8")
    box(4.74, 3.34, 2.09, 1, "Frame mixer", "causal attention", "#e1f0e9")
    label(5.78, 4.90, "Task instruction", 11)
    arrow([(5.78,4.72),(5.78,4.37)])
    arrow([(1.75,3.84),(2.15,3.84)])
    arrow([(4.04,3.84),(4.70,3.84)])
    label(4.36,4.12,"$e_t$",13)
    arrow([(6.87,3.84),(11.19,3.84)], GREEN)
    label(8.95,4.13,"Enriched frame state  $h_t$",13,GREEN,True)
    label(8.95,3.55,"Direct input at every step",10,GREEN)
    box(11.23,3.34,1.86,1,"Action head","per-step decoder","#e1f0e9")
    arrow([(13.13,3.84),(13.64,3.84)])
    label(14.23,3.93,"Command",12,bold=True)
    label(14.23,3.56,r"$\hat{a}_t$  ∈  ℝ⁷",12)

    ax.add_patch(patches.FancyBboxPatch((3.04,.73),9.47,1.99,
                 boxstyle="round,pad=.04,rounding_size=.10",fc="#fcf8f0",ec="#ccbda3",ls="--",lw=1.2))
    label(5.10,2.44,"OPTIONAL MOVEMENT REPRESENTATION",10,GOLD,True,"left")
    ax.scatter([7.12],[3.84],color=GREEN,s=32,zorder=5)
    arrow([(7.12,3.84),(7.12,2.99),(4.28,2.99),(4.28,2.08)],GOLD)
    box(3.32,1.12,1.95,.93,"Turning rule","soft membership  $B$","#fffefa")
    arrow([(5.31,1.58),(5.67,1.58)],GOLD)
    box(5.71,1.12,2.04,.93,"Pool intervals","state, duration, Δh","#fffefa")
    arrow([(7.79,1.58),(8.15,1.58)],GOLD)
    box(8.19,1.12,1.90,.93,"Token mixer","across movements","#fffefa")
    arrow([(10.13,1.58),(10.47,1.58)],GOLD)
    box(10.51,1.12,1.76,.93,"Broadcast","back to frames","#fffefa")
    arrow([(11.39,2.09),(11.39,3.29)],GOLD)
    label(.15,.25,"Training target   ·   Demonstrated translation, rotation and gripper command at each step",
          11,align="left")
    return fig


def coordinates(raw,smooth):
    centered=raw.astype(float)-raw.mean(0,dtype=float)
    eig,u=np.linalg.eigh(centered@centered.T)
    basis=centered.T@u[:,-3:][:,::-1]/np.sqrt(eig[-3:][::-1])
    return centered@basis,(smooth-raw.mean(0,dtype=float))@basis


def trajectory(ax,points,end,extent,color,start=0,target=None):
    ax.view_init(22,-64)
    pts=points[:end+1]
    ax.plot(*pts.T,color=color,lw=1.2,alpha=.88)
    ax.scatter(*pts[::3].T,color=color,s=3)
    ax.scatter(*pts[0],color=INK,marker="s",s=22)
    ax.scatter(*pts[-1],color=color,edgecolors="white",linewidths=.7,s=48)
    if target is not None:
        ax.plot(*points[start:end+1].T,color=GOLD,lw=3)
        ax.scatter(*target,marker="D",color=GOLD,s=44)
        ax.plot(*np.stack((pts[-1],target)).T,color=GOLD,ls=":",lw=1)
    for setter,label in zip([ax.set_xlabel,ax.set_ylabel,ax.set_zlabel],["PC1","PC2","PC3"]):
        setter(label,fontsize=8,labelpad=-10)
    ax.set(xlim=(-extent,extent),ylim=(-extent,extent),zlim=(-extent,extent),xticks=[],yticks=[],zticks=[])
    ax.set_box_aspect((1,1,1),zoom=.92)
    for axis in [ax.xaxis,ax.yaxis,ax.zaxis]:
        axis.set_pane_color((.95,.97,.96,1));axis.line.set_color(GRID)


def episode_plate(images,raw,smooth):
    p,q=coordinates(raw,smooth)
    extent=max(abs(p).max(),abs(q).max())*1.04
    fig=plate(9.4)
    grid=fig.add_gridspec(4,4,height_ratios=[.75,1,1,1],width_ratios=[.86,1,1,1])
    for row,lab in enumerate(["Camera","Frozen DINO","Smoothed DINO","Local detail"]):
        a=fig.add_subplot(grid[row,0]);a.axis("off")
        a.text(.03,.55,lab,fontsize=15,color=INK,weight="bold",va="center")
        a.text(.03,.38,["External RGB","One point per frame","Causal EMA · α = 0.25","Last 16 frames · enlarged"][row],fontsize=10,color=INK)
    for col,end in enumerate([len(raw)//4,len(raw)//2,len(raw)-1],1):
        a=fig.add_subplot(grid[0,col]);a.imshow(images[end]);a.axis("off");heading(a,f"Through frame {end}")
        for row,path,color in [(1,p,BLUE),(2,q,GREEN)]:
            a=fig.add_subplot(grid[row,col],projection="3d");trajectory(a,path,end,extent,color)
        local_raw,local_smooth=p[end-15:end+1],q[end-15:end+1]
        pair=np.concatenate((local_raw,local_smooth))
        center=(pair.min(0)+pair.max(0))/2
        local_extent=abs(pair-center).max()*1.04
        a=fig.add_subplot(grid[3,col],projection="3d")
        trajectory(a,local_raw-center,15,local_extent,BLUE)
        a.plot(*(local_smooth-center).T,color=GREEN,marker=".",lw=1.8,markersize=3)

    return fig


def mixer_plate(rep,images):
    ids=np.asarray(rep["move"])
    starts=np.flatnonzero(np.r_[True,ids[1:]!=ids[:-1]])
    start=int(starts[len(starts)//2])
    end=int(next((s for s in starts if s>start),len(ids)))-1
    fig=plate(3.4)
    a,b,c=[fig.add_subplot(1,3,i,projection="3d" if i>1 else None) for i in range(1,4)]
    a.imshow(images[end]);a.axis("off");heading(a,f"A   Camera · frame {end}")
    for ax,key,color,label in [(b,"A",BLUE,"B   Encoder state"),(c,"B",GREEN,"C   Mixed state + destination")]:
        pts=np.asarray(rep[key]["path"])
        trajectory(ax,pts,end,1.01,color,start,np.asarray(rep[key]["target"])[end] if key=="B" else None)
        heading(ax,label)
        ax.text2D(.5,-.015,f"Three PCs retain {rep[key]['variance']}% of episode variance",transform=ax.transAxes,fontsize=9,ha="center")
    return fig


def save_figure(fig,folder,name):
    folder.mkdir(parents=True,exist_ok=True)
    path=folder/(name+".png")
    fig.savefig(path,dpi=165,facecolor="white")
    if name in {"architecture","pipeline"}:
        fig.savefig(folder/(name+".pdf"),facecolor="white")
    plt.close(fig)
    return "data:image/png;base64,"+base64.b64encode(path.read_bytes()).decode("ascii")
