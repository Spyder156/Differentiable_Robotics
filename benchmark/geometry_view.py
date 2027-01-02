"""View measured full-width robot states and turns in a joint, display-only PCA basis."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark.episode import jpeg


def principal_coordinates(paths):
    counts=[len(p) for p in paths]
    if not paths or min(counts)<1 or len({p.shape[1] for p in paths})!=1:
        raise ValueError("Cannot project empty or incompatible recordings")
    x=np.concatenate(paths,axis=0).astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("Nonfinite latent state")
    x-=x.mean(axis=0)
    total=float(np.sum(x*x))
    if not total:
        return [np.zeros((n,4)) for n in counts],[0.]*4
    # The demonstrations are short relative to model width. Diagonalizing the smaller
    # temporal Gram matrix yields the exact same principal coordinates as a full SVD.
    if len(x)<=x.shape[1]:
        vals,vecs=np.linalg.eigh(x@x.T)
        values=np.maximum(vals[-4:][::-1],0)
        z=vecs[:,-4:][:,::-1]*np.sqrt(values)
    else:
        vals,vecs=np.linalg.eigh(x.T@x)
        values=np.maximum(vals[-4:][::-1],0)
        z=x@vecs[:,-4:][:,::-1]
    # Resolve the arbitrary PCA axis sign once for every recording in the group.
    for col in range(z.shape[1]):
        if z[np.argmax(np.abs(z[:,col])),col]<0:
            z[:,col]*=-1
    values=np.pad(values,(0,4-len(values)))
    z=np.pad(z,((0,0),(0,4-z.shape[1])))
    return np.split(z,np.cumsum(counts)[:-1]),(100*values/total).tolist()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble(manifest, page):
    rows=json.loads(manifest.read_text())["recordings"]
    groups={}
    output=[]
    for r in rows:
        trace=manifest.parent/r["trace"]
        tape=manifest.parent/r["raw"]
        if sha(trace)!=r["trace_sha256"] or sha(tape)!=r["raw_sha256"]:
            raise ValueError("Geometry or original control tape changed")
        camera=manifest.parent/r.get("camera",r["raw"])
        if sha(camera)!=r.get("camera_sha256",r["raw_sha256"]):
            raise ValueError("Camera record hash differs")
        with np.load(tape,allow_pickle=False) as d:
            launch=np.asarray(d[r["launch_key"]],dtype=int)
            length=len(d[r["command_key"]])
        with np.load(camera,allow_pickle=False) as d:
            images=[jpeg(x) for x in d[r["camera_key"]]]
            frame_ticks=d[r["camera_ticks_key"]].astype(int).tolist()
        with np.load(trace,allow_pickle=False) as d:
            fields={}
            for name in ("state","turn"):
                values=np.asarray(d[r[name+"_key"]])
                if values.ndim==3:
                    values=values[:,-1]
                times=(np.arange(len(values)) if r[name+"_ticks_key"] is None else
                       np.asarray(d[r[name+"_ticks_key"]],dtype=int))
                if values.ndim!=2 or values.shape[1]!=r["width"] or len(values)!=len(times):
                    raise ValueError("Incorrect full-dimensional observation or tick field")
                if np.any(np.diff(times)<=0) or min(times)<0 or max(times)>=length:
                    raise ValueError("Invalid geometry timestamp")
                info=dict(ticks=times.tolist(),norm=np.linalg.norm(values,axis=1).round(5).tolist())
                fields[name]=info
                key=(r["family"],r["checkpoint_sha256"],name,r.get("source_axes"),r.get("source_axes_sha256"))
                groups.setdefault(key,[]).append((info,values))
        output.append(dict(family=r["family"],name=r["label"],goal=r["instruction"],width=r["width"],
                           case=r["case_id"],n=length,open=launch.tolist(),frames=images,frameTicks=frame_ticks,
                           outcome=r["success"],fields=fields,sourceAxes=bool(r.get("source_axes"))))
    for (_,_,name,basis_path,basis_sha),pairs in groups.items():
        if basis_path:
            path=manifest.parent/basis_path
            if sha(path)!=basis_sha:
                raise ValueError("Source-only basis changed")
            with np.load(path,allow_pickle=False) as axes:
                matrix=axes["axes"]
                origin=axes["center"] if name=="state" else 0.
                origins=[v.astype("d")-origin for _,v in pairs]
                z=[v@matrix for v in origins]
                energy=sum(float(np.square(v).sum()) for v in origins)
                variance=(100*sum(np.square(v).sum(axis=0) for v in z)/max(energy,1e-12)).tolist()
        else:
            z,variance=principal_coordinates([values for _,values in pairs])
        scale=np.abs(np.concatenate(z)[:,:3]).max()
        fourth=np.abs(np.concatenate(z)[:,3]).max()
        for (info,_),projected in zip(pairs,z):
            info.update(xyzw=projected.round(5).tolist(),variance=np.round(variance,2).tolist(),
                        span=float(scale) or 1.,fourth=float(fourth) or 1.)
    page.parent.mkdir(parents=True,exist_ok=True)
    tmp=page.with_suffix(".tmp")
    tmp.write_text(HTML.replace("MEASURED_RECORDINGS",json.dumps(output,separators=(",",":"))))
    tmp.replace(page)


HTML="""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>Recorded latent geometry</title>
<style>*{box-sizing:border-box}body{margin:2em auto;padding:0 3vw;max-width:1140px;background:#f5f4ee;color:#19372e;font:16px/1.5 system-ui}h1{font-size:clamp(30px,4vw,50px);line-height:1.08}p{max-width:83ch}select,input,button{font:inherit}label{display:inline-block;margin:0 .9em .6em 0}input{width:min(550px,80vw)}.grid{display:grid;grid-template-columns:3fr 2fr;gap:12px}article{background:#fff;padding:14px}canvas,img{width:100%;display:block}canvas{touch-action:none;cursor:grab}a{color:#106d55}.legend{font-size:.9em}.chip{display:inline-block;width:70px;height:10px;background:linear-gradient(to right,#6d49a2,#a7ad9e,#d78132)}@media(max-width:800px){.grid{grid-template-columns:1fr}} </style>
<a href="index.html">Benchmark results</a><h1>Where does the policy’s representation turn?</h1>
<p>Each point is a measured vector from a robot rollout. Position shows three principal components and color shows the fourth. The basis is shared across layouts. The caption identifies where its axes came from. The policy made its decisions in the full-dimensional space.</p>
<label>Recording <select id=rec></select></label><label>Vector <select id=kind><option value=state>Enriched state</option><option value=turn>Signed change of direction</option></select></label><div><button id=play>Play</button> <label>Control <input id=scrub type=range min=0 step=1></label></div>
<div class=grid><article><canvas width=650 height=480 id=surface aria-label="Rotatable three-dimensional trajectory"></canvas><p class=legend>Drag to rotate. Rings mark new chunks where the vector was sampled. Saturated points have already been observed. <span class=chip></span> Fourth component, low to high.</p></article><article><h2 id=task></h2><img id=cameras alt="Recorded external and wrist cameras"><p id=status></p><p id=stats></p></article></div>
<script>
const D=MEASURED_RECORDINGS, el=s=>document.getElementById(s),rec=el('rec'),kind=el('kind'),scrub=el('scrub'),surface=el('surface'),ctx=surface.getContext('2d'),play=el('play');D.forEach((v,i)=>rec.add(new Option(v.name,i)));let yaw=-.49,pitch=.24,drag=null,timer=null;
function prior(ticks,t){let i=-1;for(let j=0;j<ticks.length&&ticks[j]<=t;j++)i=j;return i}
function screen(v,s){let x=v[0]/s,y=v[1]/s,z=v[2]/s;const u=Math.cos(yaw)*x+Math.sin(yaw)*z,w=-Math.sin(yaw)*x+Math.cos(yaw)*z;return [325+180*u,240-180*(Math.cos(pitch)*y-Math.sin(pitch)*w)]}
function color(v,s){const t=Math.min(1,Math.abs(v/s)),a=[154,166,155],b=v<0?[96,63,156]:[210,110,39];return 'rgb('+a.map((c,i)=>Math.round(c+(b[i]-c)*t)).join(',')+')'}
function show(){const r=D[Number(rec.value)],f=r.fields[kind.value],t=Number(scrub.value),j=prior(f.ticks,t),k=prior(r.frameTicks,t),opens=new Set(r.open);ctx.clearRect(0,0,650,480);
ctx.strokeStyle='#d6ddd7';ctx.fillStyle='#486358';ctx.font='13px system-ui';for(let a=0;a<3;a++){let pos=[0,0,0];pos[a]=f.span;const [x,y]=screen(pos,f.span);ctx.beginPath();ctx.moveTo(325,240);ctx.lineTo(x,y);ctx.stroke();ctx.fillText('PC'+(a+1),x+3,y-3)}
for(let i=0;i<f.xyzw.length;i++){const v=f.xyzw[i],[x,y]=screen(v,f.span);ctx.globalAlpha=i<=j?.92:.16;if(i>0){const [x0,y0]=screen(f.xyzw[i-1],f.span);ctx.strokeStyle=color(v[3],f.fourth);ctx.beginPath();ctx.moveTo(x0,y0);ctx.lineTo(x,y);ctx.stroke()}ctx.beginPath();ctx.arc(x,y,i===j?6.5:2.5,0,Math.PI*2);ctx.fillStyle=color(v[3],f.fourth);ctx.fill();if(opens.has(f.ticks[i])||i===j){ctx.strokeStyle='#12372c';ctx.lineWidth=i===j?2:1;ctx.beginPath();ctx.arc(x,y,i===j?8.5:4.3,0,Math.PI*2);ctx.stroke();ctx.lineWidth=1}}
ctx.globalAlpha=1;
let basisText='Axes fitted to the displayed recordings for this vector type.';
if(r.sourceAxes){
  basisText='Axes fitted only to separate training starts. States and signed turns use identical axes.';
  if(kind.value==='state' && j>=0){const turns=r.fields.turn,kTurn=prior(turns.ticks,t);
    if(kTurn>=0){const v=f.xyzw[j],u=turns.xyzw[kTurn],a=screen(v,f.span),b=screen(v.map((x,i)=>x+5*u[i]),f.span);
      ctx.strokeStyle='#bb382b';ctx.fillStyle='#bb382b';ctx.lineWidth=2.5;ctx.beginPath();ctx.moveTo(...a);ctx.lineTo(...b);ctx.stroke();ctx.lineWidth=1;
      if(Math.hypot(b[0]-a[0],b[1]-a[1])>2){const theta=Math.atan2(b[1]-a[1],b[0]-a[0]);ctx.beginPath();ctx.moveTo(...b);ctx.lineTo(b[0]-8*Math.cos(theta-.48),b[1]-8*Math.sin(theta-.48));ctx.lineTo(b[0]-8*Math.cos(theta+.48),b[1]-8*Math.sin(theta+.48));ctx.closePath();ctx.fill()}
      basisText+=' Red arrow shows the signed turn, magnified 5×.'}
  }
}
el('task').textContent=r.goal;el('cameras').src=r.frames[Math.max(k,0)];el('status').textContent='Control '+t+' of '+r.n+' · camera at '+r.frameTicks[Math.max(k,0)]+' · '+(prior(r.open,t)+1)+' issued chunks · episode '+(r.outcome?'solved':'unsolved');el('stats').textContent=(j<0?'No vector sampled yet.':'Vector at control '+f.ticks[j]+' · full '+r.width+'D norm '+f.norm[j].toFixed(3)+'.')+' '+basisText+' The first three axes capture '+f.variance.slice(0,3).reduce((a,b)=>a+b,0).toFixed(1)+'% of displayed squared vector magnitude and the fourth captures '+f.variance[3].toFixed(1)+'%. Lines join recorded samples.'}
function stop(){clearInterval(timer);timer=null;play.textContent='Play'}function select(){stop();scrub.max=D[Number(rec.value)].n;scrub.value=0;show()}
surface.onpointerdown=e=>{drag=[e.clientX,e.clientY];surface.setPointerCapture(e.pointerId)};surface.onpointermove=e=>{if(drag){yaw+=(e.clientX-drag[0])*.012;pitch+=(e.clientY-drag[1])*.012;drag=[e.clientX,e.clientY];show()}};surface.onpointerup=surface.onpointercancel=()=>drag=null;
rec.onchange=select;kind.onchange=scrub.oninput=show;play.onclick=()=>{if(timer){stop();return}if(+scrub.value>=+scrub.max)scrub.value=0;play.textContent='Pause';timer=setInterval(()=>{scrub.value=+scrub.value+1;show();if(+scrub.value>=+scrub.max)stop()},55)};select();
</script></html>"""


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest",type=Path)
    p.add_argument("output",type=Path)
    a=p.parse_args()
    assemble(a.manifest,a.output)
