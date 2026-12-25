"""Build paper figures and a portable side-by-side viewer using real matched control rollouts."""
import argparse
import base64
from collections import defaultdict
import hashlib
from html import escape
import io
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
import numpy as np
from PIL import Image

from analyze import read,unit


def project(x):
    # Only the displayed path defines the descriptive projection; the controller
    # computes turns in its full latent representation during physical execution.
    centered=np.asarray(x,dtype=np.float64)-np.mean(x,axis=0,dtype=np.float64)
    _,s,v=np.linalg.svd(centered,full_matrices=False)
    basis=v[:3].copy()
    for axis in basis:
        i=np.argmax(np.abs(axis))
        if axis[i]<0:axis*=-1
    points=centered@basis.T;den=s.dot(s)
    return points,float((s[:3]@s[:3])/den) if den else 0.


def thumb(im):
    buf=io.BytesIO();Image.fromarray(im).save(buf,'WEBP',quality=82)
    return 'data:image/webp;base64,'+base64.b64encode(buf.getvalue()).decode()


def panel(ax,im,title):
    ax.imshow(im);ax.axis('off');ax.set_title(title,fontsize=9)


def label(name):
    cleaned=name.removeprefix('shadow_')
    if cleaned=='anchor_fixed10':return 'Original fixed-ten policy'
    if cleaned.startswith('visualmetric_'):
        _,source,gate,*_=cleaned.split('_')
        return ('Learned visual metric' if source=='metric' else 'PCA visual projection')+(' · geometric split' if gate=='geometry' else ' · direct split')
    if cleaned.startswith('dense_'):
        router=cleaned.split('_')[1]
        return {'geometry':'Shared motor · learned geometric split','free':'Shared motor · direct learned split','fixed':'Shared motor · fixed split at ten'}[router]
    if cleaned.startswith('credit_'):
        return {'credited':'Full boundary credit','suppressed':'Destination and action supervision only','fixed':'Trained fixed-ten clock','previous':'Previous-gripper-command clock'}[cleaned.split('_')[1]]
    if cleaned.startswith('frame_'):
        return ('Relation-trained encoder' if 'relation' in cleaned else 'PCA encoder')+(' · geometry' if 'geometry' in cleaned else ' · free gate')
    if cleaned.startswith('pixel_adapted'):return 'Action-tuned INERTIA, geometric quota'
    if cleaned.startswith('pixel_frozen'):return 'Frozen INERTIA, geometric quota'
    if cleaned.startswith('inertia_'):
        if cleaned.endswith('masked'):return 'INERTIA input masked, geometric quota'
        return 'INERTIA '+('geometric quota' if 'geometry' in cleaned else 'free gate, matched quota')
    if cleaned.startswith('fixed_'):return 'Fixed-ten controller'
    if cleaned.startswith('free_'):return 'Direct learned gate'
    if 'quota40' in cleaned:return 'Geometric placement, four calls per block'
    if cleaned.endswith('fixed10_zero'):return 'Fixed ten · zero destination move'
    if cleaned.endswith('fixed10_previous'):return 'Fixed ten · previous destination move'
    if 'fixed10' in cleaned:return 'Geometric weights, forced fixed ten'
    return 'Learned geometric clock'


def report(a):
    cohort=read(a.manifest);dest=a.out;dest.mkdir(parents=True,exist_ok=True)
    records=defaultdict(list)
    for scene in cohort:
        sid=f"{scene['suite']}_t{scene['task']:02d}_i{scene['init']:02d}"
        arm=[]
        for name in (a.first,a.second):
            actual='shadow_'+name if sid in getattr(a,'shadow_ids',set()) else name
            row=a.root/'native/test'/actual/'rows'/(sid+'.json')
            if not row.exists():raise ValueError('Incomplete comparison in declared cohort: '+str(row))
            arm.append(json.loads(row.read_text()))
        if arm[0]['start_digest']!=arm[1]['start_digest'] or arm[0]['gpu_uuid']!=arm[1]['gpu_uuid']:
            raise ValueError('Images did not originate from matched physical conditions')
        key=tuple(int(r['success']) for r in arm)
        records[key].append((hashlib.sha256(('display-v1/'+sid).encode()).digest(),sid,arm))
    chosen=[];order=[(1,0),(0,1),(1,1),(0,0)]
    for key in order:
        if records[key]:chosen.append((key,len(records[key]),min(records[key],key=lambda x:x[0])))
    payload=[]
    fig=plt.figure(figsize=(13.2,2.9*len(chosen)+.55),layout='constrained')
    grid=fig.add_gridspec(len(chosen),5,width_ratios=(1.05,1.05,1.05,1.5,1.3))
    for i,(key,count,(_,sid,arm)) in enumerate(chosen):
        saved=[];points=None;cuts=None
        for j,row in enumerate(arm):
            with np.load(a.root/row['trace_path'],allow_pickle=False) as f:
                t=f['frame_steps'];rgb=f['rgb'];sp=f['cut_steps'];arr=f['action']
                if j==0:
                    panel(fig.add_subplot(grid[i,0]),rgb[0],sid+' · start')
                    h=f['enriched'] if 'enriched' in f.files and np.asarray(f['enriched']).size else f['z']
                    points,var=project(h);cuts=sp
                    latent='mixed state' if 'enriched' in f.files and np.asarray(f['enriched']).size else 'visual state'
                panel(fig.add_subplot(grid[i,j+1]),rgb[-1],('A' if j==0 else 'B')+' · '+('success' if row['success'] else 'failure'))
                saved.append(dict(frames=[thumb(im) for im in rgb],t=t.tolist(),cuts=sp.tolist(),actions=arr.round(3).tolist(),
                                  success=row['success'],steps=row['steps'],calls=row['calls']))
        ax=fig.add_subplot(grid[i,3],projection='3d')
        ax.plot(*points.T,lw=1.15,color='#7e9294',alpha=.72)
        ax.scatter(*points[cuts].T,s=10,c=cuts,cmap='viridis');ax.set(xticks=[],yticks=[],zticks=[],xlabel='PC1',ylabel='PC2',zlabel='PC3')
        ax.set_title(f'A · {latent} · {var:.0%} variance',fontsize=9)
        ax=fig.add_subplot(grid[i,4])
        for j,rec in enumerate(saved):
            ax.vlines(rec['cuts'],1-j-.15,1-j+.15,color=('#196653','#ad5931')[j],lw=1.1)
        ax.set(ylim=(-.45,1.45),xlim=(0,max(r['steps'] for r in saved)),yticks=[0,1],yticklabels=['B','A'],xlabel='Native action step')
        ax.set_title('Actual plan launches',fontsize=9);ax.spines[['right','top']].set_visible(False)
        cls=('A succeeds' if key==(1,0) else 'B succeeds' if key==(0,1) else 'Both succeed' if key==(1,1) else 'Both fail')
        payload.append(dict(id=sid,group=cls+' · '+str(count)+' matching starts',instruction=arm[0]['instruction'],arms=saved,
                           trajectory=points.round(3).tolist(),cuts=cuts.tolist(),latent=latent,variance=round(var,3)))
    fig.suptitle('Paired native rollouts, learned representations and action boundaries\n'+f'A   {label(a.first)}       B   {label(a.second)}',fontsize=13)
    for ext in ('png','pdf'):fig.savefig(dest/('paired-rollouts.'+ext),dpi=180)
    plt.close(fig)
    archive=json.dumps(payload,separators=(',',':')).replace('<','\\u003c')
    page='''<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>Native action-token rollouts</title>
<style>body{max-width:1080px;margin:auto;padding:28px 18px;font:16px/1.5 system-ui;color:#1d2c30;background:#f5f6f3}h1,h2{font-family:Georgia,serif}figure{margin:0}canvas{background:white;width:100%;height:auto;touch-action:none}img{width:100%;background:#ddd}main{display:grid;grid-template-columns:1fr 1fr 1.3fr;gap:18px}small{color:#48575a}select,button{font:inherit;padding:6px}input{width:80%}.bar{margin:16px 0}figcaption{font-size:14px}@media(max-width:650px){main{grid-template-columns:1fr 1fr}figure:last-child{grid-column:1/3}}</style>
<h1>What changes when the robot replans?</h1><p>Both runs start from the same native camera observation and measured robot state, using the same physical GPU. Each panel shows the camera at the most recent recorded frame on its own trajectory. The action-step slider synchronizes physical time, and each robot stays at its terminal frame after it finishes.</p>
<p><strong>A</strong> FIRST<br><strong>B</strong> SECOND</p>
<label>Recorded task <select id="episode"></select></label><p id="task"></p>
<main><figure><img id="ia" alt="Controller A native rollout"><figcaption id="da"></figcaption></figure><figure><img id="ib" alt="Controller B native rollout"><figcaption id="db"></figcaption></figure><figure><canvas id="plot" width="440" height="310"></canvas><figcaption id="cap"></figcaption></figure></main>
<p class="bar"><button id="play">Play</button> <input type="range" id="step" min="0" value="0"></p><p id="time"></p>
<small>Within each observed outcome category, the viewer selects the lowest SHA-256 hash of the scene identifier, using a fixed prefix. Dots on the latent path mark actual token launches. The visualization uses PCA fitted to that displayed trajectory. Drag the path to rotate it.</small>
<script type="application/json" id="archive">DATA</script><script>
const els=k=>document.getElementById(k),bank=JSON.parse(els('archive').textContent),idx=els('episode'),step=els('step'),c=els('plot');let yaw=.64,pitch=.5,hold=false,last,timer;
bank.forEach((e,j)=>idx.add(new Option(e.group+' · '+e.id,j)));
function draw(){const e=bank[Number(idx.value)],t=Number(step.value);els('task').textContent=e.instruction;for(const [i,k] of ['a','b'].entries()){const r=e.arms[i],s=Math.min(t,r.steps),j=Math.max(0,r.t.findLastIndex(v=>v<=s)),n=r.cuts.filter(x=>x<=s).length;els('i'+k).src=r.frames[j];els('d'+k).textContent='Step '+s+' · '+n+' of '+r.calls+' launches · terminal '+(r.success?'success':'failure');}
const ctx=c.getContext('2d'),p=e.trajectory.map(([x,y,z])=>{let a=x*Math.cos(yaw)-z*Math.sin(yaw),b=x*Math.sin(yaw)+z*Math.cos(yaw);return [a,y*Math.cos(pitch)-b*Math.sin(pitch)]});const w=440,h=310,xs=p.map(d=>d[0]),ys=p.map(d=>d[1]),lo=[Math.min(...xs),Math.min(...ys)],hi=[Math.max(...xs),Math.max(...ys)],sc=Math.min((w-48)/(hi[0]-lo[0]||1),(h-42)/(hi[1]-lo[1]||1)),P=p.map(([x,y])=>[w/2+(x-(hi[0]+lo[0])/2)*sc,h/2-(y-(hi[1]+lo[1])/2)*sc]);ctx.clearRect(0,0,w,h);ctx.beginPath();P.forEach((v,i)=>i?ctx.lineTo(...v):ctx.moveTo(...v));ctx.strokeStyle='#748b8f';ctx.stroke();const dot=(i,r,col)=>{let v=P[i];ctx.fillStyle=col;ctx.beginPath();ctx.arc(...v,r,0,Math.PI*2);ctx.fill()};e.cuts.forEach(i=>dot(i,2,'#1b735c'));dot(Math.min(t,P.length-1),5,'#d15939');els('cap').textContent='A · '+e.latent+' PCA · '+Math.round(e.variance*100)+'% of variance';els('time').textContent='Native action step '+t;}
function pick(){step.max=Math.max(...bank[Number(idx.value)].arms.map(a=>a.steps));step.value=0;draw()}idx.onchange=pick;step.oninput=draw;c.onpointerdown=e=>{hold=true;last=[e.clientX,e.clientY];c.setPointerCapture(e.pointerId)};c.onpointermove=e=>{if(hold){yaw+=(e.clientX-last[0])*.011;pitch+=(e.clientY-last[1])*.011;last=[e.clientX,e.clientY];draw()}};c.onpointerup=()=>hold=false;els('play').onclick=()=>{if(timer){clearInterval(timer);timer=null;els('play').textContent='Play'}else{els('play').textContent='Pause';timer=setInterval(()=>{step.value=(Number(step.value)+2)%(Number(step.max)+1);draw()},85)}};pick()</script></html>'''
    (dest/'native-rollouts.html').write_text(page.replace('FIRST',escape(label(a.first)+' ('+a.first+')')).replace('SECOND',escape(label(a.second)+' ('+a.second+')')).replace('DATA',archive))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('root','manifest','out'):p.add_argument('--'+key,type=Path,required=True)
    p.add_argument('--first',required=True);p.add_argument('--second',required=True);report(p.parse_args())
