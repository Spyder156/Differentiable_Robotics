"use strict";
const data = JSON.parse(document.querySelector("#replay-data").textContent);
const byId = id => document.getElementById(id);
const colors = ["#28796b", "#b35f42", "#526d9f", "#926c29", "#715d8b"];
const bright = ["#95dbc1", "#f5a782", "#b5cef4", "#e6cc82", "#d6b6d6"];
const cases = data.cases;
let current, frame = 0, timer, pictures = {}, epoch = 0;
let nativeSize = true;
let yaw = -.64, pitch = .39;
let showSheet = true;
const clamp = (n, lo, hi) => Math.max(lo, Math.min(hi, n));
const lastBefore = (arr,t) => arr.findLastIndex(v => v <= t);
const capitalize = str => str[0].toUpperCase() + str.slice(1);

function context(id) {
  const canvas = byId(id);
  const width = canvas.clientWidth, height = canvas.clientHeight;
  const dpr = Math.min(window.devicePixelRatio || 1, 2);
  canvas.width = Math.round(width*dpr); canvas.height = Math.round(height*dpr);
  const ctx = canvas.getContext("2d");
  ctx.scale(dpr,dpr);
  return {ctx, width, height};
}
function line(ctx, a, b, color, width=1) {
  ctx.strokeStyle=color; ctx.lineWidth=width; ctx.beginPath(); ctx.moveTo(...a); ctx.lineTo(...b); ctx.stroke();
}
function dot(ctx,xy,r,fill,stroke) {
  ctx.beginPath();ctx.arc(...xy,r,0,Math.PI*2);
  if(fill){ctx.fillStyle=fill;ctx.fill();}
  if(stroke){ctx.strokeStyle=stroke;ctx.lineWidth=1.6;ctx.stroke();}
}
function geometry(id, policy, t, hero=false) {
  const {ctx,width:w,height:h}=context(id);
  const pc=policy.pc, other=hero ? null : policy.otherPaths[0];
  const points=other ? pc.concat(other.pc) : pc;
  const spans=[0,1,2].map(i=>[Math.min(...points.map(p=>p[i])),Math.max(...points.map(p=>p[i]))]);
  const pivot=spans.map(([lo,hi])=>(lo+hi)/2), span=Math.max(...spans.map(([lo,hi])=>hi-lo),.001);
  const a=hero ? -.82 : yaw, b=hero ? .38 : pitch, ca=Math.cos(a),sa=Math.sin(a),cb=Math.cos(b),sb=Math.sin(b);
  function raw(p){const x=p[0]-pivot[0],y=p[1]-pivot[1],z=p[2]-pivot[2];return [ca*x-sa*y,cb*z-sb*(sa*x+ca*y)];}
  const projected=points.map(raw);
  const lo=[0,1].map(i=>Math.min(...projected.map(p=>p[i]))), hi=[0,1].map(i=>Math.max(...projected.map(p=>p[i])));
  const scale=Math.min(w*.78/Math.max(.001,hi[0]-lo[0]),h*.76/Math.max(.001,hi[1]-lo[1]));
  function xy(p){const r=raw(p);return [w/2+(r[0]-(lo[0]+hi[0])/2)*scale,h*.50-(r[1]-(lo[1]+hi[1])/2)*scale];}
  ctx.save();ctx.beginPath();ctx.rect(0,0,w,h);ctx.clip();
  const base=spans[2][0]-.06*span, g=span*.8;
  for(let i=-4;i<=4;i++){
    const k=i*g/4;
    line(ctx,xy([pivot[0]+k,pivot[1]-g,base]),xy([pivot[0]+k,pivot[1]+g,base]),hero?"#36574e":"#e5eade");
    line(ctx,xy([pivot[0]-g,pivot[1]+k,base]),xy([pivot[0]+g,pivot[1]+k,base]),hero?"#36574e":"#e5eade");
  }
  if(other && showSheet){
    const n=Math.min(pc.length,other.pc.length);
    for(let j=1;j<n;j++){
      const poly=[xy(pc[j-1]),xy(pc[j]),xy(other.pc[j]),xy(other.pc[j-1])];
      ctx.fillStyle="rgba(116,155,156,.16)";ctx.beginPath();ctx.moveTo(...poly[0]);poly.slice(1).forEach(p=>ctx.lineTo(...p));ctx.closePath();ctx.fill();
      if(j%8===0)line(ctx,poly[1],poly[2],"#a7b9b4",.65);
    }
    ctx.setLineDash([4,3]);
    for(let j=1;j<other.pc.length;j++) line(ctx,xy(other.pc[j-1]),xy(other.pc[j]),"#77918f",1.35);
    ctx.setLineDash([]);
  }
  const palette=hero?bright:colors;
  let segment=0;
  for(let j=1;j<pc.length;j++){
    if(segment+1<policy.cuts.length && j>policy.cuts[segment+1])segment++;
    line(ctx,xy(pc[j-1]),xy(pc[j]),palette[segment%palette.length],hero?2.5:2.3);
  }
  policy.cuts.forEach((k,i)=>{
    if(k>=pc.length)return;
    if(policy.cutReasons[i]==="geometric")dot(ctx,xy(pc[k]),hero?3.4:3.1,hero?"#183e38":"#fffef9",palette[i%palette.length]);
  });
  const p=xy(pc[clamp(t,0,pc.length-1)]);
  dot(ctx,p,7,hero?"#193b34":"#fffef9",hero?"#f3f4d8":"#263d36");
  dot(ctx,p,2.7,hero?"#f3f4d8":"#193b34");
  ctx.restore();
  ctx.font="10px monospace";const c=hero?"#adc5b6":"#5f7669";ctx.fillStyle=c;
  const baseXY=[32,h-27];
  for(const [i,label] of ["1","2","3"].entries()){
    const dir=[...pivot];dir[i]+=1;const [dx,dy]=raw(dir);
    const end=[baseXY[0]+dx*17,baseXY[1]-dy*17];
    line(ctx,baseXY,end,c);ctx.fillText(label,end[0]+(dx<0?-7:2),end[1]+(dy<0?9:0));
  }
}
function series(id, values, t, policy, threshold) {
  const {ctx,width:w,height:h}=context(id);
  const valid=values.filter(Number.isFinite);
  if(Number.isFinite(threshold))valid.push(threshold);
  if(!valid.length)return;
  const hi=Math.max(...valid), lo=Math.min(...valid), range=Math.max(.0001,hi-lo);
  const left=38,right=w-9,top=14,bottom=h-17;
  const x=j=>left+(right-left)*j/Math.max(1,policy.steps-1),y=v=>top+(bottom-top)*(hi-v)/range;
  ctx.font="9px monospace";ctx.fillStyle="#56695e";
  [hi,lo].forEach(v=>{line(ctx,[left,y(v)],[right,y(v)],"#e0e6d9");ctx.fillText(v.toFixed(2),3,y(v)+3);});
  policy.cuts.forEach((k,i)=>line(ctx,[x(k),top],[x(k),bottom],policy.cutReasons[i]==="geometric"?"#aacabb":"#e5e7dc"));
  if(Number.isFinite(threshold)){
    ctx.setLineDash([4,3]);line(ctx,[left,y(threshold)],[right,y(threshold)],"#b66041");ctx.setLineDash([]);
  }
  values.forEach((v,j)=>{
    if(!Number.isFinite(v))return;
    if(j>0 && Number.isFinite(values[j-1]))line(ctx,[x(j-1),y(values[j-1])],[x(j),y(v)],"#276e62",1.5);
    else dot(ctx,[x(j),y(v)],1.3,"#276e62");
  });
  const at=clamp(t,0,policy.steps-1);
  line(ctx,[x(at),4],[x(at),bottom+4],"#293f35",1.3);
  ctx.fillText("0",left,bottom+12);ctx.fillText(String(policy.steps-1),right-18,bottom+12);
}
function updateHero(){
  const row=cases.find(c=>c.id===data.hero.caseId);
  geometry("hero-path",row.ours,data.hero.tick,true);
  byId("hero-task").textContent=capitalize(row.title);
  byId("hero-tick").textContent="Control "+data.hero.tick+" · "+data.hero.nativeWidth+" × "+data.hero.nativeWidth+" camera frames";
}
function imagePage(key,path) {
  const cache=pictures[key];
  if(cache.has(path))return cache.get(path);
  const im=new Image(),request=epoch;
  cache.set(path,im);
  im.onload=im.onerror=()=>{if(epoch===request)camera(key);};
  im.src=path;
  return im;
}

function eyeAt(key,eye,tick){
  const p=current[key],i=Math.max(0,lastBefore(p.frames,Math.min(tick,p.steps)));
  let src=p,j=i,views=2,which=eye==="front"?0:1;
  const high=p.eyes?.[eye],hi=high ? lastBefore(high.frames,Math.min(tick,p.steps)) : -1;
  if(hi>=0 && high.frames[hi]>=p.frames[i]){src=high;j=hi;views=1;which=0;}
  const per=src.pageSize||src.frames.length,offset=j%per;
  const path=(src.atlases||[src.atlas])[Math.floor(j/per)];
  return {tick:src.frames[j],width:src.tile,path,image:imagePage(key,path),
    x:((offset%src.cols)*views+which)*src.tile,y:Math.floor(offset/src.cols)*src.tile};
}

function camera(key) {
  const p=current[key],cv=byId("cam-"+key),ctx=cv.getContext("2d"),span=cv.width/2;
  const selected=["front","wrist"].map(eye=>eyeAt(key,eye,frame));
  ctx.clearRect(0,0,cv.width,cv.height);
  selected.forEach((view,i)=>{
    const ready=view.image.complete && view.image.naturalWidth>0;
    byId("save-"+key+(i?"-wrist":"")).disabled=!ready;
    if(ready){
      const size=nativeSize?view.width:span,pad=(span-size)/2;
      ctx.drawImage(view.image,view.x,view.y,view.width,view.width,
                    i*span+pad,pad,size,size);
    }
  });
  if(pictures[key].size>12){
    const paths=new Set(selected.map(v=>v.path));
    for(const path of pictures[key].keys()){
      if(!paths.has(path))pictures[key].delete(path);
      if(pictures[key].size<=8)break;
    }
  }
  const ix=Math.max(0,lastBefore(p.cuts,Math.min(frame,p.steps-1)));
  const finished=frame>=p.steps;
  byId("status-"+key).textContent=finished ? (p.goal?"Goal reached":"Timed out")+" · "+p.steps+" controls" :
    "Control "+frame+" · plan "+(ix+1);
  const s=selected.map((v,i)=>(i?"Wrist":"Exterior")+" "+v.width+" px · t"+v.tick);
  byId("source-"+key).textContent=s.join("   /   ");
  byId("source-"+key).title="256 px images match original full-frame hashes. Archived 64 px images were sampled every six controls and at the terminal state.";
}

function cameraSize(){
  for(const key of ["ours","stock"]){
    const cv=byId("cam-"+key);
    cv.style.maxWidth=nativeSize?cv.width+"px":"100%";
    cv.style.margin="0 auto";
    const labels=cv.parentElement.querySelector(".cview");
    if(labels){labels.style.maxWidth=cv.style.maxWidth;labels.style.margin="0 auto";}
    const button=byId("size-"+key);
    button.textContent=nativeSize?"Fit panel":"Native size";
    button.setAttribute("aria-label",nativeSize?"Enlarge camera images to fit both panels":"View each camera at its native pixel size");
  }
}

function saveCamera(key,eye){
  const v=eyeAt(key,eye,frame),cv=document.createElement("canvas");
  cv.width=cv.height=v.width;
  cv.getContext("2d").drawImage(v.image,v.x,v.y,v.width,v.width,0,0,v.width,v.width);
  const basename=current.id+"-"+key+"-"+eye+"-t"+v.tick;
  try{
    cv.toBlob(blob=>{
      if(!blob)return;
      const link=document.createElement("a");
      link.href=URL.createObjectURL(blob);link.download=basename+".png";
      link.click();setTimeout(()=>URL.revokeObjectURL(link.href),30000);
    },"image/png");
  }catch{
    const link=document.createElement("a");link.href=v.path;link.download=v.path.split("/").pop();link.click();
  }
}
function render(){
  for(const key of ["ours","stock"]) camera(key);
  byId("tick").value=frame;byId("position").textContent=frame+" / "+current.steps+" controls";
  geometry("phase",current.ours,frame);
  series("trace",current.ours.pc.map(row=>row[3]),frame,current.ours);
  series("score",current.ours.score,frame,current.ours,current.ours.threshold);
}
function halt(){clearInterval(timer);timer=null;byId("play").textContent="▶ Play";byId("play").setAttribute("aria-label","Play recording");}
function chooseCase(i){
  halt();current=cases[i];frame=0;pictures={};epoch++;
  byId("episode").value=String(i);
  byId("tick").max=String(current.steps);byId("download").href=current.rrd;
  byId("native").href="recordings/viewer/?file="+encodeURIComponent(current.rrd.split("/").pop());
  byId("native").hidden=location.protocol==="file:";
  byId("cohort").textContent="Seed "+current.seed+" · Layout 27 · 43,200 updates · Stock uses the matched action loss";
  byId("geom-meta").textContent="Four shared principal components capture "+(100*current.explained.reduce((a,b)=>a+b,0)).toFixed(1)+"% of contextual-state variance across 40 recorded geometric rollouts.";
  for(const key of ["ours","stock"]){
    const cv=byId("cam-"+key),v=current[key];
    const size=Math.max(v.tile,...Object.values(v.eyes||{}).map(eye=>eye.tile));
    cv.width=size*2;cv.height=size;
    pictures[key]=new Map();
    const meta=v.camera || {nativeWidth:64,source:"Archived camera samples",cadence:"Every 6 controls and terminal"};
    byId("source-"+key).textContent=meta.nativeWidth+" × "+meta.nativeWidth+" per camera · "+meta.cadence;
    byId("source-"+key).title=meta.source+" · "+(meta.verification || "");
  }
  cameraSize();
  render();
}
for(const key of ["ours","stock"]){
  const node=document.createElement("article");node.className="camera-box";
  node.innerHTML='<div class="camera-title"><b>'+(key==="ours"?"Ours · geometric timing":"Stock OpenPI · fixed 8")+'</b><small id="status-'+key+'"></small></div><canvas id="cam-'+key+'" aria-label="'+key+' exterior and wrist cameras"></canvas><div class="cview"><span>Exterior</span><span>Wrist</span></div>';
  const tools=document.createElement("div");
  tools.className="camera-tools";
  tools.style.cssText="display:flex;flex-wrap:wrap;align-items:center;gap:.4rem;padding:.45rem .65rem .6rem";
  const description=document.createElement("small");description.id="source-"+key;
  description.style.cssText="opacity:.82;font-size:.68rem;flex:1 0 100%";
  const size=document.createElement("button");size.type="button";size.id="size-"+key;
  size.onclick=()=>{nativeSize=!nativeSize;cameraSize();render();};
  const saveButtons=["front","wrist"].map(eye=>{
    const button=document.createElement("button");
    button.type="button";button.id="save-"+key+(eye==="front"?"":"-wrist");
    button.textContent=eye==="front"?"Save exterior":"Save wrist";
    button.setAttribute("aria-label","Download the displayed "+eye+" camera at native resolution");
    button.onclick=()=>saveCamera(key,eye);return button;
  });
  for(const button of [size,...saveButtons])button.style.cssText="font-size:.69rem;padding:.1rem .4rem;border:1px solid #91aaa3;border-radius:3px;background:transparent;color:inherit";
  tools.append(description,size,...saveButtons);node.append(tools);
  byId("pair").append(node);
}
cases.forEach((v,i)=>byId("episode").add(new Option(capitalize(v.title)+" · "+v.outcome,String(i))));
byId("episode").onchange=e=>chooseCase(Number(e.target.value));
byId("tick").oninput=e=>{halt();frame=Number(e.target.value);render();};
byId("play").onclick=()=>{
  if(timer){halt();return;}
  if(frame>=current.steps)frame=0;
  byId("play").textContent="Ⅱ Pause";byId("play").setAttribute("aria-label","Pause recording");
  timer=setInterval(()=>{if(frame>=current.steps){halt();return;}frame++;render();},50);
};
document.addEventListener("visibilitychange",()=>{if(document.hidden)halt();});
byId("reset").onclick=()=>{yaw=-.64;pitch=.39;render();};
byId("sheet").onchange=e=>{showSheet=e.target.checked;render();};
const plot=byId("phase");let dragging=null;
plot.onpointerdown=e=>{dragging=[e.clientX,e.clientY];plot.setPointerCapture(e.pointerId);};
plot.onpointermove=e=>{if(!dragging)return;yaw+=(e.clientX-dragging[0])*.009;pitch=clamp(pitch+(e.clientY-dragging[1])*.009,-1.45,1.45);dragging=[e.clientX,e.clientY];geometry("phase",current.ours,frame);};
plot.onpointerup=plot.onpointercancel=()=>{dragging=null;};
plot.onkeydown=e=>{if(!["ArrowLeft","ArrowRight","ArrowUp","ArrowDown"].includes(e.key))return;
e.preventDefault();yaw+=(e.key==="ArrowLeft"?-.15:e.key==="ArrowRight"?.15:0);pitch=clamp(pitch+(e.key==="ArrowUp"?.15:e.key==="ArrowDown"?-.15:0),-1.45,1.45);geometry("phase",current.ours,frame);};
byId("filters").onclick=e=>{const bt=e.target.closest("[data-filter]");if(!bt)return;
byId("filters").querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(b===bt)));
document.querySelectorAll(".evidence").forEach(d=>d.hidden=bt.dataset.filter!=="all" && !d.classList.contains(bt.dataset.filter));};
if(location.protocol==="file:")document.querySelectorAll(".http-viewer").forEach(a=>a.hidden=true);
const params=new URLSearchParams(location.search),requested=params.get("case");
chooseCase(Math.max(0,cases.findIndex(c=>c.id===requested)));
const requestedTick=Number(params.get("tick"));
if(params.has("tick") && Number.isFinite(requestedTick)){
  frame=clamp(Math.trunc(requestedTick),0,current.steps);
  render();
}
updateHero();
let resizing;
window.addEventListener("resize",()=>{cancelAnimationFrame(resizing);resizing=requestAnimationFrame(()=>{updateHero();render();});});
