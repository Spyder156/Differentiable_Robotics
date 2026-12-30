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
function imagePage(key, page, prefetch = false) {
  const policy = current[key], cache = pictures[key];
  if (cache.has(page)) return cache.get(page);
  const url = (policy.atlases || [policy.atlas])[page];
  if (!url) return null;
  const image = new Image(), request = epoch;
  cache.set(page, image);
  image.onload = () => {
    if (epoch !== request) return;
    const index = Math.max(0,lastBefore(policy.frames,Math.min(frame,policy.steps)));
    if (page === Math.floor(index / (policy.pageSize || policy.frames.length))) camera(key);
  };
  image.onerror = () => {
    if (epoch === request && !prefetch) byId("status-"+key).textContent = "Camera page unavailable";
  };
  image.src = url;
  return image;
}

function camera(key) {
  const p = current[key], j = Math.max(0,lastBefore(p.frames,Math.min(frame,p.steps)));
  const pageSize = p.pageSize || p.frames.length, page = Math.floor(j/pageSize);
  const offset = j % pageSize, cv = byId("cam-"+key), ctx = cv.getContext("2d");
  const image = imagePage(key,page);
  const ready = image?.complete && image.naturalWidth > 0;
  if (ready) {
    ctx.drawImage(image,(offset%p.cols)*p.tile*2,Math.floor(offset/p.cols)*p.tile,
                  2*p.tile,p.tile,0,0,2*p.tile,p.tile);
  } else {
    ctx.clearRect(0,0,cv.width,cv.height);
  }
  byId("save-"+key).disabled = !ready;
  if (offset >= pageSize-5) imagePage(key,page+1,true);
  for (const index of pictures[key].keys()) {
    if (Math.abs(index-page)>1) pictures[key].delete(index);
  }
  const ix=Math.max(0,lastBefore(p.cuts,Math.min(frame,p.steps-1)));
  const finished=frame>=p.steps;
  byId("status-"+key).textContent = !ready ? (image?.complete?"Camera page unavailable":"Loading camera frame…") :
    finished ? (p.goal?"Goal reached":"Timed out")+" · "+p.steps+" controls" :
    "Image "+p.frames[j]+" · plan "+(ix+1);
}

function cameraSize() {
  for (const key of ["ours","stock"]) {
    const p = current[key], cv = byId("cam-"+key);
    cv.style.maxWidth = nativeSize ? p.tile*2+"px" : "100%";
    cv.style.margin = "0 auto";
    const labels = cv.parentElement.querySelector(".cview");
    if (labels) {labels.style.maxWidth=cv.style.maxWidth;labels.style.margin="0 auto";}
    const button = byId("size-"+key);
    button.textContent = nativeSize ? "Fit panel" : "Native size";
    button.setAttribute("aria-label", nativeSize ? "Enlarge camera images to fit both panels" :
      "Show camera images at their recorded pixel size");
  }
}

function saveCamera(key) {
  const cv = byId("cam-"+key), policy = current[key];
  const tick = policy.frames[Math.max(0,lastBefore(policy.frames,Math.min(frame,policy.steps)))];
  try {
    cv.toBlob(blob => {
      if (!blob) return;
      const link = document.createElement("a");
      link.href = URL.createObjectURL(blob);
      link.download = current.id+"-"+key+"-control-"+tick+".png";
      link.click(); setTimeout(() => URL.revokeObjectURL(link.href),30000);
    },"image/png");
  } catch {
    // Local-file browser security may restrict canvas export; offer the source page.
    const frameIndex = policy.frames.indexOf(tick);
    const atlas = (policy.atlases || [policy.atlas])[Math.floor(frameIndex/(policy.pageSize||policy.frames.length))];
    const link = document.createElement("a"); link.href=atlas; link.download=atlas.split("/").pop(); link.click();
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
    const cv=byId("cam-"+key),v=current[key];cv.width=v.tile*2;cv.height=v.tile;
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
  size.onclick=()=>{nativeSize=!nativeSize;cameraSize();};
  const save=document.createElement("button");save.type="button";save.id="save-"+key;save.textContent="Save frame";
  save.setAttribute("aria-label","Download the displayed exterior and wrist camera pair as a native-size PNG");
  save.onclick=()=>saveCamera(key);
  for (const button of [size,save]) button.style.cssText="font-size:.69rem;padding:.1rem .4rem;border:1px solid #91aaa3;border-radius:3px;background:transparent;color:inherit";
  tools.append(description,size,save);node.append(tools);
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
const requested=new URLSearchParams(location.search).get("case");
chooseCase(Math.max(0,cases.findIndex(c=>c.id===requested)));updateHero();
let resizing;
window.addEventListener("resize",()=>{cancelAnimationFrame(resizing);resizing=requestAnimationFrame(()=>{updateHero();render();});});
