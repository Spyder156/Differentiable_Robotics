'use strict';
const el=id=>document.getElementById(id);
const geo=window.trajectoryGeometry, replay=window.nativeReplays, results=window.physicalResults;
const arms={geometry:'Physical time · geometric cut',draw:'Same motor · source-duration draw',fixed:'Separately trained fixed planner',direct:'Separately trained direct clock',emitted:'Emitted-prefix geometric cut',emittedDraw:'Same emitted motor · duration draw',legacy:'Historical geometric clock',oldNoSlot:'Historical motor · ordinal slots removed from clock'};
const names=['Frozen vision','Old within','Old emitted','Physical within','Physical emitted'];
const colors=['#747a74','#b75c37','#924025','#0b7565','#154ea0'];
const options=(node,items)=>{for(const [v,t] of items){const o=new Option(t,v);node.add(o);}};
const c=()=>geo.cases[+el('case').value], roll=()=>geo.cases[+el('rollcase').value];
const imgs=new Map(), setSprite=(cv,url,index)=>{
 if(!imgs.has(url)){const im=new Image();im.src=url;imgs.set(url,im);}
 const im=imgs.get(url), ctx=cv.getContext('2d');cv.dataset.sprite=url+'#'+index;
 const paint=()=>{if(cv.dataset.sprite===url+'#'+index)ctx.drawImage(im,112*(index%8),112*Math.floor(index/8),112,112,0,0,cv.width,cv.height);};
 if(im.complete&&im.naturalWidth)paint();else im.addEventListener('load',paint,{once:true});
};
let rot=.7,tilt=-.35,drag=null;
const proj=el('project'), drawGeo=()=>{
 const row=c(),i=+el('geoR').value,seq=row.seq[i],t=seq[0],v=+el('view').value,idx=Math.max(0,row.frames.findLastIndex(k=>k<=t));
 setSprite(el('geoCam'),'geometry/'+row.id+'.webp',idx);
 el('geoFrame').textContent='Recorded exterior frame at control '+row.frames[idx]+'.';
 el('geoTime').textContent='Control '+t+' · '+(t*.05).toFixed(2)+' s';
 el('bend').textContent=seq[1][v].toFixed(3);el('bends').replaceChildren();
 names.forEach((n,j)=>{const b=document.createElement('span');b.className='pill';b.textContent=n+' '+seq[1][j].toFixed(3);b.style.color=colors[j];el('bends').appendChild(b);});
 const ctx=proj.getContext('2d'),w=proj.width,h=proj.height;
 const paths=seq.slice(2).map(points=>points.map(p=>p.map((x,k)=>x-points[0][k]))),pts=paths[v];
 const all=el('zoomPath').checked?pts:paths.flat();
 const center=[0,1,2].map(k=>(Math.min(...all.map(p=>p[k]))+Math.max(...all.map(p=>p[k])))/2);
 const scale=Math.max(.025,...all.map(p=>Math.hypot(...p.map((u,k)=>u-center[k]))));
 function transform(p){const [x,y,z]=p,xx=x*Math.cos(rot)+z*Math.sin(rot),zz=-x*Math.sin(rot)+z*Math.cos(rot);return [xx,y*Math.cos(tilt)-zz*Math.sin(tilt)];}
 const project=p=>{const [x,y]=transform(p.map((u,k)=>(u-center[k])/scale));return [w*.51+x*.39*h,h*.52-y*.39*h];};
 ctx.clearRect(0,0,w,h);ctx.lineWidth=1;ctx.font='13px system-ui';
 const ox=53,oy=h-38;[[1,0,0],[0,1,0],[0,0,1]].forEach((a,k)=>{const [x,y]=transform(a);ctx.beginPath();ctx.strokeStyle='#82948b';ctx.moveTo(ox,oy);ctx.lineTo(ox+28*x,oy-28*y);ctx.stroke();ctx.fillStyle='#495e54';ctx.fillText('PC'+(k+1),ox+32*x-5,oy-32*y);});
 const xy=pts.map(project);ctx.lineWidth=3;ctx.strokeStyle=colors[v];ctx.beginPath();xy.forEach(([x,y],j)=>j?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();
 xy.forEach(([x,y],j)=>{ctx.beginPath();ctx.arc(x,y,j===xy.length-1?6:3.5,0,Math.PI*2);ctx.fillStyle=j===xy.length-1?colors[v]:'#fff';ctx.fill();ctx.stroke();});
 ctx.fillStyle='#43564c';ctx.fillText('Oldest → newest · filled endpoint',12,22);
};
proj.onpointerdown=e=>{drag=[e.clientX,e.clientY];proj.setPointerCapture(e.pointerId);};proj.onpointermove=e=>{if(!drag)return;rot+=(e.clientX-drag[0])*.012;tilt+=(e.clientY-drag[1])*.012;drag=[e.clientX,e.clientY];drawGeo();};proj.onpointerup=()=>drag=null;
function conditions(){const id=roll().id;return ['a','b'].map(k=>replay[id][el('which'+k).value]);}
function drawRoll(){const t=+el('rollR').value;el('rollTime').textContent='Control '+t+' · '+(.05*t).toFixed(2)+' s';conditions().forEach((r,i)=>{
 const k=i?'b':'a',at=Math.min(r.steps,t),idx=Math.max(0,r.frames.findLastIndex(v=>v<=at));
 setSprite(el('cam'+k),'replays/'+r.file,idx);
 el('roll'+k).textContent=(r.goal?'Goal reached':'Horizon reached')+' at '+r.steps+' controls · '+r.cut.length+' planner calls · displayed control '+r.frames[idx];
 const cv=el('bar'+k),cx=cv.getContext('2d'),w=cv.width;cx.clearRect(0,0,w,20);cx.fillStyle='#c9d3cc';cx.fillRect(0,9,w,3);const mx=+el('rollR').max;
 cx.fillStyle=i?'#af6142':'#14816d';for(const p of r.cut)cx.fillRect(w*p/mx,3,1.5,13);cx.fillStyle='#18363b';cx.fillRect(w*at/mx,0,3,20);
 });}
function resetRoll(){el('rollR').max=Math.max(...conditions().map(r=>r.steps));el('rollR').value=0;drawRoll();}
function resetGeo(){el('geoR').max=c().seq.length-1;el('geoR').value=0;drawGeo();}
function toggle(btn,r,draw,inc){let timer;el(btn).onclick=()=>{if(timer){clearInterval(timer);timer=null;el(btn).textContent=btn==='playGeo'?'Play':'Play both';return;}el(btn).textContent='Pause';timer=setInterval(()=>{const sc=el(r);if(+sc.value>=+sc.max){clearInterval(timer);timer=null;el(btn).textContent=btn==='playGeo'?'Play':'Play both';return;}sc.value=Math.min(+sc.max,+sc.value+inc);draw();},150);};}
options(el('case'),geo.cases.map((r,i)=>[i,r.id+' · '+r.task.replaceAll('_',' ')]));options(el('rollcase'),geo.cases.map((r,i)=>[i,r.id+' · '+r.task.replaceAll('_',' ')]));
['a','b'].forEach((k,j)=>{const d=document.createElement('div');d.innerHTML='<label for="which'+k+'">Policy '+(j+1)+'</label><select id="which'+k+'"></select><canvas id="cam'+k+'" class="cam" width="112" height="112"></canvas><canvas class="framebar" id="bar'+k+'" width="420" height="20"></canvas><p class="meta" id="roll'+k+'"></p>';el('pair').appendChild(d);options(el('which'+k),Object.entries(arms));el('which'+k).value=j?'draw':'geometry';el('which'+k).onchange=resetRoll;});
el('case').onchange=resetGeo;el('rollcase').onchange=resetRoll;el('geoR').oninput=drawGeo;el('rollR').oninput=drawRoll;el('view').onchange=drawGeo;el('zoomPath').onchange=drawGeo;
el('pca').textContent='Each projected axis was fitted solely on '+geo.axes.source_episodes+' training demonstrations. Three axes capture '+(100*geo.axes.first_three_variance_fraction).toFixed(1)+'% of their standardized raw visual variance. All five displayed bends use the original 2,304 coordinates. Paths share source axes and start at a common plotted origin. The default scale is shared across all five paths at a frame. “Fit selected path” can magnify small projections.';
function table(node,heads,rows){const tr=arr=>{const row=document.createElement('tr');arr.forEach(t=>{const c=document.createElement(node.rows.length?'td':'th');c.textContent=t;row.appendChild(c);});node.appendChild(row);};tr(heads);rows.forEach(tr);}
if(results){el('conclusion').innerHTML=results.intro;table(el('endpoints'),results.columns,results.rows);table(el('seeds'),results.seedColumns,results.seedRows);el('diagnose').innerHTML=results.diagnostic;}
resetGeo();toggle('playGeo','geoR',drawGeo,1);
if(replay){resetRoll();toggle('playRoll','rollR',drawRoll,3);}else{el('physics').hidden=true;}
if(!results){el('result').hidden=true;el('scope').hidden=true;document.querySelectorAll('nav a').forEach(a=>{if(['#result','#physics','#scope'].includes(a.getAttribute('href')))a.hidden=true;});}
