"use strict";
window.traces={};
const names={gru:"GRU",causal:"Causal attention",bidi:"Observed-window attention",goal_memory:"Goal memory",correspond:"Patch correspondence",binding:"Causal binding",binding_state:"Binding + state prediction",binding_action:"Binding + action-conditioned prediction"};
const kinds=Object.keys(names), els=id=>document.getElementById(id), pc=x=>(100*x).toFixed(1)+"%", num=x=>x===null?"—":x;
const imageCache={}, active=[null,null];let serial=0,playing=null;
function elt(tag,text){const n=document.createElement(tag);if(text!==undefined)n.textContent=text;return n}
function row(body,cells){const tr=elt("tr");for(const text of cells)tr.append(elt("td",text));body.append(tr)}
function fraction(r,k="successes",n="trials"){return r&&r[n]?r[k]+"/"+r[n]+" ("+pc(r[k]/r[n])+")":"—"}
function summary(){
 els("status").textContent=scores.observed.toLocaleString()+" / "+scores.expected.toLocaleString()+" registered physical rollouts archived. "+(scores.complete?"The full paired cohort is complete.":"This view is an interim archive; some conditions have different numbers of completed trials.");
 const body=els("results").tBodies[0];for(const k of kinds){const a=scores.groups.all[k];if(!a)continue;row(body,[names[k],fraction(scores.groups.familiar[k]),fraction(scores.groups.unseen[k]),fraction(a,"held_lift_25mm","eligible"),a.planner_calls.toLocaleString()]);}
 const d=scores.contrasts.all.find(x=>x.arms.join()==="causal,bidi"&&x.metric==="success");
 if(d)els("contrast").textContent="Across "+d.n+" matched runs, observed-window attention alone solved "+d.wins+" cases that causal attention missed; causal attention alone solved "+d.losses+". Difference "+(100*d.rate_difference).toFixed(1)+" percentage points (task-cluster 95% interval "+d.task_cluster_ci95.map(x=>(100*x).toFixed(1)).join(" to ")+").";
}
const select={};
function options(id,label,values,preferred){let s=select[id];if(!s){const n=elt("label",label+" ");s=elt("select");n.append(s);els("selectors").append(n);select[id]=s}
 const old=preferred??s.value;s.replaceChildren();for(const [key,text] of values){const o=elt("option",text);o.value=key;s.append(o)}if([...s.options].some(o=>o.value===String(old)))s.value=old;return s}
const uniq=a=>Array.from(new Set(a));
function setup(){
 options("suite","Suite",uniq(records.map(r=>r.suite)).sort().map(k=>[k,k==="10"?"LIBERO-10":k]),"object");
 for(const id of ["task","init","seed","left","right"])options(id,({task:"Task",init:"Start",seed:"Fit seed",left:"Left motor",right:"Right motor"})[id],[]);
 for(const s of Object.values(select))s.onchange=()=>populate(false);
 populate(true);
}
function populate(init){
 let pool=records.filter(r=>r.suite===select.suite.value);options("task","Task",uniq(pool.map(r=>r.task)).sort((a,b)=>a-b).map(x=>[x,x]));
 pool=pool.filter(r=>r.task===Number(select.task.value));options("init","Start",uniq(pool.map(r=>r.init)).sort((a,b)=>a-b).map(x=>[x,x]));
 pool=pool.filter(r=>r.init===Number(select.init.value));options("seed","Fit seed",uniq(pool.map(r=>r.seed)).sort((a,b)=>a-b).map(x=>[x,x]));
 pool=pool.filter(r=>r.seed===Number(select.seed.value));const variants=kinds.filter(k=>pool.some(r=>r.kind===k)).map(k=>[k,names[k]]);
 options("left","Left motor",variants,init?"causal":select.left.value);options("right","Right motor",variants,init?(variants.some(a=>a[0]==="bidi")?"bidi":variants.at(-1)?.[0]):select.right.value);
 if(!pool.length)return;active[0]=pool.find(r=>r.kind===select.left.value);active[1]=pool.find(r=>r.kind===select.right.value);switchRun();
}
function fetchTrace(r){const n=r.file.slice(0,-4);const source=window.traces[n]?Promise.resolve():new Promise((ok,bad)=>{const script=document.createElement("script");script.src="traces/"+n+".js";script.onload=ok;script.onerror=bad;document.head.append(script)});
 if(!imageCache[n])imageCache[n]=new Promise((ok,bad)=>{const im=new Image();im.onload=()=>ok(im);im.onerror=bad;im.src="frames/"+n+".webp"});
 return Promise.all([source,imageCache[n]]).then(x=>[window.traces[n],x[1]]);
}
let payload=[];
async function switchRun(){
 const token=++serial;clearInterval(playing);playing=null;els("play").textContent="Play";payload=[];els("time").value=0;
 const cases=[...active];els("instruction").textContent=cases[0].instruction;els("time").max=Math.max(...cases.map(r=>r.steps));
 const loads=await Promise.all(cases.map(fetchTrace));if(token!==serial)return;payload=loads;
 els("runs").replaceChildren();els("trajectory").replaceChildren();
 for(const r of cases){const n=elt("article");n.append(elt("h3",names[r.kind]));const c=elt("canvas");c.className="scene";c.width=128;c.height=128;n.append(c);
 const outcome=elt("p",(r.success?"Task solved":"Task unfinished")+" · "+r.steps+" controls · "+r.calls+" planner calls");outcome.className="numbers";n.append(outcome);
 const m=elt("p","First target touch "+num(r.first_contact)+" · bilateral grasp "+num(r.first_grasp)+" · held lift "+num(r.first_lift));m.className="small";n.append(m);const now=elt("div");now.className="numbers now";n.append(now);els("runs").append(n);
 const p=elt("article");p.append(elt("h3",names[r.kind]));const pc=elt("canvas");pc.width=600;pc.height=570;pc.className="path";p.append(pc);els("trajectory").append(p)}
 show();ablation();
}
function ablation(){
 const r=active[0];const d=demonstrations[r.tag];const body=els("ablation").tBodies[0];body.replaceChildren();if(!d)return;
 els("ablationActor").textContent=names[r.kind]+" · fit seed "+r.seed;const observed=d.splits.validation.ablation;const unseen=d.splits.unseen.ablation;
 const labels={observed:"All observed inputs",wrong_goal:"Different instruction",no_camera:"Camera at source mean",no_proprio:"Robot state at source mean",no_prior:"Previous command zeroed",no_jaw:"Measured jaw zeroed",no_time:"Time zeroed",static_camera:"Current image repeated",shuffle_cells:"Spatial cells shifted"};
 for(const k of Object.keys(observed)){const a=observed[k],b=unseen[k];row(body,[labels[k]||k,a.arm_mae.toFixed(3),b.arm_mae.toFixed(3),pc(a.jaw_error),pc(b.jaw_error)])}
}
function drawCurve(ctx,pts,x,y,w,h,tidx,label,variance){
 ctx.fillStyle="#243d3e";ctx.font="bold 18px system-ui";ctx.fillText(label,x+8,y+22);ctx.fillStyle="#586d68";ctx.font="13px system-ui";ctx.fillText("Top three source axes: "+pc(variance.reduce((sum,i)=>sum+i,0))+" variance",x+8,y+43);
 if(!pts.length)return;
 const yaw=Number(els("angle").value)*Math.PI/180, tilt=-.36;
 const flat=pts.map(([px,py,pz])=>{const z=px*Math.sin(yaw)+pz*Math.cos(yaw);return [px*Math.cos(yaw)-pz*Math.sin(yaw),py*Math.cos(tilt)-z*Math.sin(tilt)]});
 let xmin=Math.min(...flat.map(v=>v[0])),xmax=Math.max(...flat.map(v=>v[0])),ymin=Math.min(...flat.map(v=>v[1])),ymax=Math.max(...flat.map(v=>v[1]));
 const s=Math.min((w-32)/(Math.max(.001,xmax-xmin)),(h-69)/(Math.max(.001,ymax-ymin)));const xy=flat.map(([a,b])=>[x+w/2+(a-(xmin+xmax)/2)*s,y+48+(h-60)/2-(b-(ymin+ymax)/2)*s]);
 for(let i=1;i<xy.length;i++){ctx.strokeStyle=i<=tidx?"hsl("+(158+45*i/xy.length)+" 43% 35%)":"#bdcdca";ctx.lineWidth=i<=tidx?2.25:1.2;ctx.beginPath();ctx.moveTo(...xy[i-1]);ctx.lineTo(...xy[i]);ctx.stroke()}
 ctx.fillStyle="#182e33";ctx.beginPath();ctx.arc(...xy[Math.min(tidx,xy.length-1)],4.5,0,Math.PI*2);ctx.fill();
}
function show(){
 const t=Number(els("time").value);els("timeLabel").textContent="Control "+t+" · "+(t/20).toFixed(2)+" s";if(!payload.length)return;
 const scenes=els("runs").querySelectorAll("article");const paths=els("trajectory").querySelectorAll("canvas");
 for(let i=0;i<2;i++){const [d,im]=payload[i],r=active[i];const q=Math.min(t,r.steps),act=Math.min(q,r.steps-1);let f=0;for(let j=0;j<d.frames.length;j++)if(d.frames[j]<=q)f=j;
 const c=scenes[i].querySelector("canvas"),ctx=c.getContext("2d");ctx.drawImage(im,(f%d.cols)*d.width,Math.floor(f/d.cols)*d.height,d.width,d.height,0,0,c.width,c.height);
 scenes[i].querySelector(".now").textContent="Image tick "+d.frames[f]+" · "+(d.jaw[act]?"Jaw command closed":"Jaw command open")+" · "+(d.held[q]?"Named target held ≥25 mm":d.touch[q]?"Named target touched":"No named-target pad contact");
 const ct=paths[i].getContext("2d");ct.clearRect(0,0,600,570);const l=Math.min(Math.floor(act/10),d.launch.length-1);
 drawCurve(ct,d.raw,0,0,600,197,act,"Exterior camera · every control",d.fraction[0]);drawCurve(ct,d.mixed,0,197,600,198,l,"Enriched state · actual decision calls",d.fraction[1]);drawCurve(ct,d.window[l],0,396,600,172,11,"Twelve tokens at decision "+d.launch[l],d.fraction[1]);}
}
els("time").oninput=show;els("angle").oninput=show;els("play").onclick=()=>{if(playing){clearInterval(playing);playing=null;els("play").textContent="Play";return}els("play").textContent="Pause";if(+els("time").value>=+els("time").max)els("time").value=0;playing=setInterval(()=>{const t=Number(els("time").value)+1;els("time").value=t;show();if(t>=+els("time").max){clearInterval(playing);playing=null;els("play").textContent="Play"}},50)};
function extra(){
 if(!window.supplementary)return;
 const studies=supplementary.studies,cal=supplementary.revision_calibration;
 const titles={camera:"Can the learned physical camera improve a strong ACT?",fragments:"Can the motor reuse a demonstrated action fragment?",revision:"Does revising an earlier token change physical control?",coverage:"Does five-demonstration instruction coverage unlock long tasks?",regional:"How do equal-capacity camera interfaces compare?"};
 const explanation={camera:"All variants retain the complete 2,304-D visual measurement. The two fine-tuned alternatives add identically sized residual adapters to original PCA cells or a causal camera trained to encode displacement. Ordinary temporal attention receives the same upstream physical training as displacement.",fragments:"A learned readout searches 18,500 source fragments using the live scene, instruction and measured robot state. The associated-value control shuffles which historical action sequence each source key returns. Each ACT decoder and planner cadence stays fixed.",revision:"Both conditions keep the exact same most recent enriched state, ACT weights and decoder. The diagnostic changes whether earlier tokens can use later frames already observed within the twelve-frame window. A triangular actor is the numerical control.",coverage:"Each original long instruction is tested twice at equal training exposure. One actor receives five demonstrations for that instruction. The other receives 25 demonstrations covering five other long instructions. This is a few-shot experiment with native start indices 5 and 35.",regional:"Original DINO, causal EMA-DINO and original INERTIA each supply 17 independently projected spatial cells of 32 values. All nine models receive the same training examples, parameters and planning interval."};
 const label={frozen_full:"Unchanged ACT",original_cells:"Original-cell adapter",learned_cells:"Learned displacement adapter",ordinary_attention:"Ordinary physical attention adapter",paired_memory:"Associated demonstrations",shuffled_memory:"Shuffled associations",causal_revised:"Causal · full history",causal_prefix_only:"Causal · per-token prefix",bidi_revised:"Observed window · full history",bidi_prefix_only:"Observed window · per-token prefix",no_extra:"Original ACT",own_five:"Five for this instruction",other_tasks:"Five other instructions",raw:"Raw DINO",ema:"Causal EMA-DINO",v1c:"Original INERTIA"};
 for(const [key,title] of Object.entries(titles)){const box=elt("details");box.append(elt("summary",title));box.append(elt("p",explanation[key]));const s=studies[key];if(s){
 const n=s.expected||s.required;
 box.append(elt("p",s.observed+" / "+n+" registered trajectories archived."));
 const groups=s.groups||s.score;let display=groups.long||groups.all||groups.familiar;let arms=display.rates||display.arms;const table=elt("table"),head=elt("tr"),body=elt("tbody");
 for(const name of ["Motor","Whole goal","Held target lift"])head.append(elt("th",name));table.append(head,body);
 if(key==="regional")display=groups.all;
 for(const [k,a]of Object.entries(arms))row(body,[label[k]||k,fraction(a),fraction(a,"held_lift_25mm","eligible")]);box.append(table);
 if(key==="coverage")box.append(elt("p","The table above uses only the ten long instructions. Six familiar probe starts per fit measure retention separately."));
 }
 if(key==="revision"&&cal.bidi_11){const x=cal.bidi_11.bf16;box.append(elt("p","On "+x.windows+" held-source histories, replacing revisited earlier states changed "+x.changed_jaw+" / "+x.tested_commands+" jaw commands in the first bidirectional fit. The newest token had maximum difference "+x.last_token_max_abs+"."));}
 els("additional").append(box);}
}
function modelDetail(){
 const fp=x=>x===null?"—":((100*x.rate_difference).toFixed(1)+" pp ["+x.task_cluster_ci95.map(c=>(100*c).toFixed(1)).join(", ")+"] · "+x.n+" pairs");
 const fam=scores.contrasts.familiar.filter(x=>x.metric==="success"),un=scores.contrasts.unseen.filter(x=>x.metric==="lift");
 for(const f of fam){const k=f.arms.join("|");row(els("effects").tBodies[0],[names[f.arms[0]]+" → "+names[f.arms[1]],fp(f),fp(un.find(x=>x.arms.join("|")===k)||null)])}
 for(const k of kinds)for(const seed of [11,22,33]){const a=fits[k+"_"+seed];if(!a)continue;const r=scores.by_seed[String(seed)][k];row(els("fitStats").tBodies[0],[names[k]+" · "+seed,a.params.toLocaleString(),a.chosen.toLocaleString(),a.validation[String(a.chosen)].action_l1.toFixed(3),fraction(r)])}
}
summary();modelDetail();extra();if(records.length)setup();

function dimensionality(){
 const fields=["top_three","entropy_effective_rank","axes_for_90pct"];
 const med=xs=>{let arr=[...xs].sort((a,b)=>a-b);return (arr[(arr.length-1)>>1]+arr[arr.length>>1])/2;};
 const add=(name,rr)=>{if(!rr.length)return;let v=fields.map(k=>med(rr.map(x=>x[k])));row(els("dimensionality").tBodies[0],[name,pc(v[0]),v[1].toFixed(1),v[2].toFixed(1)]);};
 const local=Object.values(supplementary.motion_dimensions||{}),source=supplementary.source_dimensions||{};
 for(const [k,caption] of [["full_raw","DINO"],["full_ema","Causal EMA-DINO"],["full_v1c","INERTIA"]])add(caption+" · within each native motion",local.map(r=>r[k]));
 if(source.camera)add("Original full INERTIA · pooled source observations",[source.camera]);
 for(const k of kinds){const zz=[11,22,33].map(s=>source[k+"_"+s]?.source_only).filter(Boolean);if(zz.length)add(names[k]+" · source, "+zz.length+" fit"+(zz.length>1?"s":""),zz);}
}
dimensionality();
