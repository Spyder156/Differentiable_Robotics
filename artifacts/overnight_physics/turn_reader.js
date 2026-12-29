'use strict';
const el=id=>document.getElementById(id),data=window.turnEvidence,rows=data.cases,audit=data.audit;
const metrics={mixed_turn:['Mixed token','Signed turn'],visual_turn:['Exterior camera','Signed turn'],mixed_velocity:['Mixed token','Most recent movement direction'],visual_velocity:['Exterior camera','Most recent movement direction'],mixed_bend:['Mixed token','Unsigned bend'],visual_bend:['Exterior camera','Unsigned bend'],kinematics:['Measured robot','Two wrist translations and aperture changes']};
const percent=x=>(x*100).toFixed(1)+'%', pp=x=>(x*100).toFixed(1), interval=x=>x.map(percent).join(' to '), imageCache=new Map();
function grid(id,values){el(id).replaceChildren(...values.map(fields=>{const tr=document.createElement('tr');fields.forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.appendChild(td)});return tr}));}
function state(){const actor=el('actor').value,fold=el('fold').value,sample=el('sample').value;return {actor,fold,sample,group:audit.groups[actor+'/'+fold][sample],sync:sample==='same_query_tick'};}
function aggregate(){
 const {actor,fold,sample,group,sync}=state(),s=audit.support[actor],effect=group.paired_mixed_minus_raw;
 el('definition').textContent=sync?'Exploratory exact-time sensitivity. The same frozen direction orders two different official layouts of one instruction at precisely the same control. The positive state has just acquired its target; the matched alternative has never acquired it by this tick.':'Registered comparison. Each acquired episode supplies its first supported acquisition and an earlier query from the same trajectory. The earlier query minimizes the difference in two consecutive wrist-displacement and gripper-aperture changes.';
 el('headline').textContent=(sync?'Exact-time evidence: ':'Same-episode evidence: ')+group.pairs+' paired windows across '+group.tasks+' instructions. '+(effect?'The task-balanced mixed-turn advantage over the raw camera turn was '+pp(effect.delta)+' percentage points (95% task interval '+pp(effect.ci[0])+' to '+pp(effect.ci[1])+').':'');
 grid('aggregate',Object.entries(metrics).map(([key,m])=>[...m,percent(group.rates[key].rate),interval(group.rates[key].ci)]));
 el('population').textContent='Coverage for this actor: '+s.cases+' of 180 tapes qualified for the registered test. '+(sync?Object.entries(group.eligibility).map(([k,n])=>n+' '+k.replaceAll('_',' ')).join('; ')+'.':'Median residual hand-motion discrepancy '+Math.round(s.hand_mm_q10_median_q90[1])+' mm and aperture-change discrepancy '+Math.round(s.jaw_mm_q10_median_q90[1])+' mm. The positive query occurred '+s.time_difference_ticks_q10_median_q90[1]+' controls later at the median; selecting the later query would order every registered pair correctly.');
 if(sync){
 const same=audit.groups[actor+'/'+fold].registered_on_same_supported_positives;
 el('population').textContent+=' On these same positive episodes, the original within-tape scoring reached '+percent(same.rates.mixed_turn.rate)+' for the mixed turn and '+percent(same.rates.visual_turn.rate)+' for the raw turn. The exact-time test also changes the comparison layout and motion.';
 }
 const previous=el('case').value;el('case').replaceChildren();rows.filter(r=>r.actor===actor&&(!sync||r.folds[fold].same_tick)).forEach(r=>el('case').add(new Option(r.task+' · start '+r.start+' · fit '+r.seed+' · '+r.instruction,r.id)));
 if([...el('case').options].some(v=>v.value===previous))el('case').value=previous;
 el('limits').textContent='All '+audit.source_sha256_checks+' source files were independently rehashed. The reader independently reconstructed every eligible event, selected earlier query and '+audit.recomputed_feature_margins.toLocaleString()+' held-out margins. The registered negatives always come from an earlier stage; matching movement did not equalize elapsed time or object proximity. The statistic asks which known window came from acquisition. It does not test a deployable detector’s false-positive rate on arbitrary observations.';
 example();
}
function frames(id,slots,url,row){
 const dst=el(id);dst.replaceChildren();if(!imageCache.has(url)){const img=new Image();img.src=url;imageCache.set(url,img);}
 slots.forEach((s,j)=>{const fig=document.createElement('figure');fig.className='frame';const c=document.createElement('canvas');c.width=c.height=128;c.dataset.source=url;const im=imageCache.get(url);
 const render=()=>c.getContext('2d').drawImage(im,j*128,row*128,128,128,0,0,128,128);if(im.complete&&im.naturalWidth)render();else im.addEventListener('load',render,{once:true});
 const caption=document.createElement('figcaption');caption.textContent='Query '+s.tick+' · image '+s.frame_tick+' · '+(s.at_query.held?'held at query':'unheld at query')+(s.at_query.held!==s.in_frame.held?' · image-time label differs':'');fig.append(c,caption);dst.append(fig);});
}
function example(){
 const {fold,sync}=state(),r=rows.find(v=>v.id===el('case').value);if(!r)return;const src=r.folds[fold],negative=sync?r.same_tick_frames:r.control,other=src.same_tick,pred=sync?other.scores:src.prediction;
 el('instruction').textContent=r.instruction.charAt(0).toUpperCase()+r.instruction.slice(1)+'.';
 el('physical').textContent='Named target: '+r.goals.join(', ').replaceAll('_',' ')+' · first native held lift at tick '+r.first_lift+' · full native episode '+(r.success?'reached its goal.':'ended at the horizon.');
 el('negTitle').textContent=sync?'Matched elapsed time · other layout '+other.start:'Nearest eligible pre-acquisition window';
 frames('neg',negative,'frames/'+r.id+(sync?'_equal_time':'')+'.webp',0);frames('pos',r.event,'frames/'+r.id+'.webp',1);
 el('mismatch').textContent='Residual motion difference across the two ordered intervals: '+(sync?other.hand_mm:r.hand_mm).toFixed(1)+' mm hand translation and '+(sync?other.jaw_mm:r.jaw_mm).toFixed(1)+' mm aperture change. Endpoint time difference: '+(r.event[2].tick-negative[2].tick)+' controls ('+((r.event[2].tick-negative[2].tick)/20).toFixed(2)+' s).'+(sync?'':' '+r.matched_count+' earlier candidate windows were eligible on this tape.');
 grid('scores',Object.entries(metrics).map(([m,fields])=>[fields.join(' · '),pred[m].margin.toFixed(4),pred[m].correct===1?'Acquisition ranked higher':pred[m].correct===0?'Control ranked higher':'Tie']));
 el('source').textContent='Fit '+r.seed+' · '+src.source_pairs+' source pairs · '+src.sources.length+' source instruction identities: '+src.sources.join(', ')+'. Test identity '+r.task+' is excluded.'+(fold.endsWith('and_object')?' Every source row containing '+r.goals.join(', ')+' is also excluded.':'');
 const objectRows=[['Window','Tick','Native data for the instructed target']];for(const [label,records] of [['Control',negative],['Acquisition',r.event]])for(const s of records)objectRows.push([label,s.tick,s.at_query.targets.map(g=>g.name+' · '+(g.grasp?'bilateral grasp':'no bilateral grasp')+' · '+g.rise_mm.toFixed(1)+' mm rise').join(' / ')]);
 const tab=document.createElement('table');objectRows.forEach(ar=>{const tr=document.createElement('tr');ar.forEach(v=>{const td=document.createElement('td');td.textContent=v;tr.append(td)});tab.append(tr)});el('objects').replaceChildren(tab);
}
for(const k of ['actor','fold','sample'])el(k).addEventListener('change',aggregate);
el('case').addEventListener('change',example);aggregate();
