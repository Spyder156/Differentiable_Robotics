// The physical branches and gates are merged only after the independent decision lock.
function showProspective(data){
  if(!data)return;
  const root=$('freshContent'),intro=el('p','Every condition starts from the same frozen ACT. Carry executes its existing plan. Refresh asks that same ACT for a new 20-command proposal, inserts its first five commands, then returns to the original ten-control calendar. Reference retry instead opens, relocates the grasp using a task-specific visual template, and switches to servo control. Each alternative was executed in LIBERO.');
  root.replaceChildren(intro);
  const active=data.summary;const d=active.groups.all;
  const message=el('p','On '+active.cases+' fresh starts, carrying the ACT plans completed '+d['carry vs carry'].a+' tasks. Refreshing the same motor early completed '+d['early_refresh vs carry'].a+' and refreshing late completed '+d['late_refresh vs carry'].a+'. The reference controller completed '+d['early_retry vs carry'].a+' when invoked early and '+d['late_retry vs carry'].a+' when invoked late.');message.className='finding';root.append(message);
  const fo=el('label','Prospective cohort'),filter=el('select');for(const k in active.groups)filter.add(new Option(k,k));fo.append(filter);root.append(fo);
  const t=el('div');t.className='wide';root.append(t);
  const titles={carry:'ACT on its ordinary plan',early_refresh:'Fresh ACT proposal · early',late_refresh:'Fresh ACT proposal · late',early_retry:'Reference-assisted retry · early',late_retry:'Reference-assisted retry · late'};
  function refresh(){const group=active.groups[filter.value];table(t,['Executed alternative','Goals','Wins / losses vs carry','Paired Δ (95% task interval), pp','ACT calls / 100 controls','Reference-controlled ticks'],Object.entries(titles).map(([k,title])=>{const s=group[k+' vs carry'];return [title,s.a+' / '+s.n,s.rescued+' / '+s.spoiled,percent(s.points)+' '+interval(s.cluster_ci_points),(100*s.actual_act_calls/s.applied_controls).toFixed(2),s.reference_controls]}))}filter.onchange=refresh;refresh();
  const note=el('p','The reference-assisted controller stops querying ACT after a retry. Calls per 100 alone therefore understate its compute and task-specific information. Native actions, physical state and camera matches are audited separately.');note.className='muted';root.append(note);
  const head=el('h3','Compare the full native futures');root.append(head);
  const form=el('div');form.className='choice';root.append(form);
  function field(caption,id,entries){const lab=el('label',caption),s=el('select');s.id=id;for(const [value,text] of entries)s.add(new Option(text,value));lab.append(s);form.append(lab);return s}
  const cases=data.rows,sel=field('Registered start','pcase',cases.map(r=>[r.id,r.instruction+' · '+r.init+' · '+r.mode])), arm=field('Alternative to ordinary ACT','parm',Object.entries(titles).filter(([k])=>k!=='carry'));
  const cam=field('View','pview',[['rgb','Exterior'],['wrist','Wrist']]);
  const grid=el('div');grid.id='prospectiveFilms';grid.className='pair';root.append(grid);const controls=el('div');controls.className='controls';root.append(controls);
  const play=el('button','Play'),range=el('input'),txt=el('output'),jump=el('button','Jump to fork'),end=el('button','Endpoint');range.id='prospectiveTick';jump.id='prospectiveJump';end.id='prospectiveEnd';range.type='range';range.min=0;range.step=1;range.setAttribute('aria-label','Prospective control tick');controls.append(play,range,txt,jump,end);
  const plans=el('details'),psum=el('summary','Inspect all five queued and freshly proposed commands'),plantext=el('p'),planbody=el('div');planbody.id='planNumbers';planbody.className='pair';plans.append(psum,plantext,planbody);root.append(plans);
  let row,streams=[],timer,epoch=0;
  function pause(){clearInterval(timer);timer=null;play.textContent='Play'}
  function planMatrix(parent,actions,name){const a=el('article'),h=el('h3',name),tb=el('table');tb.className='mini';a.append(h,tb);
    const tr=el('tr');['Step','X','Y','Z','Rx','Ry','Rz','Grip'].forEach(v=>tr.append(el('th',v)));tb.append(tr);
    for(const [i,u] of actions.entries()){const r=el('tr');r.append(el('td',i+1));for(const v of u){const td=el('td',v.toFixed(2));td.style.backgroundColor=v<0?'rgba(183,91,44,'+(Math.abs(v)*.36)+')':'rgba(49,125,100,'+(Math.abs(v)*.35)+')';r.append(td)}tb.append(r)}parent.append(a)}
  function setup(){pause();const current=++epoch;row=cases.find(r=>r.id===sel.value);const alt=arm.value,arms=['carry',alt];streams=[];grid.replaceChildren();
    range.max=Math.max(...arms.map(a=>row.arms[a].steps));range.value=Math.max(0,row.arms[alt].fork);
    for(const a of arms){const v=row.arms[a],m=v.film,box=el('article'),cv=el('canvas'),im=new Image,note=el('div'),stamp=el('small');cv.className='canvas';cv.width=m.w;cv.height=m.h;box.className='film-only';
      const score=el('div',(v.success?'Full goal achieved':'Timed out')+' · '+v.calls+' ACT calls · '+v.steps+' controls');score.className='stat '+(v.success?'solved':'missed');box.append(el('h3',titles[a]),cv,score,note,stamp);grid.append(box);
      streams.push({v,m,im,cv,note,stamp});im.onload=()=>{if(current===epoch)render()};im.src=m[cam.value];}
    const stage=alt.split('_')[0];const dif=row.plan[stage+'_refresh'];planbody.replaceChildren();if(dif){plantext.textContent='At native tick '+row[stage]+' both alternatives observe the same running state. The proposal changed '+dif.changed_gripper_signs+' of five gripper signs; mean absolute six-axis command change '+dif.arm_mae.toFixed(3)+'. These matrices compare the baseline plan with a paid ACT requery, even when the film above shows the separate reference controller.';planMatrix(planbody,dif.retained_five,'Already queued');planMatrix(planbody,dif.fresh_five,'Fresh proposal');}else{plantext.textContent='The episode terminated before reaching this opportunity.'}render();}
  function render(){const tick=+range.value;txt.textContent='Control '+tick;for(const {v,m,im,cv,note,stamp} of streams){let i=0;while(i+1<m.ticks.length&&m.ticks[i+1]<=tick)i++;if(im.complete&&im.naturalWidth)cv.getContext('2d').drawImage(im,(i%8)*m.w,Math.floor(i/8)*m.h,m.w,m.h,0,0,cv.width,cv.height);let t=Math.min(tick,v.steps);note.textContent='Target '+labels[m.stage[t]]+' · height '+m.height_mm[t].toFixed(0)+' mm';stamp.textContent='Camera tick '+m.ticks[i]+(t===v.steps?' · endpoint':m.applied_grip[t]<0?' · open command':' · close command');}}
  [sel,arm,cam].forEach(s=>s.onchange=setup);end.onclick=()=>{pause();range.value=range.max;render()};jump.onclick=()=>{pause();range.value=Math.max(0,row.arms[arm.value].fork);render()};range.oninput=render;
  play.onclick=()=>{if(timer){pause();return}if(+range.value>=+range.max)range.value=0;play.textContent='Pause';timer=setInterval(()=>{range.value=Math.min(+range.value+4,+range.max);render();if(+range.value>=+range.max)pause()},110)};setup();
  const gated=el('details'),heading=el('summary','What did the learned gate contribute?');gated.append(heading);
  for(const [family,methods] of Object.entries(active.gate_scores)){gated.append(el('h3',family==='act_query'?'ACT requery':'Reference-assisted recovery'));const wrap=el('div');gated.append(wrap);table(wrap,['Clock','Goals','Early / late / carry','Elective acts','Actual ACT calls','Expected goals at same within-task frequency'],Object.entries(methods).map(([k,s])=>[k,s.vs_carry.a+' / '+s.vs_carry.n,[Object.keys(s.choices).filter(v=>v.startsWith('early')).map(v=>s.choices[v])[0]||0,Object.keys(s.choices).filter(v=>v.startsWith('late')).map(v=>s.choices[v])[0]||0,s.choices.carry||0].join(' / '),s.realized_elective,s.actual_queries,s.blind_expected.toFixed(1)]));}
  root.append(gated);
}
showProspective(fresh);
