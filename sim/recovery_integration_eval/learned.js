function showLearned(d){
  if(!d||!Object.keys(d.summary.motor_vs_ordinary).length)return;
  const root=el('section');root.id='trained';root.append(el('h2','Can the same ACT learn the recovery actions?'));
  const p=el('p','Both copies start from the same pretrained actor. Both train on the same ordinary demonstrations and the same successful recovery-state observations. One imitates the original ACT’s proposals there. The other receives the commands that actually carried out a successful reference recovery. Both run without a reference, hidden simulator state or a privileged grasp stage at deployment.');root.append(p);
  const summary=d.summary;const t=el('div');t.className='wide';root.append(t);
  table(t,['Fixed-ten deployment','Corrected / ordinary goals','Corrected solo / ordinary solo','Paired difference (95% interval), pp','Named target lifts','Actual ACT calls'],Object.entries(summary.motor_vs_ordinary).map(([seed,group])=>{const v=group.all;return ['Adaptation seed '+seed,v.a+' / '+v.b+' of '+v.n,v.rescued+' / '+v.spoiled,percent(v.points)+' '+interval(v.cluster_ci_points),v.lift_a+' / '+v.lift_b,v.calls_a+' / '+v.calls_b]}));
  const exp=el('details'),body=el('div');body.className='wide';exp.append(el('summary','Which instructions actually supplied successful correction commands?'),body);
  table(body,['Adaptation seed','Four positively taught tasks · corrected / ordinary of 40','Two enrolled tasks without a successful recovery · of 20','Three recovery-unseen tasks · of 30'],Object.entries(summary.motor_vs_ordinary).map(([seed,g])=>[seed,...['taught','enrolled_without_positive','withheld'].map(k=>g[k].a+' / '+g[k].b)]));root.append(exp);
  const pooled=summary.paired_across_seeds.all;root.append(el('p','Across completed adaptation seeds, the two policies solved '+pooled.a+' and '+pooled.b+' of '+pooled.n+' physically executed episodes each. The seeds share one pretrained ACT and repeat the same physical starts. The interval resamples instructions.'));
  const form=el('div');form.className='choice';root.append(form);
  function add(text,id,rows){const lab=el('label',text),s=el('select');s.id=id;for(const [k,v] of rows)s.add(new Option(v,k));lab.append(s);form.append(lab);return s}
  const s=add('Adaptation seed','motorSeed',Object.keys(summary.motor_vs_ordinary).map(k=>[k,k])), sc=add('Trial','motorTrial',[]),camera=add('Camera','motorCamera',[['rgb','Exterior'],['wrist','Wrist']]);
  const grid=el('div');grid.id='learnedFilms';grid.className='pair';root.append(grid);const controls=el('div');controls.className='controls';root.append(controls);const play=el('button','Play'),slider=el('input'),out=el('output'),end=el('button','Endpoint');slider.id='learnedTick';end.id='learnedEnd';slider.type='range';slider.min=0;slider.step=1;slider.setAttribute('aria-label','Learned motor control tick');controls.append(play,slider,out,end);
  let cards=[],gen=0,timer;
  function stop(){clearInterval(timer);timer=null;play.textContent='Play'}
  function populate(){sc.replaceChildren();const bank=d.rows['corrected_'+s.value+'_fixed'];for(const [id,r] of Object.entries(bank))sc.add(new Option(r.instruction+' · layout '+r.init+' · '+r.mode,id));setup()}
  function setup(){stop();const e=++gen;grid.replaceChildren();cards=[];const arms=['ordinary','corrected'];const states=arms.map(k=>d.rows[k+'_'+s.value+'_fixed'][sc.value]);
    slider.max=Math.max(...states.map(x=>x.steps));slider.value=0;
    for(const [j,r] of states.entries()){const im=new Image,cv=el('canvas'),a=el('article'),note=el('small');cv.className='canvas';cv.width=r.film.w;cv.height=r.film.h;
      const score=el('div',(r.goal?'Full goal achieved':'Timed out')+' · '+r.steps+' controls · '+r.calls+' ACT queries');score.className='stat '+(r.goal?'solved':'missed');
      a.append(el('h3',j?'Trained on successful recovery commands':'Trained on original ACT commands'),cv,score,note);grid.append(a);cards.push({r,cv,im,note});im.onload=()=>{if(e===gen)draw()};im.src=r.film[camera.value];}draw()}
  function draw(){const t=+slider.value;out.textContent='Control '+t;for(const {r,cv,im,note} of cards){const m=r.film;let i=0;while(i+1<m.ticks.length&&m.ticks[i+1]<=t)i++;if(im.complete&&im.naturalWidth)cv.getContext('2d').drawImage(im,(i%8)*m.w,Math.floor(i/8)*m.h,m.w,m.h,0,0,cv.width,cv.height);note.textContent='Camera tick '+m.ticks[i]+' · target '+labels[m.stage[Math.min(t,r.steps)]]+(t>=r.steps?' · endpoint':'');}}
  s.onchange=populate;sc.onchange=setup;camera.onchange=setup;slider.oninput=draw;end.onclick=()=>{stop();slider.value=slider.max;draw()};play.onclick=()=>{if(timer){stop();return}if(+slider.value>=+slider.max)slider.value=0;play.textContent='Pause';timer=setInterval(()=>{slider.value=Math.min(+slider.value+4,+slider.max);draw();if(+slider.value>=+slider.max)stop()},110)};populate();
  const methods=summary.corrected_seed11_fixed_weight_schedules;
  if(Object.keys(methods).length>1){const v=el('div');v.className='wide';root.append(el('h3','Timing with identical corrected-motor weights'),v);table(v,['Closed-loop deployment','Goals, relative to fixed','Wins / losses','Δ pp (95% interval)','Elective calls','Total ACT calls'],Object.entries(methods).map(([k,r])=>[k.replace('corrected_11_',''),r.a+' vs '+r.b+' of '+r.n,r.rescued+' / '+r.spoiled,percent(r.points)+' '+interval(r.cluster_ci_points),r.elective_a,r.calls_a]));}
  document.querySelector('#replays').before(root);
}
showLearned(window.RECOVERY.trained);
