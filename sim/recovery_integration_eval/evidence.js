// Each row represents a complete physically executed future from the same case.
function showAttribution(data) {
  if (!data.fresh) return;
  const target = document.getElementById('attribution');
  const summary = data.fresh.summary;
  const families = {act_query: 'Another ACT query', reference_retry: 'Reference-assisted retry'};
  function block(title, text, heads, rows) {
    const section = el('details'), body = el('div');
    body.className = 'wide';
    section.append(el('summary', title), el('p', text), body);
    table(body, heads, rows);
    target.append(section);
  }
  if (data.support) {
    const s=data.support;const rr=[];
    for(const [family,title] of Object.entries(families)) {const g=s.timing[family];rr.push([title,g.count+' / '+s.cases,Object.keys(g.tasks).length,g.every_arm_failed,g.every_arm_succeeded,g.hindsight_ceiling]);}
    block('How often did source reward teach a preference?', 'All 60 source cases contribute to fitting. Only a case on which the three physical alternatives finish with different terminal rewards supplies a timing preference. The source opportunities were elected by an opening-to-closing command on '+s.opportunity_trigger.queued_close+' starts and by the task-reference deadline on '+s.opportunity_trigger.reference_deadline+'.',
      ['Actuator','Reward-sensitive cases','Instructions with a preference','Every alternative failed','Every alternative succeeded','Hindsight goals'],rr);
  }
  const rows = [];
  for (const [family, title] of Object.entries(families)) {
    const source = summary.source_constant_controls[family];
    const x = summary.gate_contrasts[family].all.ensemble;
    const gain = x.signed_vs.direct;
    const options = family === 'act_query' ? ['carry','early_refresh','late_refresh'] : ['carry','early_retry','late_retry'];
    const possible = data.fresh.rows.map(r => options.map(a => r.arms[a].success ? 1 : 0));
    const ceiling = possible.reduce((a,v) => a + Math.max(...v), 0);
    const variable = possible.filter(v => Math.max(...v) !== Math.min(...v)).length;
    rows.push([title, x.goals.signed, x.goals.direct, gain.rescued+' / '+gain.spoiled,
      percent(gain.points)+' '+interval(gain.cluster_ci_points), x.action_disagreements_signed_direct,
      source.global_rule.paired.a, source.by_task.paired.a, variable, ceiling]);
  }
  block('How much could any timing rule have changed?', 'The two clocks share a motor within each row. Two simpler controls use source outcomes to choose a constant action, globally or per known instruction. The final column grants hindsight over the three recorded alternatives. Each column covers all 90 fresh starts.',
    ['Actuator','Signed turn','Direct','Turn rescues / spoils vs direct','Δ and 95% task interval, pp','Choices differed','Source constant','Source task rule','Starts sensitive to choice','Hindsight ceiling'], rows);
  if (data.acquisition) {
    const fig=el('figure'),link=el('a'),img=el('img');link.href='evidence/native-cases.pdf';
    img.src='evidence/native-cases.png';img.alt='Three physical experiments showing a rescue, a spoiled existing grasp, and a successful ACT requery';img.style.width='100%';fig.style.margin='18px 0';link.append(img);fig.append(link,el('figcaption','One hash-selected example per measured outcome pattern. The full gallery above includes all 90 starts. Open the figure for its PDF.'));target.append(fig);
    const a=data.acquisition.contrasts,held=a.late_retry.common_stage_3.paired,miss=a.late_retry.common_stage_0.paired;
    const wins=a.early_retry.all.outcomes.rescued;
    block('Which fresh ACT failures did the retry actually rescue?', 'The early retry rescued '+wins.n+' starts. In '+wins.alt_lift_and_carry_no_lift+' of them the retry newly produced a measured bilateral grasp and 25 mm lift. At the late fork, continuing the ACT succeeded on '+held.b+' of '+held.n+' already-held starts, compared with '+held.a+' after invoking retry. When the fingers had no named target contact, retry succeeded on '+miss.a+' of '+miss.n+' versus '+miss.b+' when ACT continued.',
      ['Best named target stage in failed ACT run','Early reference rescues','Late reference rescues'], data.acquisition.stage_key.map((v,i)=>[v,a.early_retry.all.outcomes.rescued.carry_best_stage[i]||0,a.late_retry.all.outcomes.rescued.carry_best_stage[i]||0]));
  }
  if (data.public) {
    const q=data.public,m=q.cross_training;
    const fig=el('figure'),link=el('a'),img=el('img');link.href='evidence/motor-recovery-effects.pdf';img.src='evidence/motor-recovery-effects.png';img.alt='A common reference retry improves compact ACT outcomes but reduces released π0.5 outcomes, each measured relative to its own routine motor';img.style.width='min(100%,900px)';link.append(img);fig.style.margin='18px 0';fig.append(link);target.append(fig);
    block('Does a retry have the same value for a stronger pretrained motor?', 'All four native reset signals matched on all 90 physical starts, but different motors then issued different commands. Their own queued gripper plans supplied different intervention ticks in '+(90-q.common_trigger_tick_by_stage.early)+' starts. The public π0.5 also has a wrist camera, different pretraining, and a different action generator. All figures below count completed LIBERO goals.',
      ['Executed motor','Ordinary','Early assisted retry','Late assisted retry','Own finger policy','Own geometric clock','Own direct clock','Other motor’s geometric clock','Other motor’s direct clock'],
      [['Compact ACT',data.fresh.summary.groups.all['carry vs carry'].a,data.fresh.summary.groups.all['early_retry vs carry'].a,data.fresh.summary.groups.all['late_retry vs carry'].a,q.fingers.act_calibrated,m.act.goals.act_signed,m.act.goals.act_direct,m.act.goals.pi_signed,m.act.goals.pi_direct],
      ['Public π0.5',q.ordinary.carry,q.ordinary.early_retry,q.ordinary.late_retry,q.fingers.pi_calibrated,m.pi.goals.pi_signed,m.pi.goals.pi_direct,m.pi.goals.act_signed,m.pi.goals.act_direct]]);
    target.append(el('p','The cross-motor table uses separate source fits and a common visual observer. On π0.5 the calibrated finger policy kept all 90 original plans; importing the compact ACT’s finger policy instead completed '+q.fingers.act_transferred+' goals. The transfer gallery shows the four selected physical futures for each start.'));
  }
  if (data.option) {
    const p=data.option.option_to_option.panels,scope=p.all,targets=p.withheld,calls=data.option_allocation.methods;
    block('Can a learned recovery option make the timing decision matter?', 'The action generator can enter a learned recovery mode for the rest of the episode. Ordinary, forced early/late, and the original signed/direct clocks were physically deployed. The three additional prespecified curvature heads choose among the same measured futures. All variants receive the same opportunities.',
      ['Clock and actuator','Goals / 90','Recovery-unseen goals / 30'],[['carry','Continue base ACT'],['early','Always enter early'],['late','Always enter late'],['global_signed','Single-axis signed turn'],['global_direct','Original direct readout'],['energy','Fixed full-space curvature'],['context_turn','Context-dependent full turn'],['context_direct','Matched contextual direct'],['hindsight','Best measured future in hindsight']].map(([k,name])=>[name,scope.goals[k],targets.goals[k]]));
    target.append(el('p','The original signed clock intervened '+calls.signed.elective+' times and reached '+calls.signed.executed_goals+' goals. The direct clock intervened '+calls.direct.elective+' times and reached '+calls.direct.executed_goals+'. Randomly assigning each clock’s observed call types within each task gives expected scores of '+calls.signed.same_task_same_calls_expected.toFixed(1)+' and '+calls.direct.same_task_same_calls_expected.toFixed(1)+'. Their differing allocation of calls across tasks accounts for much of the gap. The matched contextual direct readout reached '+scope.goals.context_direct+'.'));
  }
  if(data.option_instruction){
    const x=data.option_instruction.summary.all;
    target.append(el('p','A further baseline uses one fixed choice per source instruction and defaults to the source-best late choice for a new instruction. It solved '+x.lookup+' of '+x.n+' goals with '+x.calls+' interventions. This secondary comparison was proposed after the aggregate option results were known; its choices were fitted only on the 60 separate calibration starts.'));
  }
  if (data.grid) {
    const g=data.grid,c=g.return_counts;block('What happened without reference-defined timing opportunities?', 'A separate learned recovery option could begin at native controls '+g.grid.join(', ')+', or carry until completion. Its clock saw 12 source starts. In 36 fresh live episodes (nine instructions, nominal and displaced), both clocks reproduced every sealed timing decision and corresponding goal. On every instruction they issued the same timing decision for its two physical conditions.',
      ['ACT option timing','Goals / 18'],[['Live signed turn',c.signed],['Live direct clock',c.direct],['Carry',c.carry],['Source-best constant',c.source_constant],['Hindsight over six actually measured futures',c.hindsight]]);
  }
  if (data.proprio) {
    const comparisons = [];
    for (const [family,title] of Object.entries(families)) for (const split of ['all','withheld']) {
      const r=data.proprio.result[family][split],v=r.paired.signed;
      comparisons.push([title,split==='all'?'All 90':'30 recovery-unseen',v.a,v.b,r.paired.direct.b,r.elective,
        v.rescued+' / '+v.spoiled,percent(v.points)+' '+interval(v.cluster_ci_points)]);
    }
    block('Could finger feedback alone choose the intervention?', 'This source-trained controller uses measured aperture, finger asymmetry, wrist height change and past applied gripper commands. Two tiny regressions choose whether to intervene at the early or late opportunity. Their regularization was selected by leaving out an entire source layout in each validation fold. The 90 test choices were sealed before inspecting their rewards.',
      ['Actuator','Cohort','Finger feedback','Signed turn','Direct','Elective acts','Finger wins / losses vs turn','Finger minus turn (95% task interval), pp'], comparisons);
  }
  if (data.grasp) block('Would perfect knowledge of a held lift suffice?', 'This diagnostic waits for the late opportunity. It intervenes only when the simulator reports that the named target is not currently held at least 25 mm above its starting height. The tested policy has no access to this measurement.',
    ['Actuator','Late interventions','Already held','Result / 90','Always late','Always early','Wins / losses vs carry'],
    Object.entries(data.grasp.result).map(([k,v])=>{const x=v.all;return [families[k],x.calls,x.late_held,x.vs_carry.a,x.vs_always_late.b,x.vs_always_early.b,x.vs_carry.rescued+' / '+x.vs_carry.spoiled];}));
  if (data.stale) block('Did a new camera observation improve the refreshed action?', 'On 45 prespecified starts, a separate native branch issued the same paid extra ACT call on the previous observation history, replaying the first five commands of its old plan. This controls for restarting the action sequence at step one.',
    ['Opportunity','Fresh history','Old history','Carry','Fresh rescues / spoils vs old','Fresh minus old, pp','Actual calls fresh / old'],
    Object.entries(data.stale.panels).map(([k,v])=>{const x=v.groups.all['fresh vs stale'];return [k,x.a,x.b,v.groups.all['fresh vs carry'].b,x.rescued+' / '+x.spoiled,percent(x.points)+' '+interval(x.cluster_ci_points),v.actual_queries.fresh+' / '+v.actual_queries.stale];}));
  if (data.sensitivity) {
    const changes=[];
    for (const [family,title] of Object.entries(families)) for(const method of ['signed','direct','blind_signed','age']) for(const move of ['zero_values','reverse_committed']) {
      const v=data.sensitivity.comparison[family][method][move];
      changes.push([title,method,move==='zero_values'?'Zero all command values':'Reverse committed suffix',v.mean_abs_utility.toFixed(4),v.changed_choices,v.actual_vs_intact.a+' / '+v.actual_vs_intact.b]);
    }
    block('Did the clocks use the current plan?', 'These input substitutions kept the same weights, camera, robot, instruction and timing. Reversing permutes only the ordered commands still due before the next regular query. The altered clock selects among previously executed physical futures; the altered command values themselves were never sent to the robot.',
      ['Actuator','Clock','Substitution','Mean |utility change|','Changed decisions / 90','Selected goals altered / intact'],changes);
  }
}
showAttribution(window.RECOVERY);
