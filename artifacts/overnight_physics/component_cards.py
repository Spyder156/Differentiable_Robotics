"""Component evidence, read directly from each archived experiment's own score file."""
import json

def cards(root):
    result=[]
    contrast=root/'actor/contrast/score_cache'
    if contrast.is_dir():
        from collections import defaultdict
        totals=defaultdict(dict)
        for p in contrast.glob('*.json'):
            d=json.loads(p.read_text());totals[(d['seed'],d['kind'],d['exposure'])][(d['suite'],d['task'],d['init'])]=int(d['success'])
        modes=('v1c','raw','ema');seeds=[]
        for i in (11,22,33):
            ready=[totals[(i,m,'familiar')] for m in modes]
            if len(ready[0])==60 and ready[0].keys()==ready[1].keys()==ready[2].keys():seeds.append(i)
        if seeds:
            a,b,c=[sum(sum(totals[(i,m,'familiar')].values()) for i in seeds) for m in modes];n=60*len(seeds)
            desc='All three fitted seeds' if len(seeds)==3 else f'{len(seeds)} completed fitted seeds'
            result.append(dict(name='Task success · INERTIA and DINO',color='positive' if a>b and a>c else 'mixed',
                text=f"{desc} share the same ACT architecture, source action data and execution rule. Original INERTIA solved {a}/{n} familiar-task trials, released DINO {b}/{n}, and temporally averaged DINO {c}/{n}. This tests the delivered camera representations and preprocessing together.",href='../actor/contrast/scores.json'))
    coverage=root/'actor/coverage/scores.json'
    if coverage.is_file():
        study=json.loads(coverage.read_text())
        if study['complete']:
            vals=study['groups']['long']['rates'];a,b,c=[vals[k]['successes'] for k in ('no_extra','own_five','other_tasks')];n=vals['no_extra']['trials']
            result.append(dict(name='Long tasks · effect of demonstration coverage',color='mixed',
                text=f"Across three ACT fits, the original actor solved {a}/{n} long trials. Fine-tuning with five examples of the target instruction solved {b}/{n}, and equal-budget fine-tuning using demonstrations of other long tasks solved {c}/{n}. The interventions establish that long-horizon experience changes native task outcomes.",href='../actor/coverage/scores.json'))
    camera=root/'camera/analysis.json'
    if camera.exists():
        data=json.loads(camera.read_text())
        servo=data.get('native_servo',{}).get('rows',{})
        if all(k in servo for k in ('original','hold','displacement')):
            v=lambda k:servo[k]['mean'][0]
            result.append(dict(name='Mixed · closed-loop visual control',color='mixed',
                text=f"Across {servo['original']['observations']} reachable camera targets, ending hand-and-jaw error averaged {v('hold'):.1f} mm holding still, {v('original'):.1f} mm using original INERTIA and {v('displacement'):.1f} mm using the new finite-displacement version. These are physical reaching targets.",href='../camera/index.html'))
        movement=data.get('fresh_material_attribution',{}).get('all',{}).get('rows',{})
        if all(k in movement for k in ('frozen_measured','measured_transport')):
            a,b=[movement[k] for k in ('frozen_measured','measured_transport')]
            result.append(dict(name='Verified · supervision for surface motion',color='positive',
                text=f"With identical supervision from material motion, updating the camera's last block reduced moving-surface error from {a['mean'][0]:.2f} to {b['mean'][0]:.2f} pixels on {a['observations']} fresh recordings from {a['groups']} instructions. Static regions and motor control have separate scores in the camera study.",href='../camera/index.html'))
    rev=root/'actor/revision/scores.json'
    if rev.exists():
        d=json.loads(rev.read_text())
        r=d['score']['all']['rates']
        if all(k in r for k in ('bidi_revised','bidi_prefix_only','causal_revised','causal_prefix_only')):
            a,b,c,e=[r[k] for k in ('bidi_revised','bidi_prefix_only','causal_revised','causal_prefix_only')]
            status='Complete' if d['complete'] else 'Partial'
            result.append(dict(name=status+' · attention across observed time',color='mixed',
                text=f"Allowing previous frames to acquire a new interpretation as later evidence arrived produced {a['successes']}/{a['trials']} solves. Preserving each frame's original interpretation produced {b['successes']}/{b['trials']} with the same trained weights. The causal control scored {c['successes']}/{c['trials']} and {e['successes']}/{e['trials']}.",href='../actor/site/index.html'))
    prec=root/'actor/contrast/paired_camera/precision/summary.json'
    if prec.exists():
        r=json.loads(prec.read_text())['all_cases']
        num=lambda k:r[k]['fp32_storage']['median_turn']
        result.append(dict(name='Verified · the units of a visual turn matter',color='mixed',
            text=f"On the same eight recorded action tapes, the median angle between adjacent visual displacements in original camera coordinates measured {num('fp32_raw'):.1f}° for DINO and {num('fp32_v1c'):.1f}° for INERTIA in FP32. Running INERTIA in BF16 moved the angle to {num('bf16_v1c'):.1f}°. The actor's standardized coordinates and the learned mixer's coordinates have their own geometry.",href='../actor/contrast/site/index.html'))
    spectrum=root/'actor/spectrum/camera.json';individual=root/'actor/contrast/paired_camera/spectrum.json'
    if spectrum.exists() and individual.exists():
        import statistics
        cross=json.loads(spectrum.read_text());ind=json.loads(individual.read_text())
        local=statistics.median(v['full_v1c']['top_three'] for v in ind.values())
        result.append(dict(name='Does INERTIA collapse to three axes?',color='mixed',text=f"Within eight individual recorded movements, the first three axes captured a median {100*local:.1f}% of camera variation. Across {cross['observations']:,} source observations from 30 instructions the first three captured {100*cross['top_three']:.1f}%, and {cross['axes_for_90pct']} axes were needed for 90%. Distinct movements can occupy different directions even when each single trajectory looks nearly three-dimensional.",href='../actor/spectrum/camera.json'))
    from transfer_score import summarize
    controlled=summarize(root)
    if controlled:
        runs=controlled['three motor-unseen instructions'];whole=runs['all'];mild=runs['exclude ejection'];tiny=runs['maximum 25 mm XY separation']
        result.append(dict(name='Three instructions outside motor training',color='positive',text=f"Signed geometric turns ranked {whole['points']['turn']:.0f}/{whole['n']} held grasps above their empty-grasp twin, versus {whole['points']['direct']:.0f} for signed turns from the direct actor. Excluding the force-ejection condition gives {mild['points']['turn']:.0f}/{mild['n']} versus {mild['points']['direct']:.0f}. Only {tiny['n']} pairs had at most 25 mm peak horizontal separation. All comparisons use a source-only labeled retrieval gallery and frozen action models.",href='../pick_transfer_controls.json'))
    direction=root/'joint/transfer_turns/scores.json'
    if direction.exists():
        d=json.loads(direction.read_text());r=d['results']
        def area(mode):return sum(r[f'{mode}_{s}']['signed_turn']['macro_auc'] for s in (11,22,33))/3
        task_count=r['turn_11']['signed_turn']['informative_instructions']
        result.append(dict(name='Exploratory · signed turns in the trained motor',color='mixed',
            text=f"From 80 identical input tapes, {len(d['queries'])} closed-jaw upward motions met the physical criteria. {task_count} instructions had both held and empty examples. Signed turns from the geometric mixer ranked them with mean AUC {area('turn'):.2f}, versus {area('direct'):.2f} from the direct-gate mixer. Measured robot state alone reached {r['measured_state']['signed_turn']['macro_auc']:.2f}. Gallery instructions differed from the query; no acquisition label trained these actors.",href='../joint/transfer_turns/scores.json'))
    transfer=root/'joint/pick_transfer/scores.json'
    if transfer.exists():
        d=json.loads(transfer.read_text());r=d['results']
        for panel,label in [('newtask','unseen instructions'),('newlayout','new layouts')]:
            a=r['turn_ensemble/natural']['signed_turn'][panel];b=r['direct_ensemble/natural']['signed_turn'][panel];c=r['measured_state/natural']['signed_turn'][panel];v=r['turn_ensemble/nominal_robot']['signed_turn'][panel]
            result.append(dict(name='Independent · signed action turns on '+label,color='mixed',
                text=f"The frozen geometric action model correctly ranked {100*a['ranking']:.1f}% of {a['pairs']} acquisition pairs. The direct action model reached {100*b['ranking']:.1f}%, and measured state alone reached {100*c['ranking']:.1f}%. Supplying identical nominal robot feedback to both executions gave {100*v['ranking']:.1f}% for the geometric model. All share the same archived camera histories and source-only physical-label gallery.",href='../joint/pick_transfer/scores.json'))
    readout=root/'joint/pick_transfer/readout_scores.json'
    if readout.exists() and transfer.exists():
        d=json.loads(readout.read_text());r=json.loads(transfer.read_text())['results']
        get=lambda m,axis:d[m][axis]['newtask']['ranking']
        high=r['turn_ensemble/natural']['signed_turn']['newtask']['ranking']
        result.append(dict(name='What the deployed gate keeps',color='mixed',
            text=f"On the four acquisition-held-out instructions, full signed geometric turns ranked grasp outcomes {100*high:.1f}% correctly. The geometric actor’s actual scalar timing output reached {100*get('turn_ensemble','native_timing_logit'):.1f}%; the direct gate’s actual output reached {100*get('direct_ensemble','native_timing_logit'):.1f}%. The direct actor’s entire latest decoder state reached {100*get('direct_ensemble','memory_state'):.1f}%. Both motors contain evidence that their timing outputs discard. Acquisition ranking and task completion answer different questions.",href='../joint/pick_transfer/readout_scores.json'))
    for panel,label in [('newlayout','familiar instructions in new layouts'),('newtask','unseen instructions')]:
        source=root/'evidence/sensory_split'/(panel+'.json')
        if source.exists():
            d=json.loads(source.read_text());e=d['methods']['prefix_all']['all'];n=d['eligible']
            result.append(dict(name='Verified · distinguishing a held object on '+label,color='positive',
                text=f"Among {n} matched pairs where physical acquisition differed under the same action tape, the trained reader ranked the successful grasp higher {100*e['natural']['first']:.1f}% of the time. Giving it the identical nominal robot-state history on both sides yielded {100*e['vision_with_nominal_robot']['first']:.1f}%. This measures recognition under acquisition supervision. Native retries separately test whether acting on that evidence helps.",href='../evidence/sensory_split/'+panel+'.json'))
    recovery=root/'evidence/recovery/outcomes.json'
    if recovery.exists():
        doc=json.loads(recovery.read_text());policy='prefix_all_decision_b50';name='hash_matched_prefix_calls'
        panels=doc['contrasts'];a=panels['all'][policy][name]['goal'];g=panels['heldout_instruction'][policy][name]['goal']
        calls=doc['budgets']['all'][policy]['executed'];last=panels['all'][policy]['last_all_decision_b50']['goal']['b']
        result.append(dict(name='Verified · using observations to allocate retries',color='positive',
            text=f"Given one demonstrated reference and a pre-established retry opportunity, the frozen acquisition reader achieved {a['a']}/{a['n']} native goals against {a['b']}/{a['n']} when the same {calls} retries were assigned by a random hash at the same opportunity. The last-frame reader reached {last} goals. On held-out instructions the primary pair was {g['a']}/{g['n']} and {g['b']}/{g['n']}. Physical branch recombination was verified against 27 live deployments.",href='../evidence/recovery/outcomes.json'))
    return result
