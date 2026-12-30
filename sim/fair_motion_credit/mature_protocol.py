"""Freeze a higher-competence common motor and two imitation-trained observers before physical resets."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
from protocol import ROOT,SUITES,WAVES,digest,record

MATURE=ROOT/'mature'
OFFICIAL_LAYOUT=33
TAGS=('fixed10','warm_direct','warm_turn','true_direct','masked_direct','true_turn','masked_turn')


def register():
    out=MATURE;out.mkdir(exist_ok=True)
    models=ROOT.parent/'models'
    original={k:json.loads((models/f'{k}_11_9600.json').read_text()) for k in ('fixed','direct','turn')}
    for k,r in original.items():
        assert digest(models/f'{k}_11_9600.pt')==r['sha256'] and r['steps']==9600 and r['seed']==11
    layout_audit=out/'layout_selection.json'
    if not layout_audit.is_file():
        observed=Counter()
        for p in ROOT.parent.rglob('*.npz'):
            match=re.search(r'_i(\d\d)(?:_|\.|$)',p.name)
            if match:observed[int(match[1])]+=1
        excluded=set(observed)|{0,2,7,8,9,12,13,15,17,18,34,36,39,41,42,47}
        rule=lambda n:hashlib.sha256(f'fresh mature common motor/2026-12-30/{n}'.encode()).hexdigest()
        selected=min(set(range(50))-excluded,key=rule)
        assert selected==OFFICIAL_LAYOUT
        record(layout_audit,dict(selected=selected,prior_physical_ids=dict(observed),excluded=sorted(excluded),
             rule='Minimum SHA256(fresh mature common motor/2026-12-30/[layout integer]) among eligible official LIBERO layout IDs 0..49. Exclude named project reservations and all fair_motion NPZ recorded init basenames. Selection inspected file identifiers only. Fresh within this programme; older unrelated robotics datasets do not establish global novelty.'),True)
    cases=json.loads((ROOT/'onpolicy/source_cases.json').read_text())
    for c in cases:
        assigned='direct' if (SUITES.index(c['suite'])+c['task'])%2==0 else 'turn'
        c['capture_rate']=c['split']=='validation' and c['donor']==assigned
    assert len(cases)==180 and sum(r['capture_rate']for r in cases)==30
    (out/'source').mkdir(exist_ok=True)
    record(out/'source/source_cases.json',cases,True)
    targets=[]
    for wave,tasks in enumerate(WAVES,1):
        for task in tasks:
            for suite in SUITES:
                case=dict(id=f'{suite}_t{task:02d}_i{OFFICIAL_LAYOUT:02d}_nominal',suite=suite,task=task,init=OFFICIAL_LAYOUT,
                     exposure='heldout_long' if suite=='10' else 'familiar',dy=0.,disturbance='nominal')
                for tag in TAGS:targets.append(dict(wave=wave,tag=tag,model=tag,case=case,donor=None))
    assert len(targets)==280
    record(out/'target_roster.json',targets,True)
    spec=dict(parent={k:r['sha256']for k,r in original.items()},source_receipts={k:digest(models/f'{k}_11_9600.json')for k in original},
       layout=digest(layout_audit),source_roster=digest(out/'source/source_cases.json'),target_roster=digest(out/'target_roster.json'),
       native_motor='All arms, source and target, execute every action using the same mature fixed_11_9600 fixed-trained network, frozen throughout. It saw 1,183 demonstration episodes from 30 familiar LIBERO tasks; 9,600 updates with batch 16. The other two models are clock-only copies initialized from the matching mature jointly imitation-trained direct_11_9600 and turn_11_9600, with their original observation, temporal, plan, 96D path and raw scalar threshold from those published bytes. Edited observer weights never produce native actions. All observations and signs of preceding commands are real.',
       source_acquisition='Use exactly the previous balanced real on-policy admissions (see original registration), now from both mature warm observers operating the single mature common motor. 30 familiar instructions × layouts 17,36 for fit and 7 for validation ×2 donor origins =180 enrolled now/defer pairs, 360 native trajectories. Recheck all raw physical/camera/state/action prefixes. Keep all denominators; fit only a scene with exact reached pairs under both donors. Full real task goals only, no long-task source, additional data, original-terminal labels or intervention indicators in fitted clocks.',
       training='Separate true vs masked for each mode and fit-order seed 11,22,33. Each runs 240 updates in the exact same order: 12 samples drawn with replacement per donor per minibatch. Optimize -sigmoid(current_logit-original_warm_threshold)*(earlier_goal-deferred_goal) plus 0.04 Bernoulli KL to the frozen same-mode warm observer. The masked condition zeroes only that native advantage for all new samples. Identical optimizer, grad clip, raw-dual-image camera, history and full 96D clock/path trainability; common motor frozen. Confirm pure native gradient at both cameras and mixer and exact zero in the masked condition. Record layout7 validation at steps0,10,30,60,120,240 and its maximizing step, but the deployed checkpoint is always step60 regardless of validation. Native seed11 fixed in advance; other seeds are independent update orders sharing the same upstream warm observer. Original warm threshold and all model weights unchanged for warm controls.',
       budget='Free renewal at ages 3..20 with elapsed-age feature as in main study. Genuine60 and masked60 each calibrate a scalar threshold to the same fixed-ten query cost, independently per arm on exactly 30 native mature source layout-7 sensor tapes, one per instruction. Use the registered alternating donor and earlier branch, including whole tapes when an intervention was not reached. Exact 257-quantile grid, tie rule and held proposal handling reused. Archive all source and target paid plans, applied controls, actual intervals and costs per 100 ticks, plus instruction-paired and equal expected-call sensitivity. The two original unmodified warm policies keep their original thresholds; the masked conditions also test recalibration alone.',
       target='Fixed seven treatments x all40 task identities on official fresh layout33, one init each, four suites. Driver interleaves all treatments per case in predetermined waves 0/4,1/5,2/6,3/7,8/9. 280 physical test episodes after freezing both source-only training and thresholds. Report all40, familiar30, previously excluded long10 and real named held lifts, compare genuine60 vs matched masked60 within each mode, against unmodified warm and regular fixed10; also true signed vs true direct. Paired instruction bootstrap with all cases retained; report start and complete predecision fingerprints, every native action and plan. No target selection. At 17:30 UTC hard physical cutoff, report only completed balanced prospective waves and exact uncompleted enrollment.',
       source_protocol=digest(ROOT/'onpolicy/registration.json'),scientific_scope='Secondary study selected after observing the middle policy and mature fixed motor competency difference, with new training/validation returns and a separately unseen test layout. No counts retrained or added from the primary, no cross-study pooling.')
    record(out/'registration.json',spec,True)
    record(out/'source/registration.json',dict(study=digest(out/'registration.json'),source=digest(out/'source/source_cases.json')),True)
    print(out/'registration.json',digest(out/'registration.json'))


if __name__=='__main__':
    register()
