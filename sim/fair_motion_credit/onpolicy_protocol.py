"""Lock source-only learning on states reached by both free-running return clocks."""
import json
import hashlib
from pathlib import Path
from protocol import ROOT,SUITES,WAVES,digest,record


def lock():
    out=ROOT/'onpolicy';out.mkdir(exist_ok=True)
    cases=[]
    conditions=('near_threshold','own_refresh','policy_disagreement')
    for wave,tasks in enumerate(WAVES,1):
        for task in tasks:
            for s,suite in enumerate(SUITES[:3]):
                for j,layout in enumerate((17,36,7)):
                    scene=f'{suite}_t{task:02d}_i{layout:02d}'
                    bits=hashlib.sha256(('on-policy credit allocation/'+scene).encode()).digest()
                    part=conditions[(task+s+j)%3]
                    for donor in ('direct','turn'):
                        cases.append(dict(id=scene+'_'+donor,scene=scene,suite=suite,task=task,layout=layout,wave=wave,
                            split='validation' if layout==7 else 'fit',stratum=part,donor=donor,
                            seek_from=15+bits[0]%46,fallback_after=44+(bits[1]%3)*8,defer=2+(bits[2]%3)*2))
    assert len(cases)==180 and all(sum(r['donor']==d and r['stratum']==k for r in cases)==30 for d in ('direct','turn') for k in conditions)
    spec=dict(
        issued_motor='All student and collecting donors use the same fixed_11_2400 native action motor. Collecting clocks are original stage-one joint_binary_direct_11 and joint_binary_turn_11, selected from original 17/36/7 paired branches, no access to final evaluation. Use the source calibrated threshold and uninterrupted free min3/max20 control before the fork. No forced macroblocks, expert phases, target labels or native contacts.',
        access='Use only 30 familiar instructions and layouts17/36 fit, 7 validation. Enroll one candidate start under each donor on all 90 scenes. Both donor groups use the same start, instruction, age rules and ten enrolled cases per condition across each suitelike allocation. Whole source evaluation on 18/34 and final confirmation on 13/47 are separate. The latter remain reserved until separately frozen with root.',
        candidate='At ages3..17 beginning from the preassigned physical control, seek one of: absolute distance to the donor threshold <=0.60 (near_threshold); own source threshold crossed (own_refresh); two source clocks disagree on refreshing the actual SAME held proposal using their own observed image and temporal encodings (policy_disagreement). Before the intervention act exactly as the collecting donor. If no qualifying candidate by the registered deadline use the first later eligible age. If the robot finishes sooner count it as not reached and keep the end outcome.',
        intervention='Early renews at selected time; delayed keeps held plan for 2/4/6 controls capped by age20. Both suppress all other calls until three controls after the deferred query. They then resume exactly the same donor rule, with observations and current held plan from their own continuing trajectory. Each has exactly one special opportunity. Whole-episode calls can now differ because of downstream closed-loop behavior. Measure all paid queries and actual commands. Neither fork sees hidden success or object state.',
        source='Keep identical initial physics and both camera histories, measured robot state, applied command history and active plan at the fork. Both training modes use the same union, with only fully matched reached branches. For the on-policy subset require both donors to contribute eligible forks from each included scene to balance donor frequencies. Keep all 180 pairs and report unpaired, inaccessible and sensor-discrepant counts as separate denominators.',
        fit='Seed11 first. For each direct/turn mode initialize from its original selected joint_binary observation/clock weights. Freeze the same original motor. Uniform 50:50 minibatches of 12 original fit examples and 12 paired donor-balanced on-policy examples, same sampled row indices across edge and treatment. For new examples teach actual binary whole-goal early-minus-later utility or set only that term to zero in the matched control. Both controls receive true old advantages on the same old examples and KL .04 from the relevant initialization on all examples. No new centering. AdamW/no decay and group LRs, gradient clipping, grid 0,10,30,60,120,240 as original. Select maximal expected return on new doubly supported layout7 forks, ties fewer updates. Probability uses logit minus original source deployment threshold; restart actual training around each source-selected native renewal threshold. If zero diverse pairs, retain step0 and report. Native rate calibrated again on the identical original 30 layout7 tapes, never target goal. After selection show original and new source coverage/gradient separately.',
        test='Prospective confirmation on reserved original 13/47 only after separate frozen manifest with root. Prespecify deterministic task-balanced waves including withheld ten long tasks, no postoutcome selection. Main free panel continues on 18/34 independently; matching models trained with and without on-policy terminal credit uses same motor, fresh starts, exposure and query budget rules.')
    record(out/'protocol.json',spec,True);record(out/'source_cases.json',cases,True)
    record(out/'registration.json',dict(spec=digest(out/'protocol.json'),cases=digest(out/'source_cases.json'),n=180,
        original_protocol=digest(ROOT/'protocol_lock.json')),True)
    return out
if __name__=='__main__':print(lock())
