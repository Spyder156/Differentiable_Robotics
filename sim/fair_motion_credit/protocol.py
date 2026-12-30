"""Freeze physical return supervision, allocation and held-out cohorts."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

ROOT = Path('/media/raghav/HardDrive1/ActionTokenisation/fair_motion/credit')
SUITES = ('spatial','object','goal','10')
STRATA = ('uniform','disagreement','pulse')
WAVES = ((0,4),(1,5),(2,6),(3,7),(8,9))


def digest(path):
    with Path(path).open('rb') as file:
        return hashlib.file_digest(file,'sha256').hexdigest()


def record(path, value, immutable=False):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if immutable and path.is_file():
        assert json.loads(path.read_text())==value, path
        return
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def case(suite,task,layout,stratum,split,wave):
    group=f'{suite}_t{task:02d}_i{layout:02d}'
    # Sharing the nominal origin makes clean and pulsed disagreement comparisons meaningful.
    common=hashlib.sha256(('native-local-return-v2/'+group).encode()).digest()
    origin=10*(2+common[0]%11)
    return dict(id=group+'_'+stratum,scene=group,suite=suite,task=task,layout=layout,
                training_exposure='heldout_long' if suite=='10' else 'familiar',
                stratum=stratum,split=split,wave=wave,origin=origin,
                legal_age=3+common[1]%15,defer=2+(common[2]%3)*2,
                first_age=3+common[3]%6,fallback_age=13+common[4]%5,
                pulse_axis=int(common[5]%2),pulse_sign=1 if common[6]%2 else -1)


def create(root):
    phases={}
    for phase in ('source','heldout'):
        rows=[]
        for wave,tasks in enumerate(WAVES,1):
            for task in tasks:
                for layout in ((17,7,36) if phase=='source' else (18,34)):
                    for suite in (SUITES[:3] if phase=='source' else SUITES):
                        for stratum in STRATA:
                            split='fit' if layout in (17,36) else 'validation' if layout==7 else 'test'
                            rows.append(case(suite,task,layout,stratum,split,wave))
        phases[phase]=rows
    assert len(phases['source'])==270 and len(phases['heldout'])==240
    assert not ({r['scene'] for r in phases['source']}&{r['scene'] for r in phases['heldout']})
    specs={
        'actor':'One fixed-cadence middle-exposure seed11 pixel actor trained on the same offline demos as both learned clocks, sealed before any native fork measurement. Both branches and all readouts use this common motor. No reference recovery skill or privileged motor.',
        'observation':'Causal exterior RGB and wrist RGB; previous physically applied controls; measured q; instruction. Keep previous 12 measurements, repeating first measurement only before t=11. No future images, branch/reward, true predicates, scenario, or identifiers enter the readout.',
        'prefix':'Create two fresh native environments. Same nominal fixed10 motor and held plan, same commands, source candidate origin and target symptoms; compare all native solver/dual camera/q/actual command fingerprints through the fork. Nominal scene state is reached first. Capture the actually unexecuted 20x7 plan and selected age.',
        'opportunities':'At a preassigned multiple-of-ten origin, hold the newly issued 20-action plan. Uniform candidate ages are 3..17. Disagreement stratum: beginning at preassigned age 3..8, privately query a shadow forecast on the real current history. Elect the first age where the mean absolute difference of corresponding first three native six-dimensional arm commands plus 0.25 times the fraction of different jaw signs is >=0.16. Use age13..17 fallback if absent. Source-only shadows are timed/countable and never control the deployed policy. Exact same candidate for both clocks. No human phase labels.',
        'disturbance':'Pulse stratum uses the disagreement rule with a documented perturbation: add a fixed signed 0.28 native command amplitude to one horizontal arm axis for the four actual controls immediately before origin. Clip to [-1,1], feed the applied action back. All other applied commands use the issued proposal. Both twins get the exact same pulse.',
        'intervention':'The earlier branch pays for one new plan now. The deferred branch continues the current ordered commands and pays at age min(20, chosen_age + 2/4/6). Both next pay together ten steps after the later branch query and then run the original fixed10 reference policy until true goal or native timeout. No periodic twenty-control blocks. The number of special query opportunities is one for both. Any differences in whole-rollout paid calls due to early stopping are reported.',
        'supervision':'Primary true native binary complete goal using paired difference. Secondary separately labeled time-to-success return goal*(1-0.25*physical_controls/native_horizon); a tie on failures contributes zero and a tie on success can discriminate speed. No surrogate replaces the binary primary. Inaccessible fork cases and any physical mismatches remain in denominators, with strict causal subsets identified. Record end-only official clause counts as descriptive diagnostics.',
        'sampling':'Source 30 familiar tasks, layouts17/36 fit and layout7 selection; 90 scene groups, three enrolled opportunities apiece, 270 pairs. Target all 40 instructions including ten wholly omitted long instructions, layouts18/34, three strata each. Pair outcomes within scene. Report cluster uncertainty by instruction and seed variation separately. Source can stop only at a complete uniform task-balanced wave count for deadline, never by favorable results.',
        'learning':'Fit three orders of identical source minibatches seeds11/22/33 per architecture. Compare head-only direct/turn and all clock-side observation-encoder, history-mixer and path/predictor joint direct/turn. Issued motor remains identical and detached on the attribution arm. Allow a separately tagged unified shared-encoder actuator only with label-free parent-plan distillation and native free validation. Primary uses exact -delta*sigmoid(logit), plus a common weak stabilizer to initial logits; fit-only center; select repeated updates on validation expected return. Report whether selected step0 and genuine gradient norms without substitution. Full phase-free deployed policy (min3/max20), threshold chosen from source validation to match fixed10 observed plan rate; compare constant and renewal schedules separately. Do not select on test outcomes.',
        'test_release':'Seal source sets, checkpoints, validation-selected settings, then score observed test histories and save their SHA before releasing physically measured target branch outcomes. Full free-running tests use the same locked motor and identical final starts, handled separately with the simulator team. Single-fork test is distinct from repeated control.',
        'sources':len(phases['source']),'test':len(phases['heldout'])}
    record(root/'protocol.json',specs,True)
    for k,v in phases.items():record(root/(k+'_cases.json'),v,True)
    lock=root/'protocol_lock.json'
    if not lock.exists():
        record(lock,dict(issued=datetime.now(timezone.utc).isoformat(),files={p.name:digest(p) for p in (root/'protocol.json',root/'source_cases.json',root/'heldout_cases.json')}),True)
    print(lock.read_text())

if __name__=='__main__':
    p=ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);create(p.parse_args().root)
