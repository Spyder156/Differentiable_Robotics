"""Prospective tests of the queue representation used for geometric replanning."""
from extensions import cohort
from register import ROOT, seal, sha

QROOT=ROOT/'queue_correction'

def roster(stage):
    if stage=='shadow':
        return [r for r in cohort('donor') if r['task']==0]
    name={'train':'on_source','validation':'on_validation','test':'on_test'}[stage]
    return cohort(name)


def conditions(stage):
    if stage=='shadow':return ['wall_original']
    if stage in ('train','validation'):return ['normal','slow','hold']
    return ['wall_original','queue_original','queue_normal','queue_fixedfit','queue_geomfit']


def register_queue():
    seal(QROOT/'protocol.json',dict(core=sha(ROOT/'protocol.json'),weights=sha(ROOT/'heads.pt'),observer=sha(ROOT/'weights_lock.json'),
        roster={s:dict(cases=roster(s),arms=conditions(s))for s in ('shadow','train','validation','test')},
        timing='Addendum following complete seed11 first-cohort outcomes; no independent 11/41 outcomes were acquired when registered. Full task and layout enrollment matches previous independent fixed10 study. Main benchmark remains separately frozen.',
        queue='At each causal sensor time (current query, minus2 and minus4 bounded at prior launch), use own recorded previous applied gripper, held proposal, attained fractional phase and already committed pulse remainder. Integrate remaining native OSC increments in execution order including gripper signs. Mask slots before floor(phase); exactly 20 absolute decoder slots, truncated at capacity when a hold inserts extra commands. Never add hidden state, future sensor or new planner call. Use phase in queue embedding; retain exact wall-time renewal prior. Identity on unchanged plan. Shadow scores never trigger; charge only motor queries. At most one rate decision per plan; offer comes before any slowing of that plan.',
        budget='One launch at each block start and one at first positive unforced margin, phases 5..14 or forced at15, two/20 complete controls in all conditions. Actual call and terminal rates reported.',
        source='Use the same source physical layouts 8/16/32 and validation12 and predetermined exploration/fork ordinals as fixed10 policy iteration. In geometric branch data both the prefix and continuation use the actual-queue clock, frozen weighted rate head, plus the preregistered exploration. Strict same-physics/image/command/queue prefix required. All three observed terminal rewards used including ties.',
        fit='Two continuations, same starting seed11 weighted head, source scaler, AdamW 480 steps x32, common step and price rule. Both draw 16 from nominal labels; remaining16 are fixed10-fork returns or geometric-queue-fork returns from exactly the same source scene ID pool; both validated on common geometric source-validation set. Report strict-common source scene pool.',
        estimates='Wall+original vs actual-queue+original isolates clock encoding. Same actual-queue clock: previously trained rate vs no pacing; geometric-fork fit vs fixed10-fork fit isolates source distribution. Per-task paired uncertainty, all changed trials, actual query/pulse/endpoint counts; same-input shadow crossing flips before forced deadline. All official goals released when full cohorts archived.'))

if __name__=='__main__':register_queue()
