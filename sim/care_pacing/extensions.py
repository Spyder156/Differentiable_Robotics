"""Predeclared dose and policy-iteration studies. Files are separate from the main factorial."""
from register import ROOT,FORK,SCENES,FAMILIAR,seal,sha,SEEDS
import hashlib
from pathlib import Path

EXT=ROOT/'extensions'
OFF_SUPPORT=[(s,t)for t in range(6)for s in FAMILIAR]


def cohort(name):
    if name=='donor': pairs=[(s,t,i)for i in (38,46)for s,t in SCENES]
    elif name=='on_source':pairs=[(s,t,i)for i in (8,16,32)for s,t in OFF_SUPPORT]
    elif name=='on_validation':pairs=[(s,t,12)for s,t in OFF_SUPPORT]
    else:pairs=[(s,t,i)for i in (11,41)for s,t in SCENES]
    rows=[]
    for s,t,i in pairs:
        key=f'{s}_t{t:02d}_i{i:02d}'
        salt=hashlib.sha256(('pace|'+key).encode()).digest()
        rows.append(dict(id=key,task=t,layout=i,suite=s,ordinal=3+salt[0]%7))
    return rows


def schedules(name):
    if name=='donor':return ['donated']
    if name in ('on_source','on_validation'):return ['normal','slow','hold']
    return ['original','nominal_refit','coverage_refit']


def register_ext():
    seal(EXT/'protocol.json',dict(primary=sha(ROOT/'protocol.json'),fits='Source-only. Freeze these definitions before target dispositions. All weights and calendar are shared canonical fixed9600 plus fixed10.',
        studies={s:dict(rows=cohort(s),arms=schedules(s))for s in ('donor','on_source','on_validation','on_test')},
        donor='Copy ordinal sequence of actual normal/half/hold choices produced by weighted11 on the OTHER enrolled layout of the same task (38↔46), in fixed10. Cycle the complete observed donor sequence if exhausted. Donor contains only per-offer rate category, no goals/photos/commands/current trial identity beyond supplied task-matched donor routing. Same offer timing and query count per fixed horizon. Measure realized dose differences at variable terminal horizons.',
        offpolicy='At the first offer invoke a hash-random non-normal action. On later pre-fork offers use the frozen weighted11 except a 1/3 deterministic independent exploration chance. At the pre-enrolled 4th..10th offer (zero-based 3..9), fork normal/slow/hold in physically independent exact reruns. After the single queried action, all three follow the same frozen weighted11 policy, evaluating its actual downstream return. Exclude nonreached/unequal prefixes from training and report full enrollment. No reward at inference.',
        iteration='Same three-speed head and inputs. Nominal-refit vs mixed nominal+new physical exposure: same seed11, AdamW .001, 480 updates, 32 samples each, matched uniform quantiles + 1+4×return-range consequence weights within strata. The even 16 draws use nominal source in both. The odd 16 draw from a second nominal pool or the new native states. Select step/price with identical thresholds on new source-validation layouts12 only. Independent native deployment on all 40 tasks×11/41, true signed returns plus original previously frozen weighted11 control. Fit and compare both regardless of validation result. Both fresh layouts pertain to this pacing study; no claim globally new to LIBERO.',
        provenance='Layouts 11/41 excluded from all pace-head fitting, registered source callbacks, first-stage calibration/validation and first-stage target choices in this campaign. Original pretrained camera/actor may have seen other demonstrations. No per-task exceptions.'))


if __name__=='__main__':register_ext()
