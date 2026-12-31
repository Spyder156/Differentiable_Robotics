"""Two new physical layouts with a frozen stock, nominal-refit and coverage-refit motor."""
from extensions import EXT,cohort
from register import ROOT,SCENES,seal,sha

QROOT=ROOT/'confirmation'

def roster(stage):
    if stage=='stock':return cohort('on_test')
    return [dict(id=f'{s}_t{t:02d}_i{i:02d}',suite=s,task=t,layout=i)for i in (28,45)for s,t in SCENES]


def conditions(stage):
    return ['stock']if stage=='stock'else ['stock','nominal','coverage']


def register_queue():
    seal(QROOT/'protocol.json',dict(studies={s:dict(roster=roster(s),arms=conditions(s))for s in ('stock','repeat')},
        posthoc_stock='The stock-normal comparison on 11/41 was requested after 51/80 coverage,45/80 nominal and47/80 original had been reported. Cases and outcomes of all these earlier arms are retained. Historical mature fixed11 native directories contain no matching 9600-update fixed10 trajectories on layouts11 or41. A true new stock rollout is required.',
        confirmation='Both new 28/45 layouts are registered before their first pacing-study evaluation. They are excluded from the complete 4/14/27/26 first rate fit; 21/43 single-event tests; 38/46 primary and donor; 8/16/32/12 rate continuation; 11/41 first full policy iteration; first motor parity18 and native calibration37. Previous unrelated simulator studies or frozen representation training may have used these layout numbers. All40 tasks, two distinct physical starts/task, all arms share unchanged dual-view ACT, language and normal 10-control planning. No optimization, threshold choice or new data enters the previously sealed heads.',
        motor=sha(ROOT/'actuator/fixed_motor.pt'),rate_weights=sha(EXT/'second.pt'),rate_lock=sha(EXT/'second_lock.json'),
        success='Official simulation goal at actual termination, per-start paired analysis, 10k bootstrap over the 40 task IDs. Named target bilateral lift, number of charged calls and controls, per100, reset and prefix equality, all disagreements. Primary confirmation is coverage minus nominal, separate coverage vs stock and nominal vs stock. Report 11/41 and28/45 separately.'))

if __name__=='__main__':register_queue()
