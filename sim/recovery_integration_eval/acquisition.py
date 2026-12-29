"""Describe all fresh qualitative outcome disagreements using named physical measurements."""
from argparse import ArgumentParser
from collections import Counter
from pathlib import Path
from common import read,save,digest,paired


def describe(root):
    file=root/'analysis/native_test_cases.json';rows=read(file);out={}
    for arm in ('early_retry','late_retry','early_refresh','late_refresh'):
        phase=arm.split('_')[0];act=rows[0]['arms'][arm]
        groups={'all':rows}
        for s in range(4):groups['common_stage_'+str(s)]=[r for r in rows if r['decision_stage'][phase]==s]
        result={}
        for label,cohort in groups.items():
            if not cohort:continue
            cells={}
            for relation in ('rescued','spoiled','both_solved','neither_solved'):
                flags={'rescued':(True,False),'spoiled':(False,True),'both_solved':(True,True),'neither_solved':(False,False)}[relation]
                pool=[r for r in cohort if (r['arms'][arm]['success'],r['arms']['carry']['success'])==flags]
                cells[relation]=dict(n=len(pool),ids=[r['id'] for r in pool],
                    carry_best_stage=dict(Counter(r['arms']['carry']['best_stage'] for r in pool)),
                    alternative_best_stage=dict(Counter(r['arms'][arm]['best_stage'] for r in pool)),
                    common_before_intervention=dict(Counter(r['decision_stage'][phase] for r in pool)),
                    carry_lift_and_alt_no_lift=sum(r['arms']['carry']['best_stage']==3 and r['arms'][arm]['best_stage']<3 for r in pool),
                    alt_lift_and_carry_no_lift=sum(r['arms']['carry']['best_stage']<3 and r['arms'][arm]['best_stage']==3 for r in pool),
                    by_task=dict(Counter(r['task'] for r in pool)))
            result[label]=dict(outcomes=cells,paired=paired([r['arms'][arm]['success'] for r in cohort],[r['arms']['carry']['success'] for r in cohort],[r['task'] for r in cohort]))
        out[arm]=result
    save(root/'analysis/acquisition_test.json',dict(source=digest(file),contrasts=out,
        stage_key=['no named target contact','contact','bilateral grasp','simultaneous bilateral grasp + 25 mm elevation']))
    for k in ('early_retry','late_retry'):
        cells=out[k]['all']['outcomes']
        print(k,[(t,cells[t]['n'],cells[t]['carry_best_stage'],cells[t]['alternative_best_stage'],cells[t]['common_before_intervention']) for t in ('rescued','spoiled')])


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('root',type=Path);describe(p.parse_args().root)
