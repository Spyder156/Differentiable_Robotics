"""Run the already registered intact cohort in task-balanced batches on the shared machine."""
import argparse
import supplement


def main(a):
    kind=a.study;original=supplement.plans
    def select(_,spec,cover):
        for mode,batch in original('intact',spec,cover):
            chosen=[]
            for group,tag,clock,case in batch:
                if kind=='intact_core':include='qualification/' in group or ('final/' in group and case['task']in(0,4))
                elif kind=='intact_stress':include='stress/'in group
                else:include='final/'in group and case['task']==int(kind.rsplit('_',1)[1])
                if include:chosen.append((group,tag,clock,case))
            if chosen:yield mode,chosen
    supplement.plans=select;a.study='intact';supplement.run(a)

if __name__=='__main__':
    from pathlib import Path
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path);p.add_argument('--study');p.add_argument('--name');
    for k in ('width','port','until'):p.add_argument('--'+k,type=int,required=True)
    main(p.parse_args())
