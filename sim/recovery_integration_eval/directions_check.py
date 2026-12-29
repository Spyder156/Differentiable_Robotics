"""Reconstruct new all-direction readout choices from actual, already verified terminal outcomes."""
from argparse import ArgumentParser
from pathlib import Path
from common import read,save,digest


def run(root):
    folder=root/'curvature';native=read(root/'analysis/native_test_cases.json');case={r['id']:r for r in native}
    foundation={r['id']:r for r in read(root/'foundation/summary.json')['rows']}
    option=read(root/'analysis/intent_check.json')['records'];names={'carry':'carry','early':'early_active','late':'late_active'}
    reported={**read(folder/'reference_summary.json'),**read(folder/'option_summary.json')};output={}
    for test,table in reported.items():
        motor=test.split('_to_')[-1];seen=set();f={k:0 for k in ('energy','context_turn','context_direct')}
        for r in table['rows']:
            i=r['id'];assert i not in seen and i in case;seen.add(i)
            for m in f:
                action=r['choices'][m]
                if motor=='option':out=option[i][names[action]]['solved']
                elif motor=='act':out=case[i]['arms']['carry' if action=='carry' else action+'_retry']['success']
                elif motor=='pi':out=foundation[i]['goals']['carry10' if action=='carry' else action+'_retry10']
                else:raise ValueError(motor)
                assert r['goals'][m]==out
                f[m]+=out
        assert len(seen)==90 and all(v==table['panels']['all']['goals'][m] for m,v in f.items())
        output[test]=f
    save(root/'analysis/full_turn_check.json',dict(decision_lock=digest(folder/'decision_lock.json'),cases_per_contrast=len(case),counts=output))
    print(output)


if __name__=='__main__':
    p=ArgumentParser();p.add_argument('root',type=Path);run(p.parse_args().root)
