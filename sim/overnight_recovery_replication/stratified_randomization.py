"""Exact finite-sample reference under source-blind, condition-matched retry allocations."""
import json,sys
from collections import Counter,defaultdict
from fractions import Fraction
from pathlib import Path

def run(root):
    rows=[json.loads(s) for s in (root/'cases.jsonl').read_text().splitlines()]
    decide=json.loads((root/'choices.json').read_text());goals=json.loads((root/'native_goals.json').read_text());summary={}
    for scope,cases in [('all',rows),('calibration_instructions',[r for r in rows if not r['heldout']]),('heldout_instructions',[r for r in rows if r['heldout']])]:
        cells=defaultdict(list)
        for r in cases:cells[r['task_name'],r['mode']].append(r['id'])
        scope_out={};assert all(len(x)==2 for x in cells.values())
        for arm in decide[rows[0]['id']]:
            pmf=Counter({0:1});single=0;location_matters=0;actual=0
            for ids in cells.values():
                a,b=ids;sel=[decide[k][arm]['retry'] for k in ids];k=sum(sel)
                outcome=lambda id,s:goals[id]['decision' if s else 'carry']
                actual+=sum(outcome(id,s) for id,s in zip(ids,sel))
                if k==1:
                    single+=1;choices=[outcome(a,True)+outcome(b,False),outcome(a,False)+outcome(b,True)]
                    location_matters+=int(choices[0]!=choices[1])
                else:choices=[outcome(a,bool(k))+outcome(b,bool(k))]
                nxt=Counter()
                for old,weight in pmf.items():
                    for v in choices:nxt[old+v]+=weight
                pmf=nxt
            n=sum(pmf.values());mean=Fraction(sum(k*v for k,v in pmf.items()),n);upper=Fraction(sum(v for k,v in pmf.items() if k>=actual),n)
            close=lambda p:next(k for k in sorted(pmf) if Fraction(sum(v for i,v in pmf.items() if i<=k),n)>=p)
            scope_out[arm]=dict(n=len(cases),actual_goals=actual,expected_random_goals=float(mean),matched_layout_gain=float(actual-mean),
              two_layout_cells=len(cells),one_retry_cells=single,cells_whose_swap_changes_native_goals=location_matters,number_of_tied_budget_assignments=str(n),
              random_goals_95_range=[close(Fraction(25,1000)),close(Fraction(975,1000))],exact_probability_random_goals_at_least_observed=float(upper),assignment_counts={str(k):str(pmf[k]) for k in sorted(pmf)})
        summary[scope]=scope_out
    s=dict(scope='Secondary exact randomization reference on measured native branch futures. For every instruction × intervention cell fix this trained actor’s actual number of recovery calls (0,1,2). Only when it made exactly one call, uniformly change which official layout receives it. Compute the entire native-goal count distribution by convolution, including ties. This conditional comparison does not test all sources of task/perturbation selection or make an interchangeable-layout causal assumption beyond the explicitly defined randomized allocation baseline. No multiple-comparison adjustment.',groups=summary)
    p=root/'exact_matched_random.json';tmp=p.with_suffix('.part');tmp.write_text(json.dumps(s,indent=2)+'\n');tmp.replace(p)
if __name__=='__main__':run(Path(sys.argv[1]))
