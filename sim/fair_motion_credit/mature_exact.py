"""Exact two-sided sign test for discordant task pairs, one fresh layout per instruction."""
from math import comb
import json

from protocol import ROOT,digest,record


def run(root=ROOT):
    d=root/'mature'
    summary=d/'summary.json'
    if not summary.is_file():return {}
    data=json.loads(summary.read_text());results={}
    for pair,v in data['contrasts'].items():
        results[pair]={}
        for group in ('all','familiar','long'):
            row=v[group]
            assert row['instructions']==row['n']
            gain,loss=row['paired_gains'],row['paired_losses']
            n=gain+loss
            p=min(1.,2*sum(comb(n,k)for k in range(min(gain,loss)+1))/2**n) if n else 1.
            results[pair][group]=dict(starts=row['n'],gained=gain,lost=loss,discordant=n,
                                        exact_two_sided_p=p)
    receipt=dict(source=digest(summary),unique_starting_layouts=1,results=results,
         method='Exact two-sided binomial sign test of equal preference among discordant paired instructions. One physical start per instruction. Measurements and policies are the previously registered native results. These descriptive tests are unadjusted for the number of reported comparisons.')
    record(d/'paired_exact.json',receipt)
    return results


if __name__=='__main__':
    run()
