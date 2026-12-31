"""Grade the separately sealed single-event policy against each genuine branch endpoint."""
import json
import time
import argparse
import numpy as np
from register import ROOT,FORK,seal,sha


def score():
    final=FORK/'test/release'
    paid=json.loads((final/'verified.json').read_text());assert sha(final/'cases.json')==paid['files']['cases.json']
    lock=json.loads((ROOT/'heldout_fork_choice_lock.json').read_text())
    assert sha(ROOT/'heldout_fork_choices.json')==lock['choices_sha256']
    pred={r['id']:r['choices']for r in json.loads((ROOT/'heldout_fork_choices.json').read_text())}
    for suffix in ('individual','final480'):
        extra=ROOT/f'heldout_fork_choices_{suffix}.json'
        assert json.loads((ROOT/f'heldout_fork_choice_lock_{suffix}.json').read_text())['choices_sha256']==sha(extra)
        for record in json.loads(extra.read_text()):
            pred[record['id']].update({suffix+'/'+k:v for k,v in record['choices'].items()})
    r=json.loads((final/'cases.json').read_text());cols=[paid['arms'].index(k)for k in ('normal','slow','hold')]
    methods=['normal','slow','hold','oracle',*next(iter(pred.values())).keys()]
    table={}
    for strict in (False,True):
        b=[q for q in r if (q['strict'] or not strict)]
        goals=np.asarray([q['goals']for q in b])[:,cols];groups=np.asarray([q['suite']+'_'+str(q['task'])for q in b])
        out={}
        for kind in methods:
            if kind=='oracle':c=goals.argmax(1)
            elif kind in ('normal','slow','hold'):c=np.full(len(b),('normal','slow','hold').index(kind))
            else:
                for q in b:
                    if q['fork']>=0:assert q['id'] in pred
                c=[pred[q['id']][kind]if q['fork']>=0 else 0 for q in b]
            c=np.asarray(c);selected=goals[np.arange(len(goals)),c];diff=selected-goals[:,0]
            unit=np.asarray([np.mean(diff[groups==g])for g in sorted(set(groups))])
            rng=np.random.default_rng(177);ci=np.quantile(rng.choice(unit,(10000,len(unit))).mean(1),[.025,.975])
            informative=np.ptp(goals,axis=1)>0;best=goals.max(1)
            recoverable=(goals[:,0]==0)&(best==1)
            vulnerable=(goals[:,0]==1)&(goals.min(1)==0)
            out[kind]=dict(goal=int(selected.sum()),N=len(selected),gains=int((diff>0).sum()),losses=int((diff<0).sum()),
                       informative_N=int(informative.sum()),selected_best_informative=int(np.sum((selected==best)&informative)),
                       achievable_gain_starts=int(recoverable.sum()),used_achievable_gains=int(np.sum(selected[recoverable])),
                       vulnerable_starts=int(vulnerable.sum()),kept_vulnerable_successes=int(np.sum(selected[vulnerable])),
                       per_branch_oracle_regret=int((best-selected).sum()),
                       macro_delta=float(unit.mean()),ci=ci.tolist(),pace_counts=np.bincount(c,minlength=3).tolist())
        table['strict'if strict else'all']=dict(results=out,informative=int(np.ptp(goals,axis=1).sum()),groups=len(set(groups)))
    seal(ROOT/'heldout_single_event.json',dict(release=sha(final/'verified.json'),choice_lock=sha(ROOT/'heldout_fork_choice_lock.json'),
         scope='Previously sealed one-opportunity choices at layouts21/43, never reached falls back to normal. Strict excludes nonmatching or unreached intervention prefix. Physical whole-episode scores at layouts38/46 are separate.',
         data=table))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--wait',action='store_true');a=p.parse_args()
    if a.wait:
        while not all(p.is_file()for p in (ROOT/'heldout_fork_choice_lock.json',FORK/'test/release/verified.json')):time.sleep(18)
    score()
