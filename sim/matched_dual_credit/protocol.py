"""Freeze the actual-action timing instrument before receiving any source returns."""
import argparse
import hashlib
import json
from datetime import datetime,timezone
from pathlib import Path


def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def write(path,value,immutable=False):
    p=Path(path);p.parent.mkdir(exist_ok=True,parents=True)
    if immutable and p.exists():
        assert json.loads(p.read_text())==value,p
        return
    tmp=p.with_name(p.name+'.part');tmp.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n');tmp.replace(p)


def roster():
    rows=[]
    for wave,indices in enumerate(((0,4),(1,5),(2,6),(3,7),(8,9)),1):
        for init,split in [(17,'fit'),(7,'validation'),(36,'fit')]:
            for j in indices:
                for suite in ('spatial','object','goal'):
                    key=f'{suite}_t{j:02d}_i{init:02d}'
                    n=int.from_bytes(hashlib.sha256(('matched-dual-fork-v1/'+key).encode()).digest()[:8],'big')
                    rows.append(dict(id=key,suite=suite,task=j,init=init,split=split,wave=wave,
                                     fallback_tick=(3+n%3)*20,fallback_age=5+(n//3)%10))
    return rows


def seal(root):
    rows=roster();assert len(rows)==90 and len({r['id'] for r in rows})==90
    spec=dict(name='Single native movement-timing intervention on the deployed compact dual-camera ACT',
        actor='New fixed, seed11 parent. The direct and turn clock paths receive identical source histories and returns with all sensor encoding and motor weights frozen. These weights are independent of the separately fitted primary imitation actors.',
        resolution='Real LIBERO control. At a block start at or beyond control 20, inspect its fresh 20-command ACT proposal. Use the first block predicting a change in jaw sign between positions 1 and 14 and use its first transition, clipped to age 5..14. Otherwise use a preregistered case-specific block 60,80 or100 and age5..14. These source opportunities are sampled near an observable predicted event; the test clocks can call throughout ages5..15.',
        interventions='The two copies have the same fixed-ten preceding history. Inside the selected block, replace the mandatory second launch at chosen age vs at age15. Both resume fixed10 at the following block. Each completed 20-control block uses exactly two paid motor queries, including the intervention block. Early endings and resulting total model calls are recorded. At age15 the observed reward difference would be zero by construction, so no labels are synthesized there.',
        objective='Register a single optional-early choice by its true full-task utility: -(goal_now-goal_wait)*sigmoid(logit). Source ties receive zero outcome gradient. Keep the per-case calibration binary returns for both fully executed alternatives. This is one-step policy improvement against fixed future timing. Repeated decisions in the deployed clock are evaluated separately.',
        fit='For each mode, duplicate the exact fixed-actor tensor values. Train only plan/path/direction/offset. Center initial logits on fit-split histories. Full-batch AdamW, lr 0.0005, weight_decay 0, update candidates 0/10/30/60/100, KL to the initial Bernoulli distribution with coefficient 0.03. Choose maximum held-layout expected native goal, breaking ties at the earliest update. No threshold tuning: request at logit>0, forced age15. Report fit/validation return support, prediction changes, native goal rate vs both constants, stage agreement, and conservation of every motor tensor.',
        order='Source 17,36 for fit and 7 for validation. Each full six-instruction wave adds 12 + 6 physical starts. Use largest entirely complete balanced wave prefix at the 20:03 UTC seal, with an early fallback 18-case snapshot for native scheduling. If insufficient time for first wave, use all complete paired starts and report separately, including exact asymmetric coverage. No test outcomes enter selection.',
        test='Native fixed/direct/turn common motor on identical physical cases, source-disjoint init12 and optionally42, 30 familiar +10 omitted long-horizon instructions. First balanced wave task indices0,4 in all four suites. Report separate familiar/heldout and effective query rate/100 controls as well as exact two per complete block.',
        tie='Reached a native terminal before the chosen fork: report as non-eligible, preserve denominator, and do not synthesize causal inputs or a successful fork.',
        parity='Both branch policies receive identical real front and wrist projected histories and active queue through the fork, replaying completely inside each independent simulation. Log start and fork state hashes, all pre-fork camera/proprio and actual commands; distinguish wrist/physics mismatches and actual exposure. Compare all paired goals and run strict observable sensitivity.',
        rows=rows)
    write(root/'protocol.json',spec,True)
    receipt=root/'protocol_lock.json'
    if not receipt.exists():write(receipt,dict(sha256=sha(root/'protocol.json'),sealed_utc=datetime.now(timezone.utc).isoformat()),True)
    print(sha(root/'protocol.json'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);seal(p.parse_args().root)
