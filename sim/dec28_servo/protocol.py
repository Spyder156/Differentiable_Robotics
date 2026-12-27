"""Register the camera-only servo experiment without accessing native validation/test outcomes."""
import argparse
from hashlib import sha256
import io
import json
from pathlib import Path
import tarfile

import numpy as np


ACTIONS = np.asarray([[0,0,0,0,0,0,-1], [0,0,0,0,0,0,1], [.18,0,0,0,0,0,-1],
                      [-.18,0,0,0,0,0,-1], [0,.18,0,0,0,0,-1], [0,-.18,0,0,0,0,-1],
                      [0,0,.18,0,0,0,-1]], dtype=np.float32)
ARMS = ('raw_euclidean', 'raw_metric', 'straight_euclidean', 'straight_metric',
        'raw_direct', 'straight_direct', 'raw_shuffled', 'raw_openloop', 'random', 'hold', 'oracle')
FAMILIES = ('repeated', 'corner', 'reversal', 'lift_close', 'close_reopen')


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def save(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False))


def main(hdd, out):
    out.mkdir(parents=True,exist_ok=True)
    source=hdd/'dec28_straight'; cf=source/'counterfactual'
    old=hdd/'full_chunks_dec25'; seen={r['task'] for study in ('full_transfer','unseen_instructions')
                                        for r in json.loads((old/study/'protocol.json').read_text())['instructions']}
    omitted=sorted(set(range(90))-seen)
    assert len(omitted)==18
    tasks=[('90',i) for i in omitted]+[('90',i) for i in [0,14,26,42,56,68,76,89]]+[('10',i) for i in range(10)]
    assert len(set(tasks))==36
    source_rows=[r for r in json.loads((cf/'protocol.json').read_text())['rows'] if r['split']=='train']
    rng=np.random.default_rng(812023)
    rows=[]; prefixes={}
    with tarfile.open(source/'episodes.tar') as arc:
        for panel, init in [('initial',26),('replication',43)]:
            for suite,task in tasks:
                donor=source_rows[rng.integers(len(source_rows))]; n=int(rng.integers(16,37));name=donor['donor']
                with np.load(io.BytesIO(arc.extractfile('episodes/'+name).read())) as f: commands=f['a'][:n].astype('float32')
                assert commands.shape==(n,7)
                key=f'{panel}_{suite}_t{task:02d}_i{init:02d}'; prefixes[key]=np.concatenate([commands,np.repeat(ACTIONS[:1],4,axis=0)])
                horizontal=list(map(int,rng.permutation([2,3,4,5]))); a=horizontal[0];rev={2:3,3:2,4:5,5:4}[a]
                b=next(i for i in horizontal if i not in (a,rev))
                # Generated sequences are used only by the goal builder, oracle and scorer.
                seqs=[[a]*4,[a,a,b,b],[a,a,rev,b],[a,6,1,1],[1,1,a,b]]
                rows.append(dict(key=key,panel=panel,suite=suite,task=task,init=init,donor=name,history_ticks=len(prefixes[key]),
                                 earlier_72_task_ids=(task in seen if suite=='90' else None),goal_sequences=dict(zip(FAMILIES,seqs))))
    np.savez(out/'prefix_commands.npz', **prefixes)
    design=dict(arms=ARMS,actions=ACTIONS.tolist(),cases=rows,holdout='36 tasks × 2 prespecified native init IDs. All 26 LIBERO-90 IDs and 10 LIBERO-10 IDs excluded from source motor-calibration, inverse and shrinkage fitting. Eighteen of the 90 IDs were omitted from the previous 72-ID project benchmark; instructions may repeat elsewhere. All ten LIBERO-10 tasks appeared in earlier offline camera analyses, these native starts and sequences are new. Both panels sealed together; no retuning between them.',
                comparison='Two frame-local cameras (raw regional DINO PCA; guarded JEPA+straight seed11) × Euclidean or source motor-calibrated cost, fixed weights. Same-source independently fitted inverse classifiers. Raw negative control with independently permuted seven source labels for each state; identical solver, correct shrinkage. Open-loop raw metric commits to its initial four-step plan. Random independent uniform primitives, hold/open, demonstrated reference.',
                native='Four replanning opportunities and four actual controls per selected command = 16 controls. All arms and goals fresh-reset/replay the same native history. Record exterior/wrist/state and fingerprint at fork, entire measured q and actions, exterior RGB after every chunk. Goal generator takes four native chunks and exposes final exterior image only. Oracle must replay its prescribed sequence from matching start. If a start or oracle differs, archive mismatch and retry the entire group once unchanged. Report all residual failures.',
                policy_inputs='Controller gets current and goal exterior RGB (raw DINO frozen as in source), remaining calls and its own previously applied command ID. No target task, textual goal, reference command, target pose, robot state, wrist, candidate target index, previous benchmark outcomes or native rollouts go to a learned controller. Euclidean and weighted planners enumerate learned source-prototype four-tick displacements. They never inspect test candidate futures.',
                metrics='Primary terminal physical hit iff EE xyz distance <=5 mm and unsigned finger separation error <=5 mm. Primary task-clustered raw calibrated minus raw Euclidean; repeated on guarded straight. Compare calibrated raw vs same-source raw direct and open-loop. Equal-weight task-level success, EE/jaw mm, source-independent exterior RGB absolute error. Preplanned 3/3 and 8/8 mm sensitivities. Report trivial at start, live shifts per family, control counts, pixel proximity, reachable oracle. Report conditional results excluding already-in-tolerance starts alongside all records. Native task predicate is recorded separately. No claim of solving LIBERO language tasks.',
                inference='Pair within native task, reset, goal. 20,000 task-cluster bootstrap draws, and separate replication panel and suites; regression domains held fixed. Registration and every learned decision rule are frozen before any held-out controller outcomes. Cases all retained regardless of endpoint distances or actor performance.',
                source_choices='Metric shrinkage chosen in original 8-tick seven-way calibration. Forecast template uses source mean initial 4-control change, and second measured change when action repeats. Endpoint plus weak intermediate-distance penalty picks a sequence. Penalty selected from 0,.03,.15 on source four/eight-tick goal command accuracy including repeated actions, using emitted deterministic first action. Direct inverse chooses ridge or neural validation winner using same examples: source initial→4, initial→8, 4→8, previous command ID known on final example; a balanced seven-way source label loss. All categorical ties use a fixed source-only ordering independent of native cases.',
                primary_runtime='No extra pod. Scientific launch on original A. Compact per-case native interventions stream directly to local HDD. Code and receipts archived next to results.',
                code_sha=sha(Path(__file__)),input_sha=sha(cf/'protocol.json'),prefixes_sha=sha(out/'prefix_commands.npz'))
    dest=out/'protocol.json'
    if dest.exists() and json.loads(dest.read_text())!=json.loads(json.dumps(design)):raise ValueError('A different protocol is already registered')
    save(dest,design)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('hdd',type=Path);p.add_argument('out',type=Path);a=p.parse_args();main(a.hdd,a.out)
