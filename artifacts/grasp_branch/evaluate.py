"""Freeze blinded grasp-branch decisions and score paired native LIBERO outcomes."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np


OUTCOMES = {'continue_success', 'replan_success', 'success', 'return', 'reward'}
PRIMARY_BUDGET = .5
SALT = 'grasp-branch-v1'


def read_rows(path):
    lines = Path(path).read_text().splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def write_rows(path, rows):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    with tmp.open('w') as handle:
        for row in rows:
            handle.write(json.dumps(row, allow_nan=False) + '\n')
    tmp.replace(path)


def write_json(path, content):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(content, indent=2, allow_nan=False))
    tmp.replace(path)


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def indexed(rows):
    result = {}
    for row in rows:
        key = str(row['id'])
        if key in result:
            raise ValueError(f'Duplicate trial ID {key}')
        result[key] = row
    if not result:
        raise ValueError('Empty trial set')
    return result


def uniform(key, purpose):
    data = (SALT + '|' + purpose + '|' + str(key)).encode()
    return int.from_bytes(hashlib.sha256(data).digest()[:8], 'big') / 2**64


def checked_bit(value):
    if type(value) not in (bool, int) or value not in (0, 1):
        raise ValueError(f'Expected native binary outcome, got {value!r}')
    return int(value)


def prefix_features(rows, dataset):
    width, previous_close = {}, {}
    for key, row in rows.items():
        with np.load(dataset / row['path'], allow_pickle=False) as data:
            j = int(data['decision_idx']) if 'decision_idx' in data else int(row['decision_idx'])
            proprio, commands = data['proprio'], data['prev_action']
            if not 0 <= j < len(proprio) or len(proprio) != len(commands):
                raise ValueError(f'Invalid decision alignment in {key}')
            # Panda's two opposing finger coordinates are signed in the native simulator.
            width[key] = -abs(float(proprio[j, 6] - proprio[j, 7]))
            previous_close[key] = float(commands[j, 6])
    return width, previous_close


def load_scores(specs, keys):
    methods, sources = {}, {}
    for spec in specs:
        name, file = spec.split('=', 1)
        if name in methods:
            raise ValueError(f'Duplicate policy {name}')
        records = indexed(read_rows(file))
        if set(records) != set(keys):
            raise ValueError(f'{file} has mismatched trial IDs')
        methods[name] = {i: float(r['score']) for i, r in records.items()}
        if not np.isfinite(list(methods[name].values())).all():
            raise ValueError(f'Non-finite score for {name}')
        sources[name] = {'path': file, 'sha256': digest(file)}
    return methods, sources


def cutoff(scores, budget):
    # Atoms at the threshold receive a fixed pseudo-random tie decision per trial.
    values = np.asarray(list(scores.values()), dtype=np.float64)
    target = budget * len(values)
    boundary = float(np.sort(values)[::-1][min(len(values)-1, max(0, int(np.ceil(target))-1))])
    tie_fraction = (target - (values > boundary).sum()) / (values == boundary).sum()
    return boundary, float(np.clip(tie_fraction, 0, 1))


def choose(scores, threshold, budget):
    boundary, fraction = threshold
    thresholds = {k: int(v > boundary or (v == boundary and uniform(k, 'ties') < fraction)) for k, v in scores.items()}
    ranked = sorted(scores, key=lambda k: (-scores[k], uniform(k, 'ties')))
    k = int(np.floor(len(ranked)*budget + .5))
    selected = set(ranked[:k])
    exact = {i: int(i in selected) for i in scores}
    return {'calibrated': thresholds, 'exact_budget': exact}


def freeze(args):
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    if (out / 'freeze.json').exists():
        raise ValueError('This cohort already has a frozen decision ledger. Use another directory for a new experiment.')
    calibration = indexed(read_rows(args.calibration))
    test = indexed(read_rows(args.test))
    if any(OUTCOMES.intersection(row) for row in test.values()):
        raise ValueError('Prospective manifest contains outcome fields. Supply a prefix-only manifest.')
    cal_groups = {str(r['group']) for r in calibration.values()}
    test_groups = {str(r['group']) for r in test.values()}
    if cal_groups & test_groups or set(calibration) & set(test):
        raise ValueError('Validation and test share scene groups or trial IDs')
    if args.train:
        training = indexed(read_rows(args.train))
        if {str(r['group']) for r in training.values()} & (test_groups | cal_groups):
            raise ValueError('Training and evaluation share scene groups')
    cal, cal_hash = load_scores(args.calibration_score, calibration)
    pred, test_hash = load_scores(args.test_score, test)
    if set(cal) != set(pred):
        raise ValueError('Score method lists differ across cohorts')
    reserved = {'aperture', 'previous_command', 'random', 'continue', 'replan'}
    if reserved & set(cal):
        raise ValueError('User methods shadow a registered control')
    cal['aperture'], cal['previous_command'] = prefix_features(calibration, args.dataset)
    pred['aperture'], pred['previous_command'] = prefix_features(test, args.dataset)
    for bank, rows in [(cal, calibration), (pred, test)]:
        bank['random'] = {key: uniform(key, 'random') for key in rows}
    decisions, thresholds = [], {}
    for policy, scores in pred.items():
        thresholds[policy] = {}
        for budget in args.budgets:
            if not 0 < budget < 1:
                raise ValueError('Controlled comparison budgets must be interior probabilities')
            rule = cutoff(cal[policy], budget)
            thresholds[policy][str(budget)] = list(rule)
            for mode, selected in choose(scores, rule, budget).items():
                for key, bit in selected.items():
                    decisions.append(dict(id=key, group=str(test[key]['group']), policy=policy,
                                          mode=mode, budget=budget, score=scores[key], replan=bool(bit)))
    for name, bit in [('continue', False), ('replan', True)]:
        for key in test:
            decisions.append(dict(id=key, group=str(test[key]['group']), policy=name, mode='constant',
                                  budget=float(bit), score=float(bit), replan=bit))
    # Native replay only has to execute two distinct action branches per prefix.
    # Put the full locked ledger in decisions.jsonl, the deduplicated launch list separately.
    write_rows(out/'decisions.jsonl', decisions)
    launch = [dict(id=key, replan=bit, policy='locked_'+('replan' if bit else 'continue'),
                   budget=float(bit)) for key in sorted(test) for bit in (False, True)]
    write_rows(out/'native_actions.jsonl', launch)
    registration = dict(frozen_utc=datetime.now(timezone.utc).isoformat(), code_sha256=digest(__file__),
                        checkpoints={name: digest(path) for name,path in (v.split('=',1) for v in args.checkpoint)},
                        test_sha256=digest(args.test), calibration_sha256=digest(args.calibration),
                        train_sha256=digest(args.train) if args.train else None,
                        decisions_sha256=digest(out/'decisions.jsonl'), actions_sha256=digest(out/'native_actions.jsonl'),
                        calibrated_on=sorted(cal_groups), prospectively_tested=sorted(test_groups),
                        calibration_scores=cal_hash, test_scores=test_hash, thresholds=thresholds,
                        trials=len(test), primary_budget=PRIMARY_BUDGET)
    write_json(out/'freeze.json', registration)
    print(f'Frozen {len(decisions)} policy decisions for {len(test)} prefixes in {len(test_groups)} independent base scenes',flush=True)


def cluster_interval(values, groups):
    group_means = np.array([np.mean(values[groups == g]) for g in np.unique(groups)], dtype=float)
    if len(group_means) < 2:
        return [float(group_means.mean()), None, None]
    rng = np.random.default_rng(20261224)
    draws = rng.choice(group_means, (10000, len(group_means)), replace=True).mean(1)
    return [float(group_means.mean()), *np.quantile(draws, [.025,.975]).tolist()]


def analyze(args):
    lock = json.loads((args.lock/'freeze.json').read_text())
    if digest(args.lock/'decisions.jsonl') != lock['decisions_sha256']:
        raise ValueError('Decision ledger changed after freeze')
    ledger = read_rows(args.lock/'decisions.jsonl')
    ids = sorted({r['id'] for r in ledger})
    groups = {r['id']:r['group'] for r in ledger}
    g = np.array([groups[i] for i in ids])
    base = {}
    fork = {}; effort = {}
    for r in read_rows(args.outcomes):
        key = str(r['id']),checked_bit(r['replan'])
        if key in base:
            raise ValueError(f'Duplicate outcome {key}')
        if 'verified_fork' in r:
            if not isinstance(r['verified_fork'],str) or not r['verified_fork']:
                raise ValueError(f'Unverified native state for {key}')
            identity = fork.setdefault(key[0],r['verified_fork'])
            if identity!=r['verified_fork']:raise ValueError(f'Branches did not share native state for {key[0]}')
        if 'steps' in r:
            if int(r['steps'])<1:raise ValueError(f'Invalid physical branch length at {key}')
            effort[key]=int(r['steps'])
        base[key] = checked_bit(r['success'])
    if set(base) != {(i,bit) for i in ids for bit in (0,1)}:
        raise ValueError('Unpaired or missing prospective native outcomes')
    c = np.array([base[i,0] for i in ids]); r = np.array([base[i,1] for i in ids])
    value = r-c
    results = []
    keys = sorted({(row['policy'],row['mode'],row['budget']) for row in ledger})
    choices = {}
    for key in keys:
        rows = indexed(row for row in ledger if (row['policy'],row['mode'],row['budget']) == key)
        if set(rows) != set(ids): raise ValueError('Missing frozen decision rows')
        choice = np.array([int(rows[i]['replan']) for i in ids])
        success = c + choice*value
        calls = int(choice.sum()); rate = calls/len(ids)
        # Analytical expected success of uniformly drawing this same number of replans.
        uniform_success = c + rate*value
        oracle_at_k=int(c.sum()+np.sort(value)[::-1][:calls].sum())
        method,mode,budget = key
        choices[key]=choice
        results.append(dict(policy=method, mode=mode, budget=budget, trials=len(ids), calls=calls,
                            mean_postdecision_steps=float(np.mean([effort[k,int(bit)] for k,bit in zip(ids,choice)])) if len(effort)==len(base) else None,
                            successful=int(success.sum()), oracle_at_calls=oracle_at_k, regrets=oracle_at_k-int(success.sum()), benefit_captured=int(((value==1)&(choice==1)).sum()),
                            harm_incurred=int(((value==-1)&(choice==1)).sum()), call_rate=rate,
                            mean_success=float(success.mean()), uniform_expected=float(uniform_success.mean()),
                            success_interval=cluster_interval(success,g),
                            gain_vs_uniform=cluster_interval(success-uniform_success,g),
                            gain_vs_continue=cluster_interval(choice*value,g)))
    primary = {method:choice for (method,mode,p),choice in choices.items()
               if mode=='exact_budget' and p==PRIMARY_BUDGET}
    pairs={}
    for a, ca in primary.items():
        for b, cb in primary.items():
            if a<=b:continue
            pairs[f'{a} minus {b}']=cluster_interval((ca-cb)*value,g)
    flips=Counter(map(int,value))
    by_trial=[dict(id=i,group=groups[i],continue_success=int(c[j]),replan_success=int(r[j]),gain=int(value[j]))
              for j,i in enumerate(ids)]
    args.out.mkdir(parents=True,exist_ok=True)
    write_rows(args.out/'paired_trials.jsonl',by_trial)
    write_json(args.out/'outcomes.json',dict(trials=len(ids),groups=len(set(g)),always_continue=int(c.sum()),
              always_replan=int(r.sum()),oracle=int(np.maximum(c,r).sum()),benefit=flips[1],harm=flips[-1],
              both_success=int((c*r).sum()),both_fail=int(((1-c)*(1-r)).sum()),results=results,
              primary_pairs=pairs,freeze_sha256=digest(args.lock/'freeze.json'),native_sha256=digest(args.outcomes)))
    print(f'Prospective paired returns: {flips[1]} helped, {flips[-1]} harmed, {flips[0]} unchanged',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='command',required=True)
    p=sub.add_parser('freeze')
    p.add_argument('--train',type=Path);p.add_argument('--calibration',type=Path,required=True)
    p.add_argument('--test',type=Path,required=True);p.add_argument('--dataset',type=Path,required=True)
    p.add_argument('--calibration-score',action='append',default=[]);p.add_argument('--test-score',action='append',default=[])
    p.add_argument('--checkpoint',action='append',default=[]);p.add_argument('--out',type=Path,required=True);p.add_argument('--budgets',type=float,nargs='+',default=[.25,.5,.75])
    a=sub.add_parser('analyze');a.add_argument('--lock',type=Path,required=True)
    a.add_argument('--outcomes',type=Path,required=True);a.add_argument('--out',type=Path,required=True)
    args=parser.parse_args()
    if args.command=='freeze':freeze(args)
    else:analyze(args)
