"""Build a small paired training receipt from immutable full-model snapshots."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def atomic(path, data):
    tmp = path.with_suffix('.partial')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def describe(path):
    rec = read(path)
    assert rec['full_random'] and not rec['any_pretrained_weights'] and rec['denoising_horizon'] == 10
    assert rec['parameters'] == sum(r['size'] for r in rec['leaves'].values())
    assert rec['actual_origin_and_arrival_examples'] == rec['updates'] * 2 * rec['batch_pairs']
    elapsed = rec['compile_warmup_optimizer_eval_seconds']
    gradients = None
    if rec['updates']:
        assert rec['last_update']['step'] == rec['updates']
        gradients = dict(zip(rec['measurement_columns'], rec['last_update']['metrics'], strict=True))
        assert np.isfinite(list(gradients.values())).all()
    leaves = list(rec['leaves'].values())
    val = np.array([x['flow_mse'] for x in rec['heldout_demo_validation']])
    result = dict(updates=rec['updates'], parameters=rec['parameters'], examples=rec['actual_origin_and_arrival_examples'],
                  examples_unit='origin plus arrival action windows', measured_train_gpu_seconds=rec['train_gpu_seconds'],
                  times_seconds=elapsed, random_parameter_bytes=sum(x['bytes'] for x in leaves),
                  compressed_delta_bytes=sum(x.get('delta_bytes', 0) for x in leaves), gradient_and_loss_last=gradients,
                  leaf_count=len(leaves), changed_leaf_count=sum(x['sha256'] != x['final_sha256'] for x in leaves),
                  validation_flow_mean=float(val.mean()), validation_flow_per_draw=val.tolist(), calibration=rec['calibration'],
                  checkpoint_receipt_sha=sha(path), initial_shared_trunk_sha=rec['trunk_init_sha'],
                  representation_contract=rec['representation_contract'], source_manifest_sha=rec['source_manifest_sha'],
                  source_norm_sha=rec['source_norm_sha'])
    expert = path.parent / 'expert_actions.json'
    if expert.exists():
        audit = read(expert)
        assert audit['episodes'] == len(audit['rows']) == 54 and audit['real_controls'] == 540
        result['source_action_error'] = {k: audit[k] for k in ('episodes', 'real_controls', 'arm_mae', 'jaw_correct')}
        result['source_action_sha'] = sha(expert)
    return rec, result


def audit(base):
    directory = base / 'equal_backends/pi05'
    output = directory / 'outputs'
    norm = read(output / 'norm.json')
    roster = {r['id']: r for r in read(base / 'full_pi_pilot/source/episodes.json')}
    modes, records, pairs = {}, {}, {}
    for path in sorted(output.glob('*/step*/receipt.json')):
        mode = path.parent.parent.name
        if mode not in ('stock', 'turn', 'fixed'):
            continue
        rec, result = describe(path)
        step = str(rec['updates'])
        records[mode, step] = rec
        draws = {}
        for journal in sorted(path.parent.parent.glob('run_*.jsonl')):
            for line in journal.read_text().splitlines():
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row['step'] <= rec['updates']:
                    assert draws.get(row['step'], row['source']) == row['source']
                    draws[row['step']] = row['source']
        if set(draws) == set(range(1,rec['updates']+1)):
            draw_digest = bytes(32)
            episodes, windows, controls = set(), set(), set()
            for i in sorted(draws):
                draw_digest = hashlib.sha256(draw_digest + np.asarray(draws[i], 'int32').tobytes()).digest()
                for e,t,age in draws[i]:
                    assert roster[e]['split'] == 'train'
                    episodes.add(e)
                    for start in (t,t+age):
                        windows.add((e,start))
                        controls.update((e,k) for k in range(start,start+10))
            assert draw_digest.hex() == rec['draw_digest']
            result['actual_source_coverage'] = dict(unique_episodes=len(episodes), distinct_windows=len(windows),
                        unique_instructions=len({roster[e]['task'] for e in episodes}), distinct_target_controls=len(controls))
        modes.setdefault(mode, {})[step] = result
    for step in sorted(set(modes.get('stock', {})).intersection(modes.get('turn', {})), key=int):
        original, extra = records['stock', step], records['turn', step]
        shared = ('draw_digest', 'noise_key_digest', 'real_flow_noise_time_digest', 'source_tensor_digest',
                  'trunk_init_sha', 'source_norm_sha', 'source_manifest_sha', 'actual_origin_and_arrival_examples')
        assert all(original[k] == extra[k] for k in shared), step
        trunk = {k for k in original['leaves'] if "'trunk'" in k}
        assert len(trunk) == len(original['leaves'])
        assert all(original['leaves'][k]['sha256'] == extra['leaves'][k]['sha256'] for k in trunk)
        assert [r['rows'] for r in original['heldout_demo_validation']] == [r['rows'] for r in extra['heldout_demo_validation']]
        pairs[step] = {k: original[k] for k in shared}
        pairs[step]['identical_original_parameter_leaves'] = len(trunk)
    report = dict(qualified_common_updates=sorted(map(int, pairs)), source_training_episodes=norm['train_episodes'],
                  source_training_frames=norm['training_frames'], upstream='215abfb217dbac7d5f1273282331b9b1866c0479',
                  modes=modes, pairs=pairs, scope='Full-parameter, single-seed pilot. Each view owns its own loss curve. Native goal evidence comes from the independent LIBERO scorer.')
    native = base / 'full_pi_pilot/native/scores.json'
    if native.exists():
        outcomes = read(native)
        report['native_scores_sha'] = sha(native)
        report['native_verified_summary'] = outcomes['summary']
        report['native_comparisons'] = outcomes['comparisons']
    atomic(directory / 'training_summary.json', report)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--archive', type=Path, default=Path('/media/raghav/HardDrive1/ActionTokenisation'))
    print('Qualified paired update counts:', audit(parser.parse_args().archive)['qualified_common_updates'])
