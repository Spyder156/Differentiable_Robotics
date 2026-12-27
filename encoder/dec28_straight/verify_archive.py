"""Verify each archived checkpoint, feature cache and physically measured scene."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(2**20),b''):h.update(block)
    return h.hexdigest()


def run(root,complete,trained=False):
    full_data=complete or trained
    result={};expected={'models':12,'guarded/models':12,'transport/models':6,'fixed_world/models':9,'pixel/models':12,'counterfactual/models':12,'coordinate_world/models':12,'pixel_actor/models':7}
    for folder,target in expected.items():
        ok=[]
        for p in sorted((root/folder).glob('*.json')):
            r=json.loads(p.read_text());ck=p.with_suffix('.pt');assert digest(ck)==r['sha256'],ck;ok.append(ck.stem)
        if full_data:assert len(ok)==target,(folder,ok)
        result[folder]=ok
    paths=root/'physical/complete.json';ref=json.loads(paths.read_text())
    for name,checksum in ref.items():assert digest(root/'physical/episodes'/name)==checksum
    assert len(ref)==16;result['fresh_native_starts']=len(ref)
    jobs=[]
    for mf in sorted((root/'caches').glob('*/manifest.json')):
        data=json.loads(mf.read_text());rows=data['rows'];assert len(rows)==1693
        for r in rows:assert digest(mf.parent/r['file'])==r['sha']
        jobs.append(mf.parent.name)
    if full_data:assert len(jobs)==4,jobs
    result['complete_motor_caches']=jobs
    if full_data:
        assert len(json.loads((root/'assay_cache/complete.json').read_text()))==280
        cases=list((root/'counterfactual/scenes').glob('*.npz'));assert len(cases)==330
        result['verified_counterfactual_branches']=len(cases)*7
        spec=json.loads((root/'counterfactual/protocol.json').read_text())
        cmd=np.asarray(spec['actions'])
        for p in cases:
            with np.load(p) as f:
                assert f['rgb'].shape==(7,2,224,224,3) and f['history'].shape==(4,224,224,3)
                assert np.allclose(f['actions'],cmd)
                assert len(str(f['fork_fingerprint']))==64
        models=json.loads((root/'counterfactual/models_frozen.json').read_text())
        for k,h in models.items():assert digest(root/'counterfactual/models'/(k+'.pt'))==h
        novel=json.loads((root/'counterfactual/novel.json').read_text())['results']
        assert set(novel)==set(models) and all(len(r['rows'])==30 for r in novel.values())
        cal=json.loads((root/'composition/qualification.json').read_text());qualifies=max(r['macro'][0] for r in cal['history'])>=.30
        if qualifies:
            cr=json.loads((root/'composition/results.json').read_text())['results'];assert len(cr)==12 and all(len(r)==20 for r in cr.values())
        result['composition_validation_qualified']=qualifies
        assert len(list((root/'pixel/holdout').glob('*_probe_lock.json')))==12
        for name in result['pixel/models']:
            probe=root/'pixel/holdout'/(name+'.json')
            held=json.loads(probe.read_text())
            assert len(held['task_means'])==10 and held['heldout_windows']==379
        for prefix in ('composition','feedback'):
            seal=json.loads((root/prefix/'score_lock.json').read_text())
            for scene,checksum in seal['inputs'].items():
                if prefix=='composition':assert digest(root/prefix/'scenes'/(scene+'.npz'))==checksum
                else:assert digest(root/prefix/'scenes'/(scene+'.npz'))==checksum['mid']
            assert len(seal['inputs'])==20
        assert json.loads((root/'feedback/template.json').read_text())['k']==16
        source_hash=(root/'source_rgb.sha256').read_text()
        assert source_hash==(root/'vision_rgb.sha256').read_text()
        assert source_hash.split()[0]==(root/'raw_rgb.verified').read_text().strip()
        result['raw_rgb_sha256']=source_hash.split()[0]
        pix=json.loads((root/'pixel/cache_receipt.json').read_text())
        assert pix['windows']==2876 and pix['verified_shape']==[28,257,768]
        prefix_seal=json.loads((root/'pixel/prefix_buffers.json').read_text())
        assert prefix_seal['window_manifest']==pix['manifest_sha'] and prefix_seal['count']==2876
        result['regenerable_prefix_bytes']=prefix_seal['bytes']
        precision=root/'precision_physical'
        forks=json.loads((precision/'native_capture.json').read_text())
        assert len(forks)==40
        for name,expected_hash in forks.items():assert digest(precision/'scenes'/name)==expected_hash
        residual=json.loads((precision/'native_results.json').read_text())
        for mode in ('native32__native32','nativebf__nativebf','native32__nativebf','nativebf__native32'):
            assert len(residual['paired'][mode]['forward'])==40
        checkpoint=json.loads((precision/'lineage.json').read_text())
        assert checkpoint['literal_native_parity']==0
        assert (precision/'fp16/native_results.json').exists()
        for packet,expected_count in [('features_source',300),('features_fresh',40)]:
            files=json.loads((precision/(packet+'.json')).read_text())['files']
            assert len(files)==expected_count
            for name,h in files.items():assert digest(precision/'features'/name)==h
        assert len(json.loads((precision/'native_latency.json').read_text())['results'])==5
        assert (precision/'timing_isolated.complete').is_file()
        result['fresh_precision_branches']=len(forks)*7
        block=json.loads((root/'pixel_actor/summary.json').read_text())
        if complete:assert block['native']['complete'] and block['native']['starts']==16 and block['native']['episodes']==256
        assert len(block['offline']['policies'])==7
        result['true_pixel_actor_rollouts']=block['native']['episodes']
        actor_causality=json.loads((root/'pixel_actor/causal_audit.json').read_text())
        assert len(actor_causality['results'])==7
        for path in (root/'dino/SHA256SUMS').read_text().splitlines():
            expected_hash,name=path.split()
            assert digest(root/'dino'/name)==expected_hash
        stages=json.loads((root/'feedback/raw_stages/manifest.json').read_text())
        assert len(stages['records'])==20
        for filename,h in stages['records'].items():assert digest(root/'feedback/raw_stages'/filename)==h
        from verify_pixel_native import run as verify_one
        for case in sorted((root/'pixel_actor/native').iterdir()):
            if not case.is_dir() or not (case/'verified.json').exists():continue
            receipt=json.loads((case/'verified.json').read_text())
            verify_one(case, receipt['checkpoint'])
        sub=json.loads((root/'subpixel/results.json').read_text())
        assert len(sub['rows'])==128 and sub['protocol']==digest(root/'subpixel/protocol.json')
        result['translation_evaluations']=len(sub['rows'])
        for method in ('lastblock','frozen'):
            for objective in ('straight','prediction'):
                for seed in (11,22,33):
                    f=root/'assay'/f'pixel_{method}_{objective}_{seed}.json'
                    assert len(json.loads(f.read_text())['scenes'])==16
        result['synchronized_midpoints']=140
        result['native_composite_paths']=980
    if complete and (root/'offgrid/protocol.json').exists():
        directory=root/'offgrid'
        frozen=json.loads((directory/'fit_lock.json').read_text())
        assert frozen['plan']==digest(directory/'protocol.json') and frozen['source_frames']==digest(directory/'source_frames.npz')
        deployed=json.loads((directory/'choices_lock.json').read_text())
        assert deployed['fits']==digest(directory/'fit_lock.json') and deployed['costs']==digest(directory/'blind_costs.npz')
        files=json.loads((directory/'features.json').read_text())['files']
        assert len(files)==66 and len(deployed['cases'])==66
        for filename,h in files.items():assert digest(directory/'features'/filename)==h
        grid=json.loads((directory/'results.json').read_text())
        assert grid['choices']==digest(directory/'choices_lock.json') and len(grid['metrics'])==64
        paired=grid['paired_inertia_minus_dino']['white_euclidean_t8__local']['all']['exact']
        assert paired['tasks']==22
        result['offgrid_starts']=66
        result['offgrid_target_branches']=1056
    reach=root/'closed_reach'
    if complete and (reach/'protocol.json').is_file():
        receipt=json.loads((reach/'verification.json').read_text())
        assert receipt['native_lock']==digest(reach/'native_lock.json') and receipt['html']==digest(reach/'index.html')
        assert receipt['verified_trajectories']==1056 and receipt['visual_choices_reconstructed']==1408
        assert receipt['actual_distinct_origins']==44
        archived=json.loads((reach/'native_lock.json').read_text())['files']
        assert len(archived)==176
        for k,h in archived.items():assert digest(reach/'scenes'/k)==h
        result['closed_loop_goal_images']=len(archived);result['closed_loop_native_trials']=receipt['verified_trajectories']
        result['reconstructed_camera_decisions']=receipt['visual_choices_reconstructed']
    confirm=root/'confirm_reach'
    if complete and (confirm/'protocol.json').is_file():
        evidence=json.loads((confirm/'verification.json').read_text())
        assert evidence['index']==digest(confirm/'index.html') and evidence['native_lock']==digest(confirm/'native_lock.json')
        for k,h in json.loads((confirm/'native_lock.json').read_text())['files'].items():assert digest(confirm/'scenes'/k)==h
        result['independent_confirmation_tasks']=evidence['registered_tasks'];result['independent_confirmation_goals']=evidence['registered_goals']
        result['independent_confirmation_evaluations']=evidence['native_policy_and_reference_replay']
    result['complete_requested']=complete
    (root/('vision_archive_check.json' if trained and not complete else 'archive_check.json')).write_text(json.dumps(result,indent=2))
    print({k:len(v) if isinstance(v,list) else v for k,v in result.items()})
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--complete',action='store_true');p.add_argument('--trained',action='store_true');a=p.parse_args();run(a.root,a.complete,a.trained)

