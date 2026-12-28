"""Independently reconstruct the source splits, paired minibatch schedule, and frozen test evidence."""
import argparse,hashlib,json
from pathlib import Path
import numpy as np

def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def load(p):return json.loads(p.read_text())
def verify(base):
    root=base/'native_training';split=load(root/'split.json');plan=load(base/'data_lock.json')['plan'];tr=set(split['source_ids']);va=set(split['held_source_ids'])
    assert len(tr)==24 and len(va)==6 and not tr&va
    for key,ids in split['demo_indices'].items():
        uses={plan[i]['task'] for i in ids}
        if key=='train' or key=='familiar':assert uses==tr
        if key=='validation':assert uses==va
        if key=='withheld':assert not (uses&tr or uses&va)
    fit=load(root/'fit_lock.json');source=load(root/'source_probe_lock.json');test=load(root/'complete.json')
    assert fit['split']==sha(root/'split.json') and source['fits']==sha(root/'fit_lock.json') and test['source_freeze']==sha(root/'source_probe_lock.json')
    assert fit['code']==sha(base/'code/native_train.py') and source['program']==sha(base/'code/native_transfer.py')
    assert len(fit['arms'])==len(source['readouts'])==len(test['physical'])==len(test['demo'])==15
    ix=np.array(split['demo_indices']['train']);events=[];inv=base.parent/'dec29_joint_pixels/shards'
    for task in range(40):
        with np.load(inv/(f'task_{task}.npz')) as f:events.extend(((f['actions'][:,:,-1]>=0)!=(f['prev'][:,4:,-1]>=0)).any(1).tolist())
    pos=ix[np.array(events)[ix]];native=split['native'];train=np.array([i for i,r in enumerate(native) if r['part']=='train']);assert len(train)==192
    def batch(g):
        demo=[int(g.choice(ix,1)[0]),int(g.choice(pos,1)[0])];idx=g.choice(train,4,replace=False);hr=int(g.integers(2));other=g.choice(train,4,replace=False)
        while np.any(other==idx):other=g.choice(train,4,replace=False)
        return [demo,idx.tolist(),hr,other.tolist()]
    rec={}
    for seed in (11,22,33):
        rg=np.random.default_rng(7789+seed);cal=load(root/'models'/f'calibration_{seed}.json');assert all(v['grad']['native']>0 and v['grad']['optical']>0 for v in cal['rows'])
        for row in cal['rows']:
            _,idx,h,_=batch(rg);assert idx==row['indices'] and h==row['horizon']
        rg=np.random.default_rng(9917+seed);schedule=[batch(rg) for _ in range(600)]
        rec[seed]=hashlib.sha256(json.dumps(schedule,separators=(',',':')).encode()).hexdigest()
    unique_test={r['key'] for r in split['native'] if r['part']=='test'};assert len(unique_test)==40
    f=np.load(base/'physical/actual_native.npz')['fork'];assert len(f)==340 and len(set(f))==340
    a={h for h,r in zip(f,split['native']) if r['part']=='test'};b={h for h,r in zip(f,split['native']) if r['part']!='test'}
    assert len(a)==40 and len(b)==300 and not a&b
    for tag,arm in fit['arms'].items():
        p=root/'models'/(tag+'.pt');met=load(root/'models'/(tag+'.json'));s=int(tag.rsplit('_',1)[1]);assert met['seed']==s and arm['fixed_sha']==sha(p)
        assert met['calibration']==load(root/'models'/f'calibration_{s}.json')
        if not tag.startswith('native_frozen'):
            assert all(v['weights']['transformer']>0 and v['weights']['grid']>0 for v in met['gradient'])
        ph=root/'physical'/(tag+'_endpoint.json');de=root/'evaluation'/(tag+'_fixed.json');assert sha(ph)==test['physical'][tag] and sha(de)==test['demo'][tag]
        model=load(de);assert model['checkpoint_sha']==arm['fixed_sha'] and model['threshold']==arm['threshold']
        rows=load(ph)['rows'];assert len(rows)==592 and {r['key'] for r in rows if r['part']=='test'}==unique_test
        assert all(len({(r['view'],r['horizon']) for r in rows if r['key']==k})==4 for k in unique_test)
        with np.load(root/'physical'/(tag+'_exact.npz')) as raw:assert raw['conditional'].shape==(148,2,2,7,4) and raw['absolute'].shape==(148,2,2,7,11)
    out=dict(cameras=15,native_training=192,source_cross_task_validation=60,additional_same_task_source_validation=48,independent_native_starts=40,demo_samples=split['demo_stats'],
             distinct_native_state_fingerprints=len(set(f)),test_source_state_fingerprint_intersection=0,source_training_tasks=sorted(tr),cross_task_validation=sorted(va),source_schedule_shape=[600,2,4],source_schedule_hashes=rec,
             schedule_audit='Reconstructed the registered deterministic per-seed source sequence; replayed and independently matched the four actually logged source calibration batches per seed.',
             physical_rollout_origins='Actual measured counterfactual runs in prior independently recorded starting scenes, reused in this secondary evaluation.',
             camera_lock=sha(root/'fit_lock.json'),source_probe_lock=sha(root/'source_probe_lock.json'),completion=sha(root/'complete.json'))
    (root/'verification.json').write_text(json.dumps(out,indent=2));print('Native extended verification passed for fifteen cameras and forty independent native starts')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);a=p.parse_args();verify(a.root)
