"""Verify both complete fit regimes, their source schedule, causal parity and archived scientific outputs."""
import argparse
import hashlib
import json
import platform
from pathlib import Path


def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for c in iter(lambda:f.read(1<<20),b''):h.update(c)
    return h.hexdigest()


def verify(root):
    programs=('model.py','train.py','audit.py','credit_audit.py','example.py')
    receipt={'code':{x:sha(Path(__file__).with_name(x)) for x in programs},'regimes':{}}
    for study,steps in ((root,1800),(root/'mature',18000)):
        models={};pairs={}
        for seed in (11,22,33):
            for method in ('fixed','direct','turn'):
                key=f'{method}_{seed}';p=study/'models'/(key+'.pt');r=json.loads(p.with_suffix('.json').read_text())
                assert r['mode']==method and r['seed']==seed and r['updates']==steps and r['sha256']==sha(p)
                assert r['model']==receipt['code']['model.py'] and r['training']==receipt['code']['train.py']
                assert r['source']['train']['episodes']==1183 and r['source']['validation']['ticks']==17438
                assert r['source']['train']['tasks']==list(range(10,40))
                pair=(r['schedule'],r['initial'])
                if seed in pairs:assert pair==pairs[seed]
                pairs[seed]=pair
                m=study/'credit_audit'/(key+'.json');g=json.loads(m.read_text());assert g['weights']==r['sha256']
                assert g['arrays_sha256']==sha(m.with_suffix('.npz'))
                models[key]={'weights':r['sha256'],'receipt':sha(p.with_suffix('.json')),'credit_audit':sha(m)}
        assert len(json.loads((study/'fit.complete').read_text())['models'])==9
        a=json.loads((study/'audit/summary.json').read_text())
        assert a['seeds']==[11,22,33] and a['windows']==810 and a['rows_sha256']==sha(study/'audit/heldout_rows.npz')
        assert set(a['parity'])==set(models)
        assert all(not case['query_mismatches'] for case in a['parity'].values())
        receipt['regimes'][str(steps)]={'models':models,'paired_seeds':pairs,'heldout_evidence':sha(study/'audit/summary.json'),
            'training_log':sha(study/'fit.log'),'example':sha(study/'example.json'),'findings':sha(study/'findings.json')}
    assert receipt['regimes']['1800']['paired_seeds'][11][1]==receipt['regimes']['18000']['paired_seeds'][11][1]
    assert json.loads((root/'reader_verified.json').read_text())['sha256']==sha(root/'replay.html')
    receipt['viewer_verification']='reader_verified.json independently identifies the current generated viewer. Native follow-ups may update it after training closes.'
    assets=root.parent/'matched_dual/worker/training_manifest.sha256'
    receipt['source_training_manifest']=sha(assets)
    source=root.parent/'overnight_physics/dualview/ordered'
    count=0
    for line in assets.read_text().splitlines():
        checksum,name=line.split(None,1);name=name.strip()
        if name.startswith('episodes/'):
            local=source/'source/data/ordered'/name
            count+=1
        elif name=='design.json':local=source/'source/design.json'
        elif name=='text_clip.npz':local=source/'inputs/text_clip.npz'
        else:raise ValueError(name)
        assert sha(local)==checksum,local
    assert count==1314
    receipt['source_record_count']=count
    receipt['fit_updates']=9*(1800+18000)
    (root/'training_verified.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print('Verified',len(receipt['regimes']),'regimes, 18 weight/receipt pairs,',receipt['fit_updates'],'optimizer updates.')


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);verify(p.parse_args().root)
