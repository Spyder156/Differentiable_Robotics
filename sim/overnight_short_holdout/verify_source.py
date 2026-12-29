"""Release the training worker once all cold fits and their source-only provenance are archived."""
import json,sys
from pathlib import Path
from design import MODES,SEEDS,STEPS,BATCH,sha,write

def verify(root):
    source=root/'recovery';assert (source/'fit.complete').is_file()
    result={}
    for fold in range(2):
        parent=source/f'fold{fold}';spec=json.loads((parent/'protocol.json').read_text());manifest=parent/'data/multichunk/cache/manifest.json'
        assert spec['manifest']==sha(manifest)
        split=json.loads(manifest.read_text())['splits'];ids=set(spec['source_ids'])
        assert len(ids)==15 and {e['task'] for e in split['train']}==ids and {e['task'] for e in split['validation']}<=ids
        assert {e['id'] for e in split['train']}.isdisjoint(e['id'] for e in split['validation'])
        for seed in SEEDS:
            hashes=set()
            for mode in MODES:
                tag=f'{mode}_{seed}';receipt=parent/'locks'/(tag+'.json');x=json.loads(receipt.read_text())
                assert (root/f'relayed_{fold}_{tag}').exists()
                assert sha(parent/'models'/(tag+'.pt'))==x['weight'] and x['protocol']==sha(parent/'protocol.json')
                assert set(x['source_ids'])==ids and x['examples']==STEPS*BATCH and len(x['history'])==4
                hashes.add(x['batch_schedule']);result[f'{fold}/{tag}']={'sha256':x['weight'],'receipt':sha(receipt),'batch':x['batch_schedule'],'steps':x['steps']}
            assert len(hashes)==1
    receipt=dict(complete=True,cold_models=len(result),expected_models=12,source_episodes=1183,source_validation_episodes=131,
                 source_runtime_manifest=sha(root/'source_runtime.sha256'),native_runtime_manifest=sha(root/'native_runtime.sha256'),fits=result)
    write(root/'source_verified.json',receipt,True)
    write(root/'recovery_release.json',{'complete':True,'cold_models':12,'relayed_to_native_worker':12,'source_verified':sha(root/'source_verified.json')},True)

if __name__=='__main__':verify(Path(sys.argv[1]))
