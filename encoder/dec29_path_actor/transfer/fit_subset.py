"""Run byte-identical main fitting code with a different enrolled source and validation manifest."""
import json,os,sys
from pathlib import Path
ROOT=Path('/workspace/aktok/dec29_path_actor')
TRANSFER=ROOT/'transfer'
sys.path.insert(0,str(ROOT/'code'))
import fit,study
def run(regime):
    reg=json.loads((TRANSFER/'protocol.json').read_text());base=json.loads((ROOT/'protocol.json').read_text())
    folder=TRANSFER/'regimes'/regime;inputdir=folder/'inputs';data=folder/'source'
    for p in (inputdir,data,folder/'models',folder/'logs'):p.mkdir(exist_ok=True)
    for rel in ('code','source/episodes'):
        target=ROOT/'code' if rel=='code' else Path('/workspace/dec29_source/episodes')
        p=folder/rel
        if not p.exists():p.symlink_to(target,target_is_directory=True)
    for n in base['inputs']:
        target=folder/'design.json' if n=='design.json' else ROOT/'inputs'/n
        if not (inputdir/n).exists():(inputdir/n).symlink_to(target)
    if not (data/'design.json').exists():(data/'design.json').symlink_to(folder/'design.json')
    assert study.sha(folder/'design.json')==reg['source_manifest'][regime]
    ns=dict(base);ns['inputs']={**base['inputs'],'design.json':reg['source_manifest'][regime]};ns['transfer']=study.sha(TRANSFER/'protocol.json');ns['regime']=regime
    if (folder/'protocol.json').exists():assert json.loads((folder/'protocol.json').read_text())==ns
    else:study.dump(folder/'protocol.json',ns)
    fit.ROOT=study.ROOT=folder;fit.DATA=data;fit.main()
if __name__=='__main__':
    for r in ('quarter','half'):run(r)
