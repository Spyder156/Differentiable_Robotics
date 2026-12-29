"""Seal the future layouts and frozen recovery credit policy before simulating any case."""
import hashlib,json,shutil,sys,time
from pathlib import Path

def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def dump(path,data):
    tmp=path.with_suffix('.part');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)

def run(b):
    old=b/'evidence';study=b/'encoder_ablation/recovery_replication';r=study/'inputs';r.mkdir(parents=True,exist_ok=True);(r/'recovery/refs').mkdir(parents=True,exist_ok=True)
    if (study/'protocol.json').exists():return
    code=Path(__file__).parent
    for src,dst in [(old/'protocol.json',r/'protocol.json'),(old/'recovery/protocol.json',r/'recovery/protocol.json'),(old/'recovery/reference_matcher.py',r/'recovery/reference_matcher.py')]:shutil.copyfile(src,dst)
    for p in (old/'recovery/refs').glob('*.npz'):shutil.copyfile(p,r/'recovery/refs'/p.name)
    for files in ('collect.py','recovery_native.py'):
        (r/'code').mkdir(exist_ok=True);shutil.copyfile(old/'code'/files,r/'code'/files)
        assert sha(r/'code'/files)==sha(code.parent/'overnight_evidence'/files)
    physical=json.loads((r/'protocol.json').read_text());original=json.loads((r/'recovery/protocol.json').read_text());prior=[json.loads(x) for x in (old/'recovery/manifest.jsonl').read_text().splitlines()]
    rows=[];test={23,47};prior_set={v['init'] for v in prior};assert not test & prior_set
    for name,meta in original['tasks'].items():
        assert int(meta['source_case'].rsplit('_',1)[-1]) not in test
        assert sha(r/'recovery/refs'/(name+'.npz'))==meta['ref_sha']
        for init in sorted(test):
            group=f'{name}_i{init}';seed=int(hashlib.sha256(('outcome-recovery/'+group).encode()).hexdigest()[:8],16)
            for mode in physical['modes']:
                rows.append(dict(id=f'{group}_{mode}',group=group,task_name=name,init=init,mode=mode,seed=seed,split='replication',case=meta['source_case'],target_idx=meta['target_idx'],heldout=meta['heldout']))
    assert len(rows)==90
    # One fixed case per instruction stratum/mode, before any new native outcome.
    live=[]
    for held in (False,True):
        for mode in ('nominal','offset_far','slip'):
            v=min((v for v in rows if v['heldout']==held and v['mode']==mode),key=lambda v:hashlib.sha256(('recovery-online-v1/'+v['id']).encode()).hexdigest())
            live.append(v['id'])
    (study/'cases.jsonl').write_text(''.join(json.dumps(v)+'\n' for v in rows))
    parents=json.loads((study/'model_hashes.json').read_text());assert len(parents['weights'])==12 and len(parents['source_scores'])==12
    ph=code/'simulate.py';sc=code/'infer.py'
    protocol=dict(utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),case_sha=sha(study/'cases.jsonl'),weight_registry_sha=sha(study/'model_hashes.json'),case_count=90,native_future_count=180,live_rows=live,live_arms=['turn/adapted/positive','direct/adapted/positive'],prior_calibration_and_utility_layouts=sorted(prior_set),official_layouts=[23,47],source_reference_layouts=sorted({int(v['source_case'].rsplit('_',1)[-1]) for v in original['tasks'].values()}),parent_protocol=sha(code.parent/'overnight_recovery_credit/protocol.json'),sources={str(p.relative_to(r)):sha(p) for p in r.rglob('*') if p.is_file()},
       online='Preselected six cases across six familiar/heldout and perturbation strata, each live gate rerun separately using actual 20 external images and q, actual previous commands, ticks and instruction transmitted at the original measurement instant. Online commands and goal compared to its independently executed matching branch. Score equality assessed independently against sealed pre-branch decisions; retain every mismatch.',
       gate='No fitting. Use all 12 source-fitted checkpoints, original float32 ACT mixer and scalar direct/turn readout, original deterministic camera microbatch, old source ensemble median and zero cut (>). Test groups all, six trained and three untrained instructions. Primary paired ensemble turn vs direct and stratified matched random by task×mode, clustering by instruction. Carry/retry branches are actual independent native executions under identical original stored command prefix. Early terminal opportunities explicitly retained and flagged. No native state/hidden target to gate. No changes based on test.',
       timing='The source-calibrated decision and privileged source reference annotation are reused per instruction; live recovery aligns its single reference to the current image with unchanged appearance matching. Does not establish autonomous discovery of the decision opportunity.',
       simulator=sha(ph),inference=sha(sc))
    dump(study/'protocol.json',protocol)
if __name__=='__main__':run(Path(sys.argv[1]))
