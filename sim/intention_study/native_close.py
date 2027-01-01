"""Emit the authorized worker release only after all expected physical files and independent audits."""
import json,shutil,sys,time
from pathlib import Path
from native_mirror import H,save,sha

def main():
    n=H/'native';keys=('core','weight','return','supplement','no_prior','no_prior_confirmation');com=n/'physical.verified.json';stats=n/'same_case_summaries.json';viewer=n/'reader/verified.json';comp=n/'comparisons.json'
    while not all(p.exists() for p in (com,stats,viewer,comp,n/'reader/case_table.verified.json',n/'decoder_verification/verified.json',n/'no_prior/reader/verified.json',n/'no_prior_confirmation/reader/verified.json')):time.sleep(15)
    expected={k:json.loads((n/(k+'.manifest.json')).read_text()) for k in keys};total=sum(len(ids) for d in expected.values() for ids in d.values());assert total==3808 and json.loads(com.read_text())['physical_trials']==total
    for name,value in json.loads(com.read_text())['producer_files'].items():
        assert sha(n/'producer'/name)==value
    assert json.loads((n/'producer/core_worker_released.json').read_text())['enrolled']==2160
    for group,variants in expected.items():
        for tag,ids in variants.items():
            assert len(ids)==(16 if group=='no_prior' else 32 if group=='no_prior_confirmation' else 80)
            for cid,signature in ids.items():
                assert sha(n/'trials'/tag/(cid+'.npz'))==signature
                assert json.loads((n/'audit'/tag/(cid+'.json')).read_text())['file_sha256']==signature
    comparison=json.loads(comp.read_text());assert comparison['completed_80case_arms']==44 and comparison['completed_all_arms']==56 and len(json.loads(stats.read_text()))==56
    out=n/'code';out.mkdir(exist_ok=True);src=Path(__file__).parent;codes={}
    for p in sorted(src.glob('native*')):
        if p.is_file() and p.suffix in ('.py','.sh','.md'):
            q=out/p.name;shutil.copyfile(p,q);codes[p.name]=sha(q)
    save(out/'files.json',codes);artifacts=[com,stats,comp,viewer,n/'reader/case_table.verified.json',n/'no_prior/reader/verified.json',n/'decoder_verification/verified.json',n/'reader/index.html',n/'roster.json',n/'panels.json',n/'secondary.json',n/'supplement.json',n/'return_panels.json',n/'no_prior_confirmation/reader/verified.json',n/'no_prior_confirmation/roster.json',n/'no_prior_confirmation/verified.json',n/'no_prior/roster.json',n/'no_prior/verified.json',out/'files.json'];receipt=dict(worker=json.loads((H/'worker/receipt.json').read_text())['id'],expected=total,verified=total,physical_trajectories=total,matched_arms=56,counts={k:sum(map(len,v.values())) for k,v in expected.items()},source_sentinel=3,all_native_digests_match=True,artifacts={str(p.relative_to(n)):sha(p) for p in artifacts},utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()));save(H/'native.archived.json',receipt)
if __name__=='__main__':main()
