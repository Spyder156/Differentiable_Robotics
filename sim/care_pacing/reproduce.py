"""Refit all six heads from the compact archived source tables and verify tensor-level identity."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import torch
import fit
from register import ROOT,seal,sha


def reproduce(archive,source,out):
    with tempfile.TemporaryDirectory(prefix='care-pace-refit-')as d:
        temp=Path(d);data=temp/'source'
        for split in ('fit','validation'):
            original=source/split
            if (original/'release').is_dir():original=original/'release'
            here=data/split;here.mkdir(parents=True);(here/'release').symlink_to(original.resolve(),target_is_directory=True)
        for name in ('protocol.json','training_protocol.json','equal_update_protocol.json'):shutil.copyfile(archive/name,temp/name)
        fit.FORK=data
        fit.fit(temp)
        first=torch.load(archive/'heads.pt',map_location='cpu',weights_only=True)
        second=torch.load(temp/'heads.pt',map_location='cpu',weights_only=True)
        rows={}
        for k in first:
            a,b=first[k],second[k];state={s:bool(torch.equal(a['state'][s],b['state'][s]))for s in a['state']}
            rows[k]=dict(state=state,price_equal=a['price']==b['price'],mean_equal=bool(torch.equal(a['mean'],b['mean'])),
                 scale_equal=bool(torch.equal(a['scale'],b['scale'])))
            assert all(state.values())and all(v for n,v in rows[k].items()if n!='state'),k
        result=dict(models=rows,fit_report_exact=sha(archive/'fit.json')==sha(temp/'fit.json'),
             restaged_hash=sha(temp/'heads.pt'),source_hash=sha(archive/'heads.pt'),torch=str(torch.__version__))
        assert result['fit_report_exact']
        seal(out,result)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--archive',type=Path,default=ROOT);p.add_argument('--source',type=Path)
    p.add_argument('--out',type=Path);a=p.parse_args()
    reproduce(a.archive,a.source or a.archive/'training_data',a.out or a.archive/'refit_parity.json')
