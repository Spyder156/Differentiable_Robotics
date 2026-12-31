"""Fit on equal numbers of physical scenes under regular or corrected geometric timing."""
import torch
from extensions import EXT
from fit import load
from iteration import load_iteration,paired_fit
from queue_protocol import QROOT,roster
from register import sha


def fit():
    torch.set_num_threads(1)
    x,g,*_=load('fit')
    fixed=load_iteration('on_source',return_ids=True)
    geo=load_iteration('train',directory=QROOT,roster=roster,return_ids=True)
    v,vg,groups=load_iteration('validation',directory=QROOT,roster=roster)
    common=sorted(set(fixed[3])&set(geo[3]));assert common
    arms=[]
    for key,data in [('coverage_fixed',fixed),('coverage_geom',geo)]:
        idx=[data[3].index(k) for k in common];arms.append((key,data[0][idx],data[1][idx]))
    paired_fit(x,g,arms,v,vg,groups,QROOT,dict(registration=sha(QROOT/'protocol.json'),common_source=common,
        fixed_source=sha(EXT/'on_source_verified.json'),geometric_source=sha(QROOT/'train_verified.json'),
        validation=sha(QROOT/'validation_verified.json'),original_rows=len(g),common_rows=len(common),new_val_rows=len(vg)))

if __name__=='__main__':fit()
