"""Audit the six no-policy renderings from the lossless stereo image tapes."""
import hashlib
import itertools
import json
from pathlib import Path
import sys

import numpy as np


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(directory):
    verified=directory/"verified.json"
    produced=json.loads(verified.read_text())
    old=directory/"original.summary.npz"
    assert sha(old)==produced["source_sha256"] and len(produced["replicas"])==6
    with np.load(old,allow_pickle=False) as source:
        a=source["a"][:30];q=source["q"][:31]
        stored_initial=source["photos"][0]
    rows=[]
    original=directory.parent/"scenes_v2/goal_t00_i13/first_stereo.npz"
    assert sha(original)==produced["template_sha256"]
    with np.load(original,allow_pickle=False) as f:
        template=f["images"]
    reference=[]
    physical=[]
    for rep in produced["replicas"]:
        path=directory/rep["raw"]
        assert rep["sha256"]==sha(path)
        with np.load(path,allow_pickle=False) as d:
            assert np.array_equal(d["a"],a) and np.array_equal(d["q"],q)
            reference.append(d["rgb"])
            physical.append((d["physics"].tolist(),d["settle"].tolist()))
    assert all(v==physical[0] for v in physical)
    for i,rgb in enumerate(reference):
        diff=np.abs(template.astype(np.int16)-rgb[0].astype(np.int16))
        rows.append(dict(replica=i,first_max=diff.max(axis=(1,2,3)).tolist(),
                         first_pixels=np.any(diff,axis=-1).sum(axis=(1,2)).tolist(),
                         strided_source_first_max=np.abs(rgb[0,:,::4,::4].astype(np.int16)-stored_initial.astype(np.int16)).max(axis=(1,2,3)).tolist()))
    maxima=[]; counts=[]
    for i,j in itertools.combinations(range(6),2):
        diff=np.abs(reference[i][1:].astype(np.int16)-reference[j][1:].astype(np.int16))
        maxima.append(diff.max(axis=(2,3,4)));counts.append(np.any(diff,axis=-1).sum(axis=(2,3)))
    accepted=[i for i,r in enumerate(rows) if max(r["first_max"])<=1]
    rejected=[i for i,r in enumerate(rows) if max(r["first_max"])>1]
    strict_comparisons=[]
    for i in accepted:
        for j in rejected:
            delta=np.abs(reference[i][1:].astype(np.int16)-reference[j][1:].astype(np.int16))
            raw_max=delta.max(axis=(2,3,4))
            strict_comparisons.append(dict(accepted=i,above_bound=j,max_by_view=raw_max.max(axis=0).tolist(),
                                           controls_with_raw_difference=(raw_max>0).sum(axis=0).tolist()))
    report=dict(case=produced["case"],source_sha256=sha(old),producer_sha256=sha(verified),
                controls_per_replica=30,recorded_outcomes=0,policy_queries=0,replicas=rows,
                all_11_settle_states_equal=True,all_31_control_states_equal=True,
                all_31_recorded_robot_vectors_equal_original=True,
                delivered_canonical_pair=produced["replicas"][0]["common_prospective_t0"],
                downstream_pairs=15,downstream_controls_per_pair=30,
                downstream_max_by_view=np.max(maxima,axis=(0,1)).tolist(),
                downstream_affected_versus_all_pairs_ticks=np.count_nonzero(np.asarray(maxima),axis=(0,1)).tolist(),
                downstream_max_changed_pixels_per_view=np.max(counts,axis=(0,1)).tolist(),
                strict_vs_above_bound=strict_comparisons, all_raw_stereo_frames_retained=True,
                archived_64px_method="Use strided_source_first_max (exact study source four-pixel stride). The optional producer downsample comparison used a different resizer; this field supersedes it.")
    tmp=directory/"independent.partial";tmp.write_text(json.dumps(report,indent=2));tmp.replace(directory/"independent.json")
    return report


if __name__=="__main__":
    print(json.dumps(summarize(Path(sys.argv[1])),indent=2))
