"""Compare evaluation reset object positions with original raw training-demo reset states."""
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import h5py
import numpy as np
import torch

ROOT=Path("/workspace/fair_flow")
INIT=Path("/opt/aktok_recovery_sim/LIBERO/libero/libero/init_files")


def free_xy(model):
    # Flattened native simulator state is time, then qpos. Each free joint contributes seven qpos.
    start=1;indices=[];names=[]
    for joint in ET.fromstring(model).find("worldbody").iter():
        if joint.tag not in ("joint","freejoint"):continue
        kind="free" if joint.tag=="freejoint" else joint.get("type","hinge")
        if kind=="free":
            names.append(joint.get("name"));indices.append((start,start+1))
        start+={"free":7,"ball":4}.get(kind,1)
    return names,np.array(indices)


def main():
    receipts=json.loads((ROOT/"source_clock_receipt.json").read_text())["records"]
    splits={r["id"]:r["split"] for r in json.loads((ROOT/"episodes.json").read_text())}
    cases=[]
    for path in sorted((ROOT/"source_clock").glob("*.hdf5")):
        known=[r for r in receipts if Path(r["raw_file"]).name==path.name and splits[r["source_episode"]]=="train"]
        assert known
        official=next(INIT.rglob(path.name.removesuffix("_demo.hdf5")+".pruned_init"))
        # The native simulator loads these installation-provided official LIBERO initialization arrays.
        initial=torch.load(official,map_location="cpu",weights_only=False)
        with h5py.File(path) as file:
            demos=file["data"];expected=None;scenes=[];ids=[]
            for r in known:
                g=demos[r["raw_demo"]];names,columns=free_xy(g.attrs["model_file"])
                if expected is None:expected=names;xy=columns
                assert names==expected and np.array_equal(xy,columns)
                scenes.append(np.asarray(g.attrs["init_state"])[xy]);ids.append(r["source_episode"])
            raw=np.stack(scenes)
            for layout in (18,34):
                pos=np.asarray(initial[layout])[xy]
                lengths=np.linalg.norm(raw-pos[None],axis=-1)
                worst=lengths.max(-1);closest=int(worst.argmin())
                cases.append(dict(raw=path.name,task=known[0]["task"],layout=layout,matched_training_demos=len(raw),
                                  objects=names,closest_source_episode=ids[closest],
                                  nearest_all_object_xy_max_m=float(worst.min()),
                                  scenes_equal_within_1mm=int((worst<.001).sum()),
                                  target_objects_all_equal_to_a_demo=bool(np.any(worst<1e-6))))
    result=dict(scope="The three source files in the original timebase audit only. Uses free-joint object xy reset positions; no rollout outcomes or held-back replication layouts inspected.",cases=cases)
    (ROOT/"layout_audit.json").write_text(json.dumps(result,indent=2)+"\n")
    print([(r["raw"],r["layout"],round(1000*r["nearest_all_object_xy_max_m"],2)) for r in cases])


if __name__=="__main__":main()

