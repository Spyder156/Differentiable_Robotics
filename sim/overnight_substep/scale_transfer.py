"""Measure whether one physical Jacobian predicts visual changes at another step size."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch


def write(path, value):
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
    tmp.replace(path)


def transfer(features, offsets, radii):
    deltas = features[1:].astype(np.float64) - features[:1].astype(np.float64)
    samples = deltas.reshape(len(radii), 26, -1)
    poses = offsets[1:].reshape(len(radii), 26, 3)
    jacobians = [(d[:3] - d[3:6]) / (2*r) for r,d in zip(radii, samples)]
    rows = {}
    for i, operator in enumerate(jacobians):
        for j, reference in enumerate(jacobians):
            measured = samples[j,6:]
            predicted = poses[j,6:] @ operator
            norm = np.linalg.norm(measured)
            normalization = np.linalg.norm(operator) * np.linalg.norm(reference)
            rows[f"{radii[i]}/{radii[j]}"] = dict(
                relative_error=float(np.linalg.norm(predicted-measured)/norm) if norm else None,
                operator_cosine=float(np.sum(operator*reference)/normalization) if normalization else None,
                measured_directions=int((np.linalg.norm(measured,axis=1)>0).sum()),
                relative_operator_change=float(np.linalg.norm(operator-reference)/np.linalg.norm(reference)) if np.any(reference) else None)
    return rows


@torch.inference_mode()
def run(root):
    sys.path.insert(0, str(root.parent/"inputs"))
    from grasp_state import Features
    src = root/"local_map"
    dest = root/"scale_transfer"
    dest.mkdir(exist_ok=True)
    parent = json.loads((src/"protocol.json").read_text())
    design = dict(scenes=parent["cases"], radii_m=parent["radii_m"],
        parent=hashlib.sha256((src/"protocol.json").read_bytes()).hexdigest(),
        source_program=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        comparison="After the equal-scale local-map study, reuse all eight scenes and all 4 radii. Fit a 3D-to-full-feature operator to six axial offsets at one scale, then evaluate twenty distinct diagonal directions at each other scale. Compare normalized errors and operator Frobenius cosine, first examining transfer from 0.5 mm to 0.1 mm on finely rendered object motion. Report all 16 scale pairs, both physical interventions, all three encoders and both render routes. Finite observations assess approximate scale consistency.")
    if (dest/"protocol.json").exists():
        assert json.loads((dest/"protocol.json").read_text())==design
    else:
        write(dest/"protocol.json", design)
    torch.set_float32_matmul_precision("highest")
    torch.set_num_threads(1)
    mu=torch.tensor([.485,.456,.406],device="cuda")[None,:,None,None]
    sd=torch.tensor([.229,.224,.225],device="cuda")[None,:,None,None]
    all_rows={}
    for arm in ("dino","static","ordered"):
        net=Features() if arm=="dino" else Features(root.parent/"weights"/(arm+".pt"),root.parent/"inputs/dinov2_base_config.json")
        net.eval().cuda()
        for scene in design["scenes"]:
            for subject in ("object","observer"):
                path=dest/f"{arm}_{subject}_{scene}.json"
                if not path.exists():
                    with np.load(src/f"{subject}_{scene}.npz") as f:
                        assert f["restored_scene"] and f["max_pose_error"] < 1e-8
                        offsets=f["offsets"]
                        records={}
                        for route in ("native","fine"):
                            frames=f[route].astype("f"); slabs=[]
                            for t in range(0,len(frames),8):
                                v=frames[t:t+8]; n=len(v)
                                if n<8:v=np.concatenate([v,np.repeat(v[-1:],8-n,axis=0)])
                                x=torch.from_numpy(v).permute(0,3,1,2).contiguous().cuda()/255
                                slabs.append(net((x-mu)/sd)[:n].float().cpu().numpy())
                            records[route]=transfer(np.concatenate(slabs),offsets,design["radii_m"])
                        write(path,records)
                data=json.loads(path.read_text())
                equal=json.loads((src/f"result_{arm}_{subject}_{scene}.json").read_text())
                for route,values in data.items():
                    for r in design["radii_m"]:
                        a,b=values[f"{r}/{r}"]["relative_error"],equal[route][str(r)]["relative_error"]
                        assert (a is None and b is None) or np.isclose(a,b,rtol=1e-8,atol=1e-10),(scene,arm,route,r,a,b)
                    target=all_rows.setdefault(f"{subject}/{arm}/{route}",{})
                    target[scene]=values
        del net; torch.cuda.empty_cache()
        print(arm,flush=True)
    summaries={}
    for key,cases in all_rows.items():
        out={}
        for pair in next(iter(cases.values())):
            metrics={}
            for metric in next(iter(cases.values()))[pair]:
                observed=[case[pair][metric] for case in cases.values() if case[pair][metric] is not None]
                metrics[metric]=float(np.mean(observed)) if observed else None
                metrics[metric+"_scenes"]=len(observed)
            out[pair]=metrics
        summaries[key]=out
    write(dest/"scores.json",dict(summary=summaries,scene_count=len(design["scenes"]),per_scene=all_rows))


if __name__=="__main__":
    run(Path(sys.argv[1]))
