"""Bind the measured embedding viewer to the original scored rollout archives."""
import json
import os
from pathlib import Path

import numpy as np

from benchmark.geometry_view import assemble, sha


def read(path):
    return json.loads(path.read_text())


def entry(root, family, cohort, layout):
    cid=f"spatial_t00_i{layout}"
    if family=="ACT":
        raw=root/"act/runs"/cohort/"geometry_return/40000"/(cid+".npz")
        trace=root/"act/profiles/geometry_trace"/cohort/(cid+".npz")
        camera=trace
    else:
        raw=root/"pi/native/trials/geometry_return/step002048"/(cid+".npz")
        folder=root/"pi/native/gallery/geometry_return"
        trace=folder/(cid+".geometry.npz")
        camera=folder/(cid+".npz")
    if not all(p.is_file() for p in (raw,trace,camera,raw.with_suffix(".json"))):
        return
    receipt=read(raw.with_suffix(".json"))
    if family=="ACT":
        if not trace.with_suffix(".json").is_file():
            return
        side=read(trace.with_suffix(".json"))
        if (side["raw_sha256"]!=receipt["raw_sha256"] or side["checkpoint_sha256"]!=receipt["checkpoint_sha256"]
                or side["trace_sha256"]!=sha(trace)):
            raise ValueError("ACT geometry trace identity mismatch")
        with np.load(trace,allow_pickle=False) as z, np.load(raw,allow_pickle=False) as d:
            states=z["states3"]
            diffs=np.diff(states,axis=1)
            norms=np.linalg.norm(diffs,axis=-1)
            directions=diffs/np.maximum(norms[:,:,None],1e-12)
            expected=(directions[:,1]-directions[:,0])*(norms.min(1)>1e-6)[:,None]
            np.testing.assert_allclose(z["signed_turn"],expected,rtol=1e-4,atol=1e-5)
            np.testing.assert_array_equal(z["current_state"],states[:,-1])
            np.testing.assert_array_equal(z["launch"],d["launch"])
            np.testing.assert_array_equal(z["action"],d["action"])
        keys=dict(state_key="current_state",state_ticks_key="ticks",turn_key="signed_turn",turn_ticks_key="ticks",
                  launch_key="launch",command_key="action",camera_key="rgb",camera_ticks_key="camera_ticks")
        width=512
    else:
        if receipt.get("geometry_sha256")!=sha(trace) or receipt.get("gallery_sha256")!=sha(camera):
            raise ValueError("π0.5 geometry or camera differs from scored receipt")
        with np.load(trace,allow_pickle=False) as z, np.load(raw,allow_pickle=False) as d:
            np.testing.assert_array_equal(z["open_tick"],d["launch_tick"])
            if "signed_turn" not in z.files or not len(z["signed_turn"]):
                return
        keys=dict(state_key="prefix",state_ticks_key="open_tick",turn_key="signed_turn",turn_ticks_key="decision_tick",
                  launch_key="launch_tick",command_key="a",camera_key="rgb",camera_ticks_key="ticks")
        width=2048
    if sha(raw)!=receipt["raw_sha256"]:
        raise ValueError("Physical trial verification failed")
    report=root/"report"
    if family=="ACT":
        axes=root/"act/profiles/source_axes_40000.npz"
        if axes.is_file() and axes.with_suffix(".json").is_file():
            fitted=read(axes.with_suffix(".json"))
            if fitted["checkpoint_sha256"]!=receipt["checkpoint_sha256"] or fitted["sha256"]!=sha(axes):
                raise ValueError("Source-only axes do not match the held checkpoint")
            keys.update(source_axes=os.path.relpath(axes,report),source_axes_sha256=fitted["sha256"])
    return dict(family=family,case_id=cid,label=f"{family} · {'fixed timing' if cohort=='geometry_fixed10' else 'motion timing'} · layout {layout}",
                width=width,success=int(receipt["success"]),instruction="Pick up the black bowl between the plate and the ramekin and place it on the plate",
                checkpoint_sha256=receipt["checkpoint_sha256"],trace=os.path.relpath(trace,report),
                camera=os.path.relpath(camera,report),raw=os.path.relpath(raw,report),raw_sha256=receipt["raw_sha256"],
                camera_sha256=sha(camera),trace_sha256=sha(trace),**keys)


def update(root):
    verified=[]
    for family,cohort in (("ACT","held"),("ACT","geometry_fixed10"),("π0.5","held")):
        pair=[entry(root,family,cohort,layout) for layout in (17,43)]
        if all(pair):
            if pair[0]["checkpoint_sha256"]!=pair[1]["checkpoint_sha256"]:
                raise ValueError("Two layouts must use the same frozen weights")
            verified.extend(pair)
    if not verified:
        return
    out=root/"report/geometry_catalog.json"
    value=dict(recordings=verified)
    if out.is_file() and read(out)==value and (out.parent/"geometry.html").exists():
        return
    out.write_text(json.dumps(value,indent=2)+"\n")
    assemble(out,out.parent/"geometry.html")
