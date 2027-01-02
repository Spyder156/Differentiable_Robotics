"""Reuse one actually sampled official MJCF and official initial-state vector for each case."""
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np


def hexdigest(value):
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def frozen_xml(sample, suite, task, layout, official):
    root=Path(os.environ["FULL_PI_ROOT"])/"native/scenes_v2"/f"{suite}_t{task:02d}_i{layout:02d}"
    root.mkdir(parents=True,exist_ok=True)
    with (root/"scene.lock").open("a") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        receipt=root/"receipt.json"
        if not receipt.exists():
            material=sample.encode("utf-8")
            (root/"natural.xml.gz").write_bytes(gzip.compress(material,compresslevel=6,mtime=0))
            np.save(root/"official_init.npy",np.asarray(official),allow_pickle=False)
            r=dict(suite=suite,task=task,layout=layout,mjcf=hashlib.sha256(material).hexdigest(),
                   official_init=hexdigest(official))
            tmp=receipt.with_suffix(".tmp")
            tmp.write_text(json.dumps(r,indent=2));tmp.replace(receipt)
        record=json.loads(receipt.read_text())
        material=gzip.decompress((root/"natural.xml.gz").read_bytes())
        assert hashlib.sha256(material).hexdigest()==record["mjcf"]
        assert record["official_init"]==hexdigest(official)
    return material.decode("utf-8"),record


def reset_scene(env,suite,task,layout,official):
    records=[]
    def processor(sample):
        xml,record=frozen_xml(sample,suite,task,layout,official)
        records.append(record)
        return xml
    env.env.set_xml_processor(processor)
    env.seed(0)
    env.reset()
    assert len(records)>=1
    return env.set_init_state(official),records[-1]


def diagnostics(env,record):
    robot=env.robots[0]
    h=hashlib.sha256()
    for x in (env.get_sim_state(),env.sim.data.qacc_warmstart,env.sim.data.ctrl,
              robot.gripper.current_action,robot.controller.goal_pos,robot.controller.goal_ori):
        h.update(np.ascontiguousarray(x).tobytes())
    model=env.sim.model._model
    return dict(mjcf=record["mjcf"],official_init=record["official_init"],physics=h.hexdigest(),
                texture=hexdigest(model.tex_data),rgba=hexdigest(model.geom_rgba))


def first_observation(env, record, front, wrist, q):
    from PIL import Image

    metrics=diagnostics(env,record)
    root=Path(os.environ["FULL_PI_ROOT"])/"native/scenes_v2"/f"{record['suite']}_t{record['task']:02d}_i{record['layout']:02d}"
    actual=np.stack((front,wrist))
    image_file=root/"first_stereo.npz"
    q_sha=hexdigest(q)
    inputs=dict(**metrics,q=q_sha)
    with (root/"first.lock").open("a") as locked:
        fcntl.flock(locked,fcntl.LOCK_EX)
        if not image_file.exists():
            tmp=image_file.with_suffix(".partial")
            with tmp.open("wb") as stream:
                np.savez_compressed(stream,images=actual,physical=json.dumps(inputs))
            tmp.replace(image_file)
        with np.load(image_file,allow_pickle=False) as data:
            assert json.loads(str(data["physical"]))==inputs, (record,"Physical reset changed")
            supplied=data["images"].copy()
    diff=np.abs(actual.astype(np.int16)-supplied.astype(np.int16))
    maximum=diff.max(axis=(1,2,3)).tolist()
    count=np.any(diff!=0,axis=-1).sum(axis=(1,2)).tolist()
    def resized(pair,size):
        # Both official inputs are square; this is the released resize_with_pad pixel route.
        return [hexdigest(np.asarray(Image.fromarray(v).resize((size,size),Image.Resampling.BILINEAR))) for v in pair]
    metrics.update(raw_cameras=[hexdigest(x) for x in actual],delivered_cameras=[hexdigest(x) for x in supplied],
                   pixel_max=maximum,differing_pixels=count,q=q_sha,
                   raw_224=resized(actual,224),raw_56=resized(actual,56),
                   delivered_224=resized(supplied,224),delivered_56=resized(supplied,56))
    if max(maximum)>1:
        report=root/("mismatch_"+str(os.getpid())+".json")
        report.write_text(json.dumps(metrics,indent=2))
        raise ValueError("Native first stereo differed by more than the registered one intensity unit: "+str(report))
    joined=hashlib.sha256()
    for v in (metrics["physics"],q_sha,*metrics["delivered_cameras"]):
        joined.update(bytes.fromhex(v))
    metrics["matched_initial_sha256"]=joined.hexdigest()
    return supplied[0],supplied[1],metrics
