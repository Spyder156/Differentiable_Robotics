"""Reuse one actually sampled official MJCF and official initial-state vector for each case."""
import fcntl
import gzip
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np


class RasterExhausted(RuntimeError):
    """The registered official reset replicas all exceeded the camera tolerance."""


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


def first_observation(env, record, front, wrist, q, stages, repeat):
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
    def resized(pair,size):
        return [hexdigest(np.asarray(Image.fromarray(v).resize((size,size),Image.Resampling.BILINEAR))) for v in pair]

    reference = supplied.astype(np.int16)
    capture_id = f"{os.getpid()}_{time.time_ns()}"
    draws = []
    retry_dir = root / "raster_attempts" / capture_id
    for number in range(1, 9):
        before = metrics["physics"]
        if number > 1:
            env, new_record, new_front, new_q, new_wrist, new_stages = repeat()
            assert record == new_record and q_sha == hexdigest(new_q) and new_stages == stages
            actual = np.stack((new_front, new_wrist))
        after = diagnostics(env, record)
        assert after == {key: metrics[key] for key in after}, (record, "Physics or appearance changed while rendering")
        diff = np.abs(actual.astype(np.int16) - reference)
        maximum = diff.max(axis=(1, 2, 3)).tolist()
        count = np.any(diff != 0, axis=-1).sum(axis=(1, 2)).tolist()
        draw = dict(number=number, physics_before=before, physics_after=after["physics"], settle_physics=stages,
                    raw_cameras=[hexdigest(x) for x in actual], pixel_max=maximum, differing_pixels=count)
        if max(maximum) > 1 or number > 1:
            retry_dir.mkdir(parents=True, exist_ok=True)
            sample = retry_dir / f"draw{number}.npz"
            with sample.with_suffix(".partial").open("wb") as stream:
                np.savez_compressed(stream, images=actual)
            sample.with_suffix(".partial").replace(sample)
            draw["file"] = sample.relative_to(root).as_posix()
            draw["sha256"] = hashlib.sha256(sample.read_bytes()).hexdigest()
        draws.append(draw)
        if max(maximum) <= 1:
            break
    metrics.update(raw_cameras=draws[-1]["raw_cameras"],delivered_cameras=[hexdigest(x) for x in supplied],
                   pixel_max=maximum,differing_pixels=count,q=q_sha,raster_draws=draws, raster_route="official_reset_and_ten_settles",
                   raw_224=resized(actual,224),raw_56=resized(actual,56),
                   delivered_224=resized(supplied,224),delivered_56=resized(supplied,56))
    if len(draws)>1:
        report=retry_dir/"attempts.json"
        report.with_suffix(".partial").write_text(json.dumps(metrics,indent=2))
        report.with_suffix(".partial").replace(report)
    if max(maximum)>1:
        raise RasterExhausted(str(report))
    joined=hashlib.sha256()
    for v in (metrics["physics"],q_sha,*metrics["delivered_cameras"]):
        joined.update(bytes.fromhex(v))
    metrics["matched_initial_sha256"]=joined.hexdigest()
    return supplied[0],supplied[1],metrics
