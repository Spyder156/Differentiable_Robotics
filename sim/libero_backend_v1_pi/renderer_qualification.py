"""Replay one sealed source tape under independent official renderings without a policy."""
import gzip
import hashlib
import json
import os
from pathlib import Path

import numpy as np

from paired_scene import diagnostics, hexdigest, reset_scene


ROOT = Path(os.environ["FULL_PI_ROOT"])
CASE = "goal_t00_i13"
REPLICAS = 6
CONTROLS = 30


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    source = (ROOT / "code/sim_server.py").read_text()
    helpers = {}
    exec(compile(source[:source.index("bench = benchmark.get_benchmark_dict()")], "official_sim_helpers", "exec"), helpers)
    bench = helpers["benchmark"].get_benchmark_dict()
    data_root = ROOT / "native/renderer_qualification"
    original = data_root / "original.summary.npz"
    case_record = json.loads((data_root / "original.json").read_text())
    assert case_record["compact_sha256"] == sha(original)
    with np.load(original, allow_pickle=False) as d:
        actions = d["a"][:CONTROLS].copy()
        original_q = d["q"][:CONTROLS+1].copy()
        original_short = {int(t): r.copy() for t, r in zip(d["photo_ticks"],d["photos"]) if int(t) <= CONTROLS}
    assert case_record["case"]["id"] == CASE and len(actions) == CONTROLS
    canonical_file = ROOT / "native/scenes_v2" / CASE / "first_stereo.npz"
    with np.load(canonical_file, allow_pickle=False) as d:
        canonical = d["images"]
        official = json.loads(str(d["physical"]))
    reference_state = None
    reference_directory = None
    results = []
    for replicate in range(REPLICAS):
        env = None
        try:
            for suite, tid, layout in (("spatial", 0, 21), ("goal", 0, 13)):
                if env is not None:
                    env.close()
                import random
                random.seed(0); np.random.seed(0)
                suite_name = helpers["SUITES"][suite]
                ts = bench[suite_name]()
                task = ts.get_task(tid)
                bddl = os.path.join(helpers["get_libero_path"]("bddl_files"), task.problem_folder, task.bddl_file)
                env = helpers["OffScreenRenderEnv"](bddl_file_name=bddl, camera_heights=256, camera_widths=256)
                obs, record = reset_scene(env, suite, tid, layout, ts.get_task_init_states(tid)[layout])
                stages = [diagnostics(env,record)["physics"]]
                for _ in range(10):
                    obs, _, _, _ = env.step([0.0]*6+[-1.0])
                    stages.append(diagnostics(env,record)["physics"])
            actual_appearance = diagnostics(env, record)
            physical, q_rows, frames = [], [], []
            for tick in range(CONTROLS+1):
                f,q,w = helpers["obs_pack"](obs)
                physical.append(diagnostics(env,record)["physics"])
                q_rows.append(q.copy()); frames.append(np.stack((f,w)))
                if tick < CONTROLS:
                    obs, _, _, _ = env.step(actions[tick].astype(np.float64).tolist())
            frames = np.stack(frames); q_rows = np.stack(q_rows)
            initial = dict(**actual_appearance, q=hexdigest(q_rows[0]))
            assert initial == official
            assert np.array_equal(original_q, q_rows)
            if reference_state is not None:
                assert stages == reference_state[0] and physical == reference_state[1]
            else:
                reference_state = (stages, physical)
            out = data_root / f"replica{replicate}.npz"
            with out.with_suffix(".partial").open("wb") as stream:
                np.savez_compressed(stream, rgb=frames, q=q_rows, physics=physical, settle=stages, a=actions)
            out.with_suffix(".partial").replace(out)
            if reference_directory is None:
                reference_directory = out
            with np.load(reference_directory, allow_pickle=False) as ref:
                difference = np.abs(frames.astype(np.int16)-ref["rgb"].astype(np.int16))
            delta = np.abs(frames[0].astype(np.int16) - canonical.astype(np.int16))
            observed = {}
            for tick, short in original_short.items():
                rounded = frames[tick, :, ::4, ::4]
                observed[str(tick)] = np.abs(rounded.astype(np.int16)-short.astype(np.int16)).max(axis=(1,2,3)).tolist()
            results.append(dict(replica=replicate, raw=out.name, sha256=sha(out), original_q_equal=len(q_rows),
                                exact_step_physics=len(physical), common_prospective_t0=[hexdigest(x) for x in canonical],
                                actual_first_max=delta.max(axis=(1,2,3)).tolist(),
                                actual_first_pixels=np.any(delta!=0,axis=-1).sum(axis=(1,2)).tolist(),
                                raw_vs_replica0_max=difference.max(axis=(2,3,4)).tolist(),
                                raw_vs_replica0_pixels=np.any(difference!=0,axis=-1).sum(axis=(2,3)).tolist(),
                                original_64px_archive_comparison=observed))
        finally:
            if env is not None:
                env.close()
    result=dict(case=CASE,source_sha256=sha(original),original_case_receipt_sha256=sha(data_root/"original.json"),
                template_sha256=sha(canonical_file),actual_controls_per_replica=CONTROLS,
                simulator_resets=REPLICAS,policy_queries=0,endpoint_queries=0,replicas=results,
                canonical_first_stereo_policy_delivery="Counterfactual identity computed only. No actual policy is invoked.",
                scope="Independent qualification only; none of these paths enter fitting, held returns, recovery, or official scoring.")
    final = data_root/"verified.json"
    final.with_suffix(".partial").write_text(json.dumps(result,indent=2))
    final.with_suffix(".partial").replace(final)
    print(json.dumps([(r["actual_first_max"],r["actual_first_pixels"]) for r in results]),flush=True)


if __name__ == "__main__":
    main()
