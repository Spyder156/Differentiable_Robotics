"""Certify historical teacher actions on the current simulator and camera renderer."""
import hashlib
import json
from pathlib import Path

import numpy as np

from benchmark.rollin import digest


def signature(sim, obs):
    return [sim.fingerprint(), *(digest(obs[k]) for k in ("img","wrist","state"))]


def run_tape(sim, row, tape):
    obs = sim.fresh_reset(row["suite"],row["task"],row["layout"])
    start = signature(sim,obs)
    cuts = {int(c) for c in tape["cuts"]}
    at = {}
    for tick, action in enumerate(tape["actions"]):
        if obs.get("done",False):
            raise ValueError(f"Teacher finished early at {tick}")
        if tick in cuts:
            at[tick] = dict(signature=signature(sim,obs),q=np.asarray(obs["state"]).copy().tolist())
        obs = sim.step(action)
    flags = sim.replay_goals([])["flags"][-1]
    if not obs.get("done",False) or not flags or not all(flags) or set(at)!=cuts:
        raise ValueError("Original tape did not reproduce its registered task completion")
    for j, c in enumerate(tape["cuts"]):
        np.testing.assert_array_equal(at[int(c)]["q"],tape["q"][j])
    return dict(initial=start,at=at,final=signature(sim,obs),terminal_flags=[bool(v) for v in flags])


def certify(sim, bank, destination, selected=None):
    bank, destination = Path(bank).resolve(), Path(destination).resolve()
    if destination==bank:
        raise ValueError("Worker certification must preserve the historical bank")
    destination.mkdir(parents=True,exist_ok=True)
    source = json.loads((bank/"manifest.json").read_text())
    rows = []
    failures = []
    for row in source["eligible"]:
        if selected is not None and row["case_id"] not in selected:
            continue
        origin=bank/(row["case_id"]+".npz")
        if hashlib.sha256(origin.read_bytes()).hexdigest()!=row["tape_sha256"]:
            raise ValueError(f"Historical tape changed for {row['case_id']}")
        with np.load(origin,allow_pickle=False) as old:
            tape={k:old[k] for k in old.files}
        try:
            first = run_tape(sim,row,tape)
            second = run_tape(sim,row,tape)
            if first!=second:
                raise ValueError("Two fresh resets did not reproduce identical states and camera hashes")
        except (AssertionError,ValueError) as error:
            failures.append(dict(case_id=row["case_id"],reason=str(error)))
            continue
        receipt = dict(old_initial=tape["initial"].tolist(),old_final=tape["final"].tolist(),
                       old_handoffs={int(c):[str(tape["front"][j]),str(tape["wrist"][j])]
                                     for j,c in enumerate(tape["cuts"])},replays=2,new=first)
        (destination/(row["case_id"]+".json")).write_text(json.dumps(receipt,indent=2)+"\n")
        tape.update(initial=first["initial"],final=first["final"],
                    front=[first["at"][int(c)]["signature"][1] for c in tape["cuts"]],
                    wrist=[first["at"][int(c)]["signature"][2] for c in tape["cuts"]])
        out=destination/(row["case_id"]+".npz")
        with out.open("wb") as stream:
            np.savez_compressed(stream,**tape)
        rows.append(dict(row,historical_tape_sha256=row["tape_sha256"],
                         tape_sha256=hashlib.sha256(out.read_bytes()).hexdigest()))
    manifest=dict(source,eligible=rows,failed_qualifications=failures,
                  historical_manifest_sha256=hashlib.sha256((bank/"manifest.json").read_bytes()).hexdigest())
    (destination/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    return manifest
