"""Prepare and replay physically verified teacher prefixes for a separate return experiment."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


SOURCE_POLICY = "command_11_1800_fixed"
SOURCE_LAYOUT = 16
SUFFIX_LENGTHS = (5, 15, 35)


def digest(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def prepare(archive, destination):
    destination.mkdir(parents=True, exist_ok=True)
    paths = sorted((archive / "trials" / SOURCE_POLICY).glob("*_i16.npz"))
    if len(paths) != 40:
        raise ValueError("Expected one source layout for every registered instruction")
    index = []
    for path in paths:
        receipt = archive / "digests" / SOURCE_POLICY / path.with_suffix(".json").name
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        if sha != json.loads(receipt.read_text())["sha256"]:
            raise ValueError(f"Tape hash differs for {path}")
        with np.load(path, allow_pickle=False) as data:
            if int(data["layout"]) != SOURCE_LAYOUT or str(data["id"]) != path.stem:
                raise ValueError(f"Wrong source reset {path.stem}")
            if not data["goal"] or not data["clauses"][-1].all():
                continue
            acts = data["a"]
            # Require all three starts to be nonterminal on the same verified tape.
            if len(acts) <= max(SUFFIX_LENGTHS) or data["clauses"][:-1].all(axis=1).any():
                continue
            cuts = np.array([len(acts)-s for s in SUFFIX_LENGTHS], dtype=int)
            save = destination / path.name
            with save.open("wb") as stream:
                np.savez_compressed(stream, actions=acts, cuts=cuts, initial=data["initial"],
                                    final=data["final"], front=data["front"][cuts],
                                    wrist=data["wrist"][cuts], q=data["q"][cuts])
            index.append(dict(case_id=path.stem, suite=str(data["suite"]), task=int(data["task"]),
                              layout=SOURCE_LAYOUT, length=len(acts), source_sha256=sha,
                              tape_sha256=hashlib.sha256(save.read_bytes()).hexdigest()))
    manifest = dict(source=SOURCE_POLICY, source_layout=SOURCE_LAYOUT, suffixes=SUFFIX_LENGTHS,
                    eligible=index, total_candidate_instructions=len(paths))
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    return manifest


def replay(sim, folder, row, remaining, observe=None):
    """Return the public observation at control handoff. Optional observe gets each actual past action."""
    if remaining not in SUFFIX_LENGTHS or row["layout"] != SOURCE_LAYOUT:
        raise ValueError("Unregistered roll-in start")
    tape = folder / (row["case_id"]+".npz")
    if hashlib.sha256(tape.read_bytes()).hexdigest() != row["tape_sha256"]:
        raise ValueError("Roll-in archive changed")
    with np.load(tape, allow_pickle=False) as data:
        j = SUFFIX_LENGTHS.index(remaining)
        cut = int(data["cuts"][j])
        obs = sim.fresh_reset(row["suite"], row["task"], row["layout"])
        initial = [sim.fingerprint(), *(digest(obs[k]) for k in ("img", "wrist", "state"))]
        if initial != data["initial"].tolist():
            raise ValueError(f"Reset mismatch for {row['case_id']}")
        for a in data["actions"][:cut]:
            if observe is not None:
                observe(obs, a.copy())
            obs = sim.step(a)
            if obs.get("done", False):
                raise ValueError("Teacher finished before handing over")
        if digest(obs["img"]) != data["front"][j] or digest(obs["wrist"]) != data["wrist"][j]:
            raise ValueError("Camera mismatch at handoff")
        np.testing.assert_array_equal(obs["state"], data["q"][j])
        return obs, cut


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("archive", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    manifest = prepare(args.archive, args.output)
    print(f"Prepared {len(manifest['eligible'])} successful source tapes from 40 candidate instructions")
