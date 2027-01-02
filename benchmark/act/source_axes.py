"""Fit display axes on training starts using the recorded pre-mixer ACT states."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from model import Policy
from benchmark.act.neutral_score import sha


def read(path):
    return json.loads(path.read_text())


def fit(root, milestone):
    torch.set_num_threads(2)
    checkpoint = root/"models"/f"geometry_return_{milestone}.pt"
    version = sha(checkpoint)
    assert version == read(checkpoint.with_suffix(".json"))["sha256"]
    model = Policy("geometry_return", "cpu").eval()
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True)["state"])
    folder = root/"runs/source/geometry_return"/str(milestone)
    paths = sorted(folder.glob("*.npz"))
    assert len(paths) == 40
    samples, evidence = [], {}
    with torch.inference_mode():
        for path in paths:
            meta = read(path.with_suffix(".json"))
            digest = sha(path)
            assert digest == meta["raw_sha256"] and meta["role"] == "source"
            with np.load(path,allow_pickle=False) as d:
                opening = d["launch"]
                inputs = torch.from_numpy(d["body"][np.maximum(opening[:,None]+np.arange(-4,1),0)])
                samples.append(model.states(inputs,route=True)[:,-1].numpy().astype("d"))
            evidence[meta["case_id"]] = digest
    X = np.concatenate(samples)
    center = X.mean(axis=0)
    X -= center
    values, directions = np.linalg.eigh(X.T @ X)
    basis = directions[:,-4:][:,::-1].copy()
    for j in range(4):
        if basis[np.abs(basis[:,j]).argmax(),j] < 0:
            basis[:,j] *= -1
    expected = values[-4:][::-1]
    np.testing.assert_allclose((X@basis).var(axis=0)*len(X), expected, rtol=1e-8)
    path = root/"profiles"/f"source_axes_{milestone}.npz"
    np.savez(path, center=center, axes=basis)
    rec = dict(checkpoint_sha256=version, sha256=sha(path), source_episodes=len(paths),
               source_openings=len(X), source_variance_percent=(100*expected/values.sum()).tolist(),
               source_raw_sha256=evidence,
               assignment="Final checkpoint applied to all logged source histories; no held state used to choose axes")
    path.with_suffix(".json").write_text(json.dumps(rec, indent=2)+"\n")
    print(len(X), "source openings", rec["source_variance_percent"])


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root",type=Path)
    parser.add_argument("milestone",type=int)
    args=parser.parse_args()
    fit(args.root,args.milestone)
