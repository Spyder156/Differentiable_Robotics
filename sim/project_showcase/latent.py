"""Common display basis for actual contextual embeddings of one policy checkpoint."""
from pathlib import Path

import numpy as np


def fit(paths):
    """Fit a frame-weighted PCA on the specified recordings, preserving its signs."""
    scatter = None
    first = None
    count = 0
    checkpoint = None
    for path in sorted(map(Path, paths)):
        with np.load(path, allow_pickle=False) as run:
            sha = str(run["model_sha"])
            if checkpoint is not None and sha != checkpoint:
                raise ValueError("Display coordinates must come from a single checkpoint")
            checkpoint = sha
            x = run["latent"].astype(np.float64)
        if x.ndim != 2 or not np.isfinite(x).all():
            raise ValueError(f"Invalid latent in {path}")
        if first is None:
            first = np.zeros(x.shape[1])
            scatter = np.zeros((x.shape[1], x.shape[1]))
        count += len(x)
        first += x.sum(axis=0)
        scatter += x.T @ x
    if count < 5:
        raise ValueError("At least five saved observations are required")
    mean = first / count
    eig, vectors = np.linalg.eigh(scatter - count * np.outer(mean, mean))
    eig = np.maximum(0, eig)
    basis = vectors[:, -4:][:, ::-1].T.copy()
    for row in basis:
        if row[np.argmax(np.abs(row))] < 0:
            row *= -1
    return mean, basis, eig[-4:][::-1] / eig.sum()
