"""Render the native spatial output of the two archived encoders on aligned frames."""
import io
from pathlib import Path
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
import pyarrow.parquet as pq


def spatial_colors(features):
    flat = features.reshape(-1, features.shape[-1]).astype('float64')
    flat -= flat.mean(0)
    _, basis = np.linalg.eigh(flat.T @ flat)
    scores = flat @ basis[:, -3:][:, ::-1]
    lo, hi = np.percentile(scores, [1, 99], axis=0)
    return np.clip((scores-lo)/(hi-lo+1e-9), 0, 1).reshape(len(features), 4, 4, 3)


def main(root):
    folder = root/'walkthrough'
    with np.load(root/'data/heldout_feats_v1b/episode_000000.npz') as frozen, np.load(folder/'inputs/inertia_v1c_ep0.npz') as trained:
        assert np.array_equal(frozen['actions'], trained['actions'])
        dino = frozen['frozen'][:,768:].reshape(-1,4,4,768).astype('float32')
        inertia = trained['trained'][:,256:].reshape(-1,4,4,128)
        for t in range(1,len(dino)):
            dino[t] = .25*dino[t] + .75*dino[t-1]
        maps = [spatial_colors(dino), spatial_colors(inertia)]
    frames = pq.read_table(root/'data/libero_subset/data/chunk-000/episode_000000.parquet',columns=['image'])['image']
    assert len(frames)==len(inertia)
    fig, axes = plt.subplots(3,3,figsize=(8.8,8.3),layout='constrained')
    for row,t in enumerate([len(frames)//4,len(frames)//2,len(frames)-1]):
        axes[row,0].imshow(Image.open(io.BytesIO(frames[t].as_py()['bytes'])))
        axes[row,0].set_ylabel(f'Frame {t}')
        for j, colors in enumerate(maps,1):
            axes[row,j].imshow(colors[t],interpolation='nearest')
    for ax, name in zip(axes[0],['Camera','Smoothed DINO','INERTIA v1c · step 6000']):
        ax.set_title(name)
    for ax in axes.flat:
        ax.set(xticks=[],yticks=[])
    fig.suptitle('Spatial features on one LIBERO demonstration', fontsize=17)
    fig.supxlabel('Each tile is one pooled patch location. RGB encodes three feature PCs.\nEach encoder uses its own episode-wide color basis. CLS is excluded.',fontsize=10)
    out=folder/'figures'/'spatial-feature-images.png'
    out.parent.mkdir(parents=True,exist_ok=True)
    fig.savefig(out,dpi=165)
    plt.close(fig)
    print(out)


if __name__=='__main__':
    main(Path(sys.argv[1]))
