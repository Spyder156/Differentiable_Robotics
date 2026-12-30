"""Verify individual recovered RGB images and pack camera frames without resampling."""
from contextlib import contextmanager
from hashlib import sha256

import numpy as np
from PIL import Image


PAGE = 24
COLS = 4


@contextmanager
def native_views(root, recording, run):
    """A recovered RGB is usable whenever its complete pixel hash equals the archived hash."""
    study, _, checkpoint, filename = recording.relative_to(root).parts
    capture = root / "project_hd_source" / study / checkpoint / filename
    if not capture.exists():
        yield {}
        return
    views = {}
    archived_frames = {int(t):i for i,t in enumerate(run["frames"])}
    signatures = run["signatures"]
    with np.load(capture, allow_pickle=False) as hd:
        for index, key in enumerate(("front", "wrist")):
            ticks = hd[key + "_frames"] if key + "_frames" in hd else hd["frames"]
            pixels = hd[key]
            assert np.all(np.diff(ticks) > 0), capture
            assert pixels.shape == (len(ticks),256,256,3) and pixels.dtype == np.uint8, capture
            lower = run[key]
            for tick, image in zip(ticks, pixels):
                assert 0 <= tick <= int(run["steps"])
                if sha256(image.tobytes()).hexdigest() != signatures[tick, index]:
                    raise ValueError(f"Recorded RGB hash mismatch for {capture} camera {key} at {tick}")
                if tick in archived_frames and not np.array_equal(
                        lower[archived_frames[tick]], image[::4,::4]):
                    raise ValueError(f"Archived RGB sample mismatch for {capture} camera {key} at {tick}")
            if len(ticks):
                views[key] = (ticks, pixels)
        yield views


def save_pages(media, stem, *views):
    tile = views[0].shape[1]
    names = []
    for start in range(0, len(views[0]), PAGE):
        count = min(PAGE, len(views[0]) - start)
        canvas = Image.new("RGB", (len(views)*tile*COLS, tile*((count+COLS-1)//COLS)))
        for j in range(count):
            x = len(views)*tile*(j%COLS)
            y = tile*(j//COLS)
            for i, rgb in enumerate(views):
                canvas.paste(Image.fromarray(rgb[start+j]), (x+i*tile,y))
        target = media / f"{stem}-{tile}-p{start//PAGE:03d}.webp"
        canvas.save(target, lossless=True, method=3)
        names.append("media/" + target.name)
    return {"atlas":names[0],"atlases":names,"pageSize":PAGE,"tile":tile,"cols":COLS}
