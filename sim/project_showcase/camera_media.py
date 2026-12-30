"""Build lossless native-size camera pages and verify their relation to the stored run."""
from contextlib import contextmanager
from hashlib import sha256

import numpy as np
from PIL import Image


PAGE = 24
COLS = 4


@contextmanager
def cameras(root, recording, run):
    """Prefer bit-identical recovered renders, otherwise use the native 64 px archive."""
    study, _, checkpoint, filename = recording.relative_to(root).parts
    capture = root / "project_hd_source" / study / checkpoint / filename
    if not capture.exists():
        yield run["frames"], run["front"], run["wrist"], {
            "source": "Archived camera samples", "cadence": "Every 6 controls and terminal",
            "verification": "Original saved RGB arrays", "nativeWidth": 64,
        }
        return
    with np.load(capture, allow_pickle=False) as hd:
        ticks, front, wrist = hd["frames"], hd["front"], hd["wrist"]
        n = int(run["steps"]) + 1
        assert np.array_equal(ticks, np.arange(n)), capture
        assert front.shape == wrist.shape == (n, 256, 256, 3), capture
        assert front.dtype == wrist.dtype == np.uint8, capture
        assert np.array_equal(hd["initial"], run["initial"]), capture
        assert int(hd["steps"]) == int(run["steps"]) and bool(hd["success"]) == bool(run["success"]), capture
        signatures = run["signatures"]
        for i, rgb in enumerate((front, wrist)):
            original = run[("front", "wrist")[i]]
            if not np.array_equal(rgb[run["frames"], ::4, ::4], original):
                raise ValueError(f"Archived sampled-pixel mismatch for {capture} camera {i}")
            for t, image in enumerate(rgb):
                if sha256(image.tobytes()).hexdigest() != signatures[t, i]:
                    raise ValueError(f"Source RGB hash mismatch for {capture} camera {i} at {t}")
        yield ticks, front, wrist, {
            "source": "Verified original camera stream", "cadence": "Every control including terminal",
            "verification": "SHA-256 matched every recorded RGB frame in both cameras",
            "nativeWidth": 256, "sourceFrameCount": 2 * n,
        }


def save_pages(media, stem, front, wrist):
    tile = front.shape[1]
    names = []
    for start in range(0, len(front), PAGE):
        count = min(PAGE, len(front) - start)
        canvas = Image.new("RGB", (2 * tile * COLS, tile * ((count + COLS - 1) // COLS)))
        for j in range(count):
            x = 2 * tile * (j % COLS)
            y = tile * (j // COLS)
            for i, camera in enumerate((front, wrist)):
                canvas.paste(Image.fromarray(camera[start+j]), (x + i * tile, y))
        target = media / f"{stem}-{tile}-p{start//PAGE:03d}.webp"
        canvas.save(target, lossless=True, method=3)
        names.append("media/" + target.name)
    return {"atlas": names[0], "atlases": names, "pageSize": PAGE, "tile": tile, "cols": COLS}
