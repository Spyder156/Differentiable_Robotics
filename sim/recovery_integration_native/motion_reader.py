"""Package native camera snapshots and named-object measurements for synchronized local playback."""
from pathlib import Path

import numpy as np
from PIL import Image


TILE = 160
COLUMNS = 8


def record(path, atlas):
    with np.load(path) as data:
        steps = int(data["steps"])
        ticks = data["frames"].astype(int)
        if ticks[0] != 0 or ticks[-1] != steps or np.any(np.diff(ticks) <= 0):
            raise ValueError(f"Incomplete or unordered native camera stream in {path.name}")
        if not atlas.exists():
            exterior, wrist = data["rgb"], data["wrist"]
            if len(exterior) != len(ticks) or len(wrist) != len(ticks):
                raise ValueError(f"Unsynchronized camera streams in {path.name}")
            rows = (len(ticks) + COLUMNS - 1) // COLUMNS
            sheet = Image.new("RGB", (TILE * COLUMNS, TILE * rows), "#14242a")
            for i, (front, hand) in enumerate(zip(exterior, wrist)):
                x, y = TILE * (i % COLUMNS), TILE * (i // COLUMNS)
                sheet.paste(Image.fromarray(front).resize((TILE, TILE)), (x, y))
                inset = Image.fromarray(hand).resize((55, 55))
                sheet.paste(inset, (x + TILE - 56, y + TILE - 56))
            temp = atlas.with_suffix(".part")
            sheet.save(temp, "WEBP", quality=87, method=3)
            temp.replace(atlas)
        obj = int(data["truth_target"])
        touch = data["truth_touch"][ticks, obj].any(-1)
        grasp = data["truth_grasp"][ticks, obj].astype(bool)
        rise = np.rint(1000 * data["truth_rise"][ticks, obj]).astype(int)
        command = data["a"][:, 6]
        return {
            "ticks": ticks.tolist(), "contact": touch.tolist(), "bilateral": grasp.tolist(),
            "rise_mm": rise.tolist(),
            "last_jaw": [None if t == 0 else int(np.sign(command[t - 1])) for t in ticks],
        }
