"""Render matched native trajectories with the applied gripper command and target contact."""
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


def font(size, bold=False):
    name = "DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"
    return ImageFont.truetype(str(Path("/usr/share/fonts/truetype/dejavu") / name), size)


def render_film(root, case, destination):
    paths = [
        ("Released π0.5", root / "foundation/results" / (case + "_carry10.npz")),
        ("Ordinary ACT", root / "native/test/sealed" / (case + "_carry.npz")),
        ("Our integrated policy", root / "native/intent/test/signed" / (case + ".npz")),
    ]
    sequences = []
    for label, path in paths:
        with np.load(path) as data:
            # Raw visual embeddings and action proposals are unnecessary for this playback.
            seq = {k: data[k] for k in ("frames", "rgb", "wrist", "a", "steps", "success")}
            if "grasp" in data:
                seq.update(held=data["grasp"], rise=data["rise"])
            else:
                idx = int(data["truth_target"])
                seq.update(held=data["truth_grasp"][:, idx], rise=data["truth_rise"][:, idx])
            if "option_active" in data:
                seq["active"] = data["option_active"]
            sequences.append((label, seq))
    limit = max(int(s["steps"]) for _, s in sequences)
    scale = 144
    width, height = 780, 540
    regular, strong, small = font(16), font(21, True), font(13)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
           "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", "5", "-i", "-",
           "-an", "-c:v", "libx264", "-threads", "2", "-crf", "22", "-pix_fmt", "yuv420p",
           "-movflags", "+faststart", str(destination)]
    process = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for tick in sorted(set(range(0, limit + 1, 8)) | {limit}):
        canvas = Image.new("RGB", (width, height), "#f8faf8")
        draw = ImageDraw.Draw(canvas)
        draw.text((18, 14), "EXTERIOR", fill="#34564e", font=small)
        draw.text((174, 14), "WRIST", fill="#34564e", font=small)
        draw.text((344, 10), f"Same initial scene   ·   simulator tick {tick}", fill="#19312e", font=strong)
        for i, (label, s) in enumerate(sequences):
            top = 46 + i * 163
            end = int(s["steps"])
            actual_tick = min(tick, end)
            frame = int(np.searchsorted(s["frames"], actual_tick, side="right") - 1)
            for x, key in ((18, "rgb"), (174, "wrist")):
                tile = Image.fromarray(s[key][frame]).resize((scale, scale), Image.Resampling.NEAREST)
                canvas.paste(tile, (x, top))
            draw.text((344, top + 4), label, fill="#173d33", font=strong)
            if tick >= end:
                status = "Task completed" if bool(s["success"]) else "Ended without completion"
                status += f" at tick {end}"
            elif "active" in s and bool(s["active"][actual_tick]):
                status = "Learned recovery active"
            else:
                status = "Ordinary policy active"
            draw.text((344, top + 40), status, fill="#26423d", font=regular)
            grasp = "held" if bool(s["held"][actual_tick]) else "free"
            cmd = float(s["a"][min(actual_tick, end - 1), 6])
            direction = "close" if cmd > 0 else "open" if cmd < 0 else "neutral"
            rise = float(s["rise"][actual_tick]) * 1000
            draw.text((344, top + 70), f"Target {grasp}   ·   height change {rise:+.0f} mm", fill="#334b46", font=regular)
            draw.text((344, top + 99), f"Gripper command {direction}   ·   camera tick {s['frames'][frame]}", fill="#334b46", font=regular)
        process.stdin.write(canvas.tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError(f"Could not encode {destination}")
