"""Make a print-ready explanation of the measured native camera interventions."""
from pathlib import Path
import json
import sys

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np


def render(root: Path):
    reports = [json.loads((root / folder / "scores.json").read_text())
               for folder in ("", "adaptive", "utility")]
    case = json.loads((root / "design.json").read_text())["cases"][0]
    key = f"{case['suite']}_t{case['task']:02d}_i{case['init']:02d}_s{case['seed']}"
    with np.load(root / "native" / f"{key}_smooth_touch.npz") as trace:
        event = int(trace["touch_at"])
        index = np.flatnonzero(trace["frames"] <= event)[-1]
        camera, frame = trace["rgb"][index], int(trace["frames"][index])

    ink, grey, green, rust = "#22332e", "#53645c", "#39745c", "#9f563b"
    fig = plt.figure(figsize=(13.2, 8), facecolor="#f8f7f1")
    canvas = fig.add_axes([0, 0, 1, 1])
    canvas.set_axis_off()
    canvas.set_xlim(0, 1)
    canvas.set_ylim(0, 1)

    def label(x, y, text, size, color=ink, **kwargs):
        canvas.text(x, y, text, ha="left", va="top", fontsize=size, color=color, **kwargs)

    def box(x, y, width, height, color):
        canvas.add_patch(FancyBboxPatch((x, y), width, height,
                                       boxstyle="round,pad=0.009,rounding_size=0.012",
                                       facecolor=color, edgecolor="none"))

    def arrow(x, y, right):
        canvas.add_patch(FancyArrowPatch((x, y), (right, y), color=green,
                                        arrowstyle="-|>", mutation_scale=16, lw=1.5))

    label(.035, .966, "Can a robot learn when to use fresh visual detail?", 24, fontfamily="serif")
    label(.035, .902, "A controlled camera intervention inside a fixed-ten ACT policy, tested on 12 familiar LIBERO tasks.", 12, grey)

    img = fig.add_axes([.035, .587, .177, .251])
    img.imshow(camera)
    img.set_axis_off()
    label(.036, .572, f"External camera · native tick {frame}", 9.6)
    label(.036, .541, f"First fingertip contact at tick {event}", 9.2, grey)
    arrow(.211, .720, .249)
    box(.258, .605, .187, .206, "#e4e9dd")
    label(.273, .787, "Frame encoder", 16, fontfamily="serif")
    label(.273, .739, "Frozen DINO → 17 × 32 cells\nCurrent frame  x\nRunning average  e", 11.2, linespacing=1.55)
    arrow(.455, .720, .495)
    box(.506, .605, .191, .206, "#d9e6dc")
    label(.52, .787, "Visual bandwidth", 16, fontfamily="serif")
    label(.52, .735, "z = e + g (x − e)\ng = 0  smoothed input\ng = 1  current detail", 11.3, linespacing=1.55)
    arrow(.707, .720, .747)
    box(.756, .605, .202, .206, "#eaded0")
    label(.771, .787, "Frozen ACT motor", 16, fontfamily="serif")
    label(.772, .738, "Six observed frames, task,\nstate and previous action.\nExecute ten ordered controls.", 11, linespacing=1.52)

    label(.035, .478, "What chooses the gain?", 16, fontfamily="serif")
    label(.545, .478, "Paired native task completions", 16, fontfamily="serif")
    label(.545, .425, "Tested rule  /  comparison", 10.4, grey)
    label(.805, .425, "Seed 11", 10, grey)
    label(.894, .425, "Seed 22", 10, grey)

    rows = [
        ("Fingertip contact", "A measured finger contact opens a 16-frame window.",
         "Immediate   /   +20 ticks", "smooth_touch", "smooth_touch_late"),
        ("Continuous regional gain", "Source action error trains 17 gains through the frozen motor.",
         "Learned   /   fitted constant", "sensor", "constant"),
        ("Query-time action cost", "Learn from six alternative plans, choose one gain online.",
         "Learned   /   source-best constant", "utility_sensor", "source_best"),
    ]
    for idx, (name, desc, comparison, left, right) in enumerate(rows):
        y = .374 - idx * .095
        canvas.plot([.035, .962], [y + .018] * 2, color="#b1b9ac", lw=.7)
        label(.035, y, name, 12.4, green, fontweight="bold")
        label(.035, y - .034, desc, 10.3, grey)
        label(.545, y, comparison, 10.5)
        for x, scope in ((.805, "primary"), (.894, "replication")):
            count = reports[idx]["tables"][scope]
            a, b = count[left]["success"], count[right]["success"]
            label(x, y, f"{int(a['sum'])} / {int(b['sum'])}", 13, rust)
            label(x, y - .035, f"of {a['n']} starts", 9, grey)

    label(.035, .076, "Every pair shares a simulator start, a trained motor and one ACT call per ten controls. Each row uses its own fresh physical initial states.", 10.2, grey)
    label(.035, .043, "The camera shows the first prespecified start. The table gives the primary comparison from each panel; all 1,008 trajectories are available in the replays.", 10.2, grey)
    for extension, options in [("png", {"dpi": 160}), ("pdf", {})]:
        fig.savefig(root / f"visual_bandwidth.{extension}", facecolor=fig.get_facecolor(), **options)
    plt.close(fig)


if __name__ == "__main__":
    render(Path(sys.argv[1]))
