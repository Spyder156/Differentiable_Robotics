"""Display two real ACT training episodes and the coefficients used by their updates."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def read(path):
    return json.loads(path.read_text())


def episodes(root, step):
    arm = "geometry_return"
    rows = {}
    for ledger in sorted((root / "return" / f"{arm}_{step}").glob("group_*.json")):
        batch = read(ledger)
        for term in batch["episode_terms"]:
            stem = term["id"]
            path = root / "runs/source" / arm / str(step) / (stem + ".npz")
            meta = read(path.with_suffix(".json"))
            if hashlib.sha256(path.read_bytes()).hexdigest() != meta["raw_sha256"]:
                raise ValueError(f"Training tape checksum mismatch for {stem}")
            with np.load(path, allow_pickle=False) as tape:
                starts, coeff = tape["launch"], tape["coefficient"]
                lengths = np.diff(np.r_[starts, meta["controls"]])
                expected = 2 * int(meta["success"]) - 1
                if not (len(starts) == len(coeff) == term["openings"] and starts[0] == 0
                        and np.all(lengths > 0) and np.all(coeff == expected)
                        and term["coefficient"] == expected and stem not in rows):
                    raise ValueError(f"Stored decisions disagree with the update for {stem}")
                rows[stem] = (meta, lengths, tape["film"], tape["film_ticks"])
    if len(rows) != 40:
        raise ValueError(f"Expected the complete 40-episode source panel, received {len(rows)}")
    return rows


def draw(study, step):
    rows = episodes(study / "act", step)
    pairs = []
    for suite in ("spatial", "object", "goal", "10"):
        for outcome in (1, 0):
            candidates = [key for key in sorted(rows) if key.startswith(suite + "_")
                          and rows[key][0]["success"] == outcome]
            if candidates:
                pairs.append(candidates[0])
        if len(pairs) == 2:
            break
        pairs.clear()
    if len(pairs) != 2:
        raise ValueError("At least one suite must contain both outcomes to illustrate the loss")
    fig = plt.figure(figsize=(12, 6.4), layout="constrained", facecolor="#f6f5ef")
    sections = fig.subfigures(2, 1, hspace=.1)
    for section, key in zip(sections, pairs):
        meta, lengths, film, film_ticks = rows[key]
        reward = 2 * int(meta["success"]) - 1
        name, color = ("Solved", "#156954") if reward > 0 else ("Failed", "#963d39")
        section.set_facecolor("#f6f5ef")
        section.suptitle(f"{name}  ·  {meta['instruction']}\n"
                         f"{meta['controls']} commands, {meta['plans']} issued chunks, "
                         f"each with coefficient {reward:+d}", color=color, fontsize=12, weight="bold")
        axes = section.subplots(2, 4, gridspec_kw={"height_ratios": [1.5, .75]})
        for ax, index in zip(axes[0], np.linspace(0, len(film)-1, 4, dtype=int)):
            ax.imshow(film[index], interpolation="nearest")
            ax.set_title(f"Control {film_ticks[index]}", fontsize=9)
            ax.axis("off")
        bottom = axes[1, 0].get_subplotspec().get_gridspec()[1, :]
        for ax in axes[1]:
            ax.remove()
        ax = section.add_subplot(bottom, facecolor="#f6f5ef")
        starts = np.r_[0, np.cumsum(lengths)[:-1]]
        for i, (start, length) in enumerate(zip(starts, lengths)):
            ax.bar(start, 1 / length, width=length, align="edge", color=color,
                   alpha=.85 if i % 2 == 0 else .57, edgecolor="white", linewidth=.7)
        ax.set(xlim=(0, meta["controls"]), ylim=(0, 1.05), xlabel="Executed robot control",
               ylabel="1 / duration", yticks=(0, .5, 1))
        ax.spines[["right", "top"]].set_visible(False)
    dest = study / "report" / f"act_source_credit_{step}.png"
    fig.savefig(dest, dpi=155, facecolor=fig.get_facecolor())
    plt.close(fig)
    print(json.dumps({"figure": str(dest), "episode_ids": pairs, "verified_source_episodes": len(rows)}))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", type=Path)
    parser.add_argument("step", type=int)
    args = parser.parse_args()
    draw(args.study, args.step)
