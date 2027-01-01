"""Plot native starts, verify loss coefficients, and show measured training budgets."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch


def chunk_loss(step_errors, starts):
    """One episode, with one scalar action error per executed command."""
    if step_errors.ndim != 1 or not len(starts) or starts[0] != 0:
        raise ValueError("Expected one episode with a chunk starting at tick zero")
    lengths = np.diff(np.r_[starts, len(step_errors)])
    if np.any(lengths <= 0):
        raise ValueError("Chunk starts must increase within the episode")
    return torch.stack([part.mean() for part in step_errors.split(lengths.tolist())]).mean()


def coefficients(starts, n):
    errors = torch.linspace(0, 1, n, dtype=torch.float64, requires_grad=True)
    gradient, = torch.autograd.grad(chunk_loss(errors, starts), errors)
    values = gradient.numpy()
    shares = np.add.reduceat(values, starts)
    np.testing.assert_allclose(shares, np.full(len(starts), 1 / len(starts)))
    return values


def save(fig, dest):
    fig.savefig(dest, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main(root, out):
    out.mkdir(parents=True, exist_ok=True)
    color = ["#164d65", "#bd542a", "#517b42"]
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(8.8, 3.1), layout="constrained")
    w = coefficients([0, 20], 22)
    ax.bar(np.arange(1, 23), w * 100, color=[color[0]] * 20 + [color[1]] * 2)
    ax.axhline(100 / 22, ls="--", color="#555", label="Equal weight per command (4.55%)")
    ax.set(xlabel="Command number", ylabel="Share of action loss (%)", ylim=(0, 30),
           xticks=[1, 5, 10, 15, 20, 22], title="Worked example  •  20 commands in one chunk, 2 in the next")
    ax.legend(frameon=False, loc="upper left")
    ax.text(10, 6, "2.5% each × 20", ha="center", color=color[0])
    ax.text(21.5, 26, "25% each", ha="center", color=color[1])
    save(fig, out / "loss-weights.png")

    trials = root / "matched_dual_native/trials/turn_11"
    commands = chunks = 0
    files = sorted(trials.glob("*.npz"))
    for file in files:
        with np.load(file) as trial:
            starts, acts, plans = trial["launch"], trial["a"], trial["proposal"]
        lengths = np.diff(np.r_[starts, len(acts)])
        np.testing.assert_array_equal(acts, np.concatenate([p[:k] for p, k in zip(plans, lengths)]))
        coefficients(starts, len(acts))
        commands += len(acts)
        chunks += len(starts)

    with np.load(trials / "10_t09_i12.npz") as trial:
        starts = trial["launch"]
        take = starts[starts < 40]
        arm = trial["a"][:40, 2]
        assert not trial["success"].item()
        np.testing.assert_array_equal(take, [0, 8, 20, 30])
        assert starts[4] == 40
    fig, ax = plt.subplots(figsize=(8.8, 3.1), layout="constrained")
    for i, (a, b) in enumerate(zip(take, np.r_[take[1:], 40])):
        ax.axvspan(a, b, color=color[i % 2], alpha=.13)
        ax.axvline(a, lw=1, color=color[i % 2])
        ax.text((a+b)/2, .95, f"{b-a} commands", transform=ax.get_xaxis_transform(), ha="center", va="top")
    ax.step(np.arange(41), np.r_[arm, arm[-1]], where="post", color=color[0])
    ax.set(xlim=(0, 40), ylim=(-1.12, 1.35), xlabel="Simulator control tick", ylabel="Vertical arm command",
           xticks=[0, 8, 20, 30, 40], title="Recorded mug-in-microwave attempt  •  first 40 controls")
    ax.text(.01, .03, "Shading marks the active plan. This attempt ended in failure.", transform=ax.transAxes, fontsize=9)
    save(fig, out / "actual-chunks.png")

    src = root / "matched_dual_actor/native_training_gain.json"
    goals = json.loads(src.read_text())["outcomes"]["all40"]["goals"]
    fig, ax = plt.subplots(figsize=(8.8, 3.5), layout="constrained")
    for i, (key, label) in enumerate([("fixed","Fixed timing"), ("direct","Direct gate"), ("turn","Geometric timing")]):
        scores = [goals[key], goals["mature_"+key]]
        bars = ax.bar(np.arange(2) + (i - 1) * .22, scores, width=.2, label=label, color=color[i])
        ax.bar_label(bars, padding=2)
    ax.set(xticks=[0,1], xticklabels=["1,800 updates", "18,000 updates"], ylim=(0,40), ylabel="Tasks completed / 40",
           title="Earlier matched miniature policies  •  native LIBERO rollouts")
    ax.legend(frameon=False, ncol=3, loc="upper center")
    save(fig, out / "training-budgets.png")
    print(f"Verified {commands} executed commands in {chunks} chunks across {len(files)} rollouts.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    main(args.archive, args.output)
