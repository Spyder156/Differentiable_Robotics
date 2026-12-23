"""Offline one-cut pilot on the frozen v6 fixed-25 language surface.

Run on the prepared pod: python one_cut.py --out /workspace/aktok/one_cut/pilot
Each 32-frame window gets two destinations. A split at c starts move 2 at c.
No horizon or future observation is supplied to the predicted-destination head.
"""
import argparse
import json
import os
from pathlib import Path

import numpy as np
import torch
from torch import nn

from chunk_turns import velocity_change
from tokenizer_train5 import D, Surface, DestDecoder, ema


LENGTH = 32
CUTS = np.arange(6, LENGTH - 5)


def episode_splits(files, rng, train_count, eval_count):
    # Reproduce the checkpoint's sorted file order and exact split.
    pool, unseen = [], []
    for path in files:
        with np.load(path) as episode:
            group = unseen if int(episode["task_index"]) < 10 else pool
            group.append(path)
    order = np.random.default_rng(1).permutation(len(pool))
    nval = len(pool) // 10
    def sample(paths, count):
        return [paths[i] for i in rng.permutation(len(paths))[:count]]
    return {
        "train": sample([pool[i] for i in order[nval:]], train_count),
        "validation": sample([pool[i] for i in order[:nval]], eval_count),
        "unseen": sample(unseen, eval_count),
    }


@torch.no_grad()
def encode(paths, surface, norm, text, device):
    episodes = []
    for path in paths:
        with np.load(path) as src:
            task = int(src["task_index"])
            actions = src["actions"]
            if len(actions) < LENGTH:
                continue
            grid = src["grid"].reshape(len(actions), -1)
            features = ema(np.concatenate([src["cls"], grid], axis=1).astype("float32"), 0.25)
            dino_turn = velocity_change(features, W=(5,))
            x = torch.as_tensor((features - norm["x_mean"]) / norm["x_std"], device=device)[None]
            mask = torch.ones(x.shape[:2], dtype=torch.bool, device=device)
            words = torch.as_tensor(text["tokens"][[task]], device=device).float()
            wmask = torch.as_tensor(text["mask"][[task]], device=device).bool()
            z = surface(x, mask, words, wmask)[0]
            a = torch.as_tensor((actions - norm["a_mean"]) / norm["a_std"], device=device)
            flips = np.flatnonzero(np.diff(np.sign(actions[:, 6]))) + 1
            episodes.append((z, a, dino_turn, velocity_change(z.cpu().numpy(), W=(5,)),
                             flips, int(src["episode_index"]), task))
    return episodes


def errors(decoder, planner, z, actions, cuts):
    """Vectorize over windows/candidates; each arm sees the same control frames."""
    batch, length, _ = z.shape
    row = torch.arange(batch, device=z.device)
    t = torch.arange(length, device=z.device)[None]
    total_true = z.new_zeros(batch)
    total_pred = z.new_zeros(batch)
    reg = z.new_zeros(())
    for start, stop in [(torch.zeros_like(cuts), cuts), (cuts, torch.full_like(cuts, length))]:
        first = z[row, start]
        target = z[row, stop - 1]
        predicted = first + planner(first)
        reg = reg + (predicted - target).square().mean()
        idx = (start[:, None] + t).clamp(max=length - 1)
        valid = t < (stop - start)[:, None]
        obs = z[row[:, None], idx]
        truth = actions[row[:, None], idx]
        for dest, total in [(target, total_true), (predicted, total_pred)]:
            estimate = decoder(obs, dest, first, ~valid)
            total += ((estimate - truth).abs().mean(-1) * valid).sum(1) / length
    return total_true, total_pred, reg / 2


def evaluate(episodes, decoder, planner, rng, device):
    records = []
    cuts = torch.as_tensor(CUTS, device=device)
    for z, a, dino, mixed, flips, episode, task in episodes:
        starts = {"uniform": int(rng.integers(len(z) - LENGTH + 1))}
        valid_flips = flips[(flips >= 25) & (flips <= len(z) - 26)]
        if len(valid_flips):
            starts["event"] = int(rng.choice(valid_flips) - rng.integers(7, 26))
        for kind, s in starts.items():
            h = z[s:s + LENGTH].expand(len(cuts), -1, -1)
            act = a[s:s + LENGTH].expand(len(cuts), -1, -1)
            oracle, predicted, _ = errors(decoder, planner, h, act, cuts)
            peaks = {name: int(CUTS[np.argmax(score[s + CUTS])])
                     for name, score in [("dino", dino), ("mixed", mixed)]}
            records.append(dict(episode=episode, task=task, start=s, kind=kind, peaks=peaks,
                                flips=(flips[(flips >= s) & (flips < s + LENGTH)] - s).tolist(),
                                true=oracle.tolist(), predicted=predicted.tolist()))
    return records


def summarize(records):
    summary = {}
    for kind in ("uniform", "event"):
        rows = [r for r in records if r["kind"] == kind]
        if not rows:
            continue
        for name in ("true", "predicted"):
            curves = np.array([r[name] for r in rows])
            idx = np.arange(len(rows))
            metrics = {"midpoint": curves[:, LENGTH // 2 - CUTS[0]],
                       "uniform_random_expected": curves.mean(1), "hindsight_best": curves.min(1)}
            for method in ("dino", "mixed"):
                metrics[method] = curves[idx, [r["peaks"][method] - CUTS[0] for r in rows]]
            true_best = np.argmin([r["true"] for r in rows], axis=1)
            metrics["cut_chosen_by_true_destination_loss"] = curves[idx, true_best]
            summary[kind + "_" + name] = dict(windows=len(rows), **{k: float(v.mean()) for k, v in metrics.items()})
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--train-episodes", type=int, default=240)
    parser.add_argument("--eval-episodes", type=int, default=60)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    args.out.mkdir(exist_ok=False, parents=True)
    rng = np.random.default_rng(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    root = Path(os.environ.get("AKTOK_ROOT", "/workspace/aktok"))
    base = root / "tokenizer6" / "tok8_fixed25"
    checkpoint = torch.load(base / "model.pt", map_location="cpu", weights_only=True)
    surface = Surface().to(device).eval()
    surface.load_state_dict(checkpoint["surf"])
    decoder = DestDecoder().to(device)
    decoder.load_state_dict(checkpoint["dec"])
    planner = nn.Sequential(nn.Linear(D, D), nn.GELU(), nn.Linear(D, D)).to(device)
    splits = episode_splits(sorted((root / "frozen_feats").glob("episode_*.npz")), rng,
                            args.train_episodes, args.eval_episodes)
    data = {}
    with np.load(base / "norm.npz") as norms, np.load(root / "text_clip.npz") as words:
        norm = dict(norms)
        text = dict(words)
        for name, paths in splits.items():
            data[name] = encode(paths, surface, norm, text, device)
            if not data[name]:
                raise ValueError(f"no usable episodes in {name}")
            print(name, len(data[name]), flush=True)
    opt = torch.optim.AdamW([*decoder.parameters(), *planner.parameters()], lr=0.0002)
    for step in range(args.steps):
        zs, actions = [], []
        for i in rng.integers(len(data["train"]), size=24):
            z, a = data["train"][i][:2]
            s = int(rng.integers(len(z) - LENGTH + 1))
            zs.append(z[s:s + LENGTH])
            actions.append(a[s:s + LENGTH])
        cuts = torch.as_tensor(rng.choice(CUTS, len(zs)), device=device)
        true, pred, reg = errors(decoder, planner, torch.stack(zs), torch.stack(actions), cuts)
        loss = true.mean() + pred.mean() + 0.1 * reg
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 200 == 0:
            print(step, float(loss.detach()), flush=True)
    decoder.eval()
    planner.eval()
    summary = {}
    with torch.no_grad():
        for split in ("validation", "unseen"):
            rows = evaluate(data[split], decoder, planner, rng, device)
            (args.out / f"{split}.json").write_text(json.dumps(rows))
            summary[split] = summarize(rows)
    output = dict(seed=args.seed, steps=args.steps, checkpoint=str(base), cuts=CUTS.tolist(),
                  episode_ids={k: [e[-2] for e in v] for k, v in data.items()}, summary=summary)
    (args.out / "summary.json").write_text(json.dumps(output, indent=2, allow_nan=False))
    print(json.dumps(summary), flush=True)


if __name__ == "__main__":
    main()
