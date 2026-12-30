"""Build auditable, synchronized Reruns of the geometric and stock OpenPI miniatures."""
import argparse
import io
from hashlib import sha256
import json
from pathlib import Path
import shutil
import subprocess

import numpy as np
from PIL import Image
import rerun as rr
import rerun.blueprint as bp

from latent import fit


COLORS = [
    [19, 167, 144], [220, 151, 58], [115, 138, 224],
    [191, 100, 164], [90, 180, 220], [180, 170, 83],
]
BLUE = [75, 141, 221]
OUR = [19, 167, 144]
GRAY = [128, 138, 150]
TIMELINE = "control"

LATEST = (
    ("object_t06_i27_nominal", "stock_matched_live", ""),
    ("goal_t01_i27_nominal", "stock_matched_live", ""),
    ("object_t01_i27_nominal", "stock_matched_live", ""),
    ("10_t00_i27_nominal", "stock_matched_live", ""),
    ("goal_t00_i27_nominal", "stock_live", "-stock"),
)
ORIGINAL = (("goal_t01_i18_nominal", "stock_live", "-stock"),)


def fingerprint(path):
    with path.open("rb") as f:
        return sha256(f.read()).hexdigest()


def load(path):
    with np.load(path, allow_pickle=False) as run:
        return {k: run[k] for k in run.files}


def view_pair(view, channel, right_label):
    return bp.Horizontal(view(origin="/ours/" + channel, name="Geometric · " + channel),
                         view(origin="/stock/" + channel, name=right_label + " · " + channel))


def design(right_label):
    camera = bp.Vertical(view_pair(bp.Spatial2DView, "exterior", right_label),
                         view_pair(bp.Spatial2DView, "wrist", right_label), name="Cameras")
    geometry = bp.Vertical(bp.Spatial3DView(origin="/latent/path", name="Moving state · PC1 / PC2 / PC3"),
                           bp.TimeSeriesView(origin="/latent/fourth", name="PC4 · same fitted basis"),
                           row_shares=[3, 1], name="Embedding")
    sheet = bp.Spatial3DView(origin="/latent/sheet", name="Trajectory sheet · same model on two runs")
    plans = bp.Vertical(view_pair(bp.TensorView, "ordered_plan", right_label),
                        bp.TensorView(origin="/latent/full", name="Our actual 64 contextual coordinates"),
                        name="Ordered plans and mixer output")
    diagnostics = bp.Vertical(bp.TimeSeriesView(origin="/clock", name="Full-model score and eligibility threshold"),
                              bp.TimeSeriesView(origin="/calls", name="Paid replans · pulse at each start"),
                              bp.TimeSeriesView(origin="/fingers", name="Measured finger joint separation"),
                              name="Timing and robot feedback")
    notes = bp.TextDocumentView(origin="/notes", name="How to read this recording")
    main = bp.Vertical(bp.Horizontal(camera, geometry, column_shares=[1, 1]),
                       bp.Horizontal(bp.TimeSeriesView(origin="/calls", name="Paid replans per control"),
                                     bp.TextDocumentView(origin="/capture", name="Displayed camera frames"),
                                     column_shares=[2, 1]), row_shares=[5, 1],
                       name="Cameras and embedding")
    return bp.Blueprint(bp.Tabs(main, diagnostics, sheet, plans, notes, active_tab=0), collapse_panels=True)


def series(stream, name, values, color, label):
    stream.log(name, rr.SeriesLines(colors=[color], names=[label]), static=True)
    stream.send_columns(name, indexes=[rr.TimeColumn(TIMELINE, sequence=np.arange(len(values)))],
                        columns=rr.Scalars.columns(scalars=np.asarray(values, dtype=float)))


def cameras_and_plans(stream, side, run, recovered):
    start = run["start"].astype(int)
    n = int(run["steps"])
    assert len(run["a"]) == len(run["latent"]) == n and len(run["q"]) == n + 1
    assert len(start) == len(run["plans"]) and start[0] == 0 and np.all(np.diff(start) > 0)
    np.testing.assert_array_equal(run["frames"][-1], n)
    display = {}
    for name, key in (("exterior", "front"), ("wrist", "wrist")):
        frames = dict(zip(run["frames"], run[key]))
        if recovered is not None:
            frames.update(zip(recovered[key + "_frames"], recovered[key]))
        active_size = None
        display[name] = {}
        for t, image in sorted(frames.items()):
            size = image.shape[0]
            display[name][int(t)] = size
            stream.set_time(TIMELINE, sequence=int(t))
            entity = f"/{side}/{name}/frame"
            if size != active_size:
                stream.log(entity, rr.Transform3D(scale=256 / size))
                active_size = size
            # Encode losslessly so the stored RGB bytes survive an independent decode.
            png = io.BytesIO()
            Image.fromarray(image).save(png, format="PNG", compress_level=3)
            stream.log(entity, rr.EncodedImage(contents=png.getvalue(), media_type="image/png"))
    for t, plan in zip(start, run["plans"]):
        stream.set_time(TIMELINE, sequence=int(t))
        stream.log(f"/{side}/ordered_plan", rr.Tensor(plan.astype("f"), dim_names=["future control", "action axis"]))
    calls = np.zeros(n + 1)
    calls[start] = 1
    color = OUR if side == "ours" else BLUE
    series(stream, "/calls/" + side, calls, color, side)
    series(stream, "/fingers/" + side, run["q"][:, -2] - run["q"][:, -1], color, side)
    return display


def capture_status(stream, ours, stock):
    current = [{}, {}]
    all_ticks = sorted(set().union(*(events for side in (ours, stock) for events in side.values())))
    for tick in all_ticks:
        labels = []
        for j, (name, side) in enumerate((("Ours", ours), ("Stock", stock))):
            for eye, events in side.items():
                if tick in events:
                    px = events[tick]
                    current[j][eye] = f"{eye} {px}px @ {tick}"
            labels.append(name + " · " + " / ".join(current[j].values()))
        stream.set_time(TIMELINE, sequence=tick)
        stream.log("/capture", rr.TextDocument("\n".join(labels)))




def sheet(stream, first, reference, radius):
    # The triangles connect equal physical control ticks with verified common reset states.
    k = min(len(first), len(reference))
    surface = np.stack([first[:k, :3], reference[:k, :3]], axis=1).reshape(-1, 3).astype("f")
    a = 2 * np.arange(k - 1)
    triangles = np.stack([a, a + 1, a + 2, a + 1, a + 3, a + 2], axis=1).reshape(-1, 3)
    stream.log("/latent/sheet/paired_controls", rr.Mesh3D(
        vertex_positions=surface, triangle_indices=triangles, albedo_factor=[140, 190, 190, 100],
        face_rendering=rr.components.MeshFaceRendering.DoubleSided), static=True)
    for name, path, color in (("live", first, OUR), ("same_model_fixed_eight", reference, BLUE)):
        stream.log("/latent/sheet/" + name, rr.LineStrips3D([path[:k, :3]], colors=[color], radii=radius), static=True)
    return k


def timing(stream, ours, projected, reference, threshold):
    n = len(projected)
    starts = ours["start"].astype(int)
    score = ours["scores"].astype(float)
    idx = np.arange(n)
    ages = idx - starts[np.maximum(0, np.searchsorted(starts, idx, side="left") - 1)]
    candidate = (ages >= 3) & (ages < 10)
    np.testing.assert_array_equal(np.isfinite(score), candidate)
    calls = (idx == 0) | (ages == 10) | (candidate & (score > threshold))
    np.testing.assert_array_equal(np.flatnonzero(calls), starts)
    series(stream, "/clock/signed_score", score, OUR, "Recorded signed score")
    series(stream, "/clock/source_threshold", np.full(n, threshold), GRAY, "Source threshold")
    series(stream, "/latent/fourth/PC4", projected[:, 3], OUR, "PC4")
    radius = float(np.ptp(projected[:, :3], axis=0).max()) * .0027
    # Give the 3D camera the complete display bounds from frame zero. The faint
    # reference curve uses archived data for playback only.
    stream.log("/latent/path/whole_recording", rr.LineStrips3D(
        [projected[:, :3]], colors=[[89, 96, 102]], radii=radius * .52), static=True)
    k = sheet(stream, projected, reference, radius)
    paths = ["/latent/path/" + v for v in ("initial", "threshold_replan", "horizon_limit")]
    for j, (begin, end) in enumerate(zip(starts, np.r_[starts[1:], n])):
        color = COLORS[j % len(COLORS)]
        reason = 0 if begin == 0 else (2 if ages[begin] == 10 else 1)
        stream.set_time(TIMELINE, sequence=int(begin))
        stream.log(paths[reason] + f"/{begin}", rr.Points3D(
            [projected[begin, :3]], colors=[[241, 192, 91] if reason == 1 else GRAY], radii=radius * 2.8))
        if begin > 0:
            # Complete the preceding line up to this boundary, giving shared endpoints.
            stream.log(f"/latent/path/chunk_{j-1:03d}", rr.LineStrips3D(
                [projected[starts[j-1]:begin+1, :3]], colors=[COLORS[(j-1) % len(COLORS)]], radii=radius))
        for t in range(begin, end):
            stream.set_time(TIMELINE, sequence=t)
            stream.log("/latent/path/current", rr.Points3D([projected[t, :3]], colors=[[243, 107, 78]], radii=radius * 4))
            stream.log("/latent/full", rr.Tensor(ours["latent"][t:t+1].astype("f"), dim_names=["frame", "coordinate"]))
            if t > begin:
                stream.log(f"/latent/path/chunk_{j:03d}", rr.LineStrips3D(
                    [projected[begin:t+1, :3]], colors=[color], radii=radius))
            if t < k:
                stream.log("/latent/sheet/current", rr.LineStrips3D(
                    [[projected[t, :3], reference[t, :3]]], colors=[[235, 151, 69]], radii=radius * 1.5))
    return {"observation_triggered": int((candidate & (score > threshold)).sum()),
            "horizon_limit": int((ages == 10).sum()), "sheet_common_ticks": k}


def summary(run, path, root):
    return {"source": str(path.relative_to(root)), "sha256": fingerprint(path),
            "model_sha": str(run["model_sha"]), "success": bool(run["success"]),
            "steps": int(run["steps"]), "paid_plans": len(run["start"]),
            "camera_samples": len(run["frames"])}


def build(root, out, model_series, cases, verifier, recovery):
    recent = model_series == "feedback_repair"
    step = 43200 if recent else 38400
    tag = "motion_turn" if recent else "turn"
    folder = root / model_series / "native" / f"step{step}_seed11"
    fit_paths = sorted(folder.glob("*_nominal_" + tag + "_live.npz"))
    mean, basis, ratio = fit(fit_paths)
    receipt_path = root / model_series / "runs" / f"{tag}_11" / f"step{step}.json"
    receipt = json.loads(receipt_path.read_text())
    threshold = float(receipt["source"]["threshold"])
    entries = []
    for case, stock, suffix in cases:
        paths = [folder / f"{case}_{variant}.npz" for variant in (tag + "_live", stock, tag + "_at8")]
        ours, other, counter = map(load, paths)
        np.testing.assert_array_equal(ours["initial"], other["initial"])
        np.testing.assert_array_equal(ours["initial"], counter["initial"])
        assert str(ours["model_sha"]) == str(counter["model_sha"]) == receipt["sha256"]
        target = out / f"{case}{suffix}.rrd"
        tmp = target.with_suffix(".partial.rrd")
        stock_name = "Stock + matched loss" if "matched" in stock else "Stock OpenPI"
        stream = rr.RecordingStream("Motion-based action tokenization · " + str(ours["instruction"]))
        board = design(stock_name)
        stream.save(tmp, default_blueprint=board)
        stream.send_blueprint(board)
        displayed = []
        hd_counts = []
        for name, run, file in zip(("ours", "stock"), (ours, other), paths):
            rel = str(file.relative_to(root))
            info = recovery.get(rel)
            hd = None
            if info:
                source = root / "project_hd_source" / info["path"]
                if fingerprint(source) != info["verified_file_sha256"] or fingerprint(file) != info["source_sha256"]:
                    raise ValueError(f"Recovery evidence disagrees with the source files for {rel}")
                hd = load(source)
            displayed.append(cameras_and_plans(stream, name, run, hd))
            hd_counts.append({key:info[key] for key in ("front_verified", "wrist_verified", "controls")} if info else {})
            del hd
        capture_status(stream, *displayed)
        projected = (ours["latent"].astype(float) - mean) @ basis.T
        reference = (counter["latent"].astype(float) - mean) @ basis.T
        events = timing(stream, ours, projected, reference, threshold)
        title = str(ours["instruction"])
        note = (
            f"# {title}\n\n{step:,} updates, seed 11. Selected after scoring. Ours "
            f"{'succeeded' if ours['success'] else 'timed out'} in {int(ours['steps'])} controls. "
            f"{stock_name} {'succeeded' if other['success'] else 'timed out'} in {int(other['steps'])}. "
            f"Stock replans every eight controls. The two runs have identical initial physics, "
            f"cameras and measured state.\n\n"
            "PCA uses every stored contextual vector of this geometric checkpoint on nominal layout(s) "
            f"in the seed-11 rollout archive ({len(fit_paths)} attempts). PC1–3 give XYZ. PC4 is the time-series "
            f"below the path. First four explained fractions: {', '.join(f'{x:.1%}' for x in ratio)}. "
            "The model makes decisions in its original dimensions using the queued plan and age. The line "
            "shows the pre-plan contextual vector. The faint gray path previews the full archived episode. "
            "The score panel shows the actual recorded decision score "
            "on eligible controls. Amber markers indicate score-triggered plans. Gray markers indicate "
            "initial and mandatory ten-step refreshes. A new line color begins at each call.\n\n"
            "The optional sheet connects the same geometric checkpoint to a second recorded rollout from "
            "the identical reset with its clock fixed at eight. Matching uses elapsed control ticks until "
            f"the shorter run ends ({events['sheet_common_ticks']} shared ticks). It is a visualization of two "
            "recorded trajectories, not an estimated latent manifold. No stock hidden vector is drawn.\n\n"
            "Native 256 × 256 images are included wherever the reconstructed RGB bytes matched the original "
            "full-image SHA256 for that camera and control. Additional 64 × 64 original previews are available "
            "every six controls plus terminal. The deployed miniature always saw a bicubic 64 × 64 input. "
            "The capture panel gives each camera's displayed resolution and control tick. Each ordered plan is the actual ten-by-seven "
            "proposal. After either rollout terminates its final image stays visible."
        )
        stream.log("/notes", rr.TextDocument(note, media_type=rr.MediaType.MARKDOWN), static=True)
        stream.flush()
        stream.disconnect()
        subprocess.run([verifier, "rrd", "verify", str(tmp)], check=True)
        tmp.replace(target)
        entries.append({"file": target.name, "bytes": target.stat().st_size, "sha256": fingerprint(target),
                        "case": case, "instruction": title, "updates": step, "seed": 11, "stock_label": stock_name,
                        "geometric": summary(ours, paths[0], root), "stock": summary(other, paths[1], root),
                        "sheet_comparison": summary(counter, paths[2], root), "camera_recovery": hd_counts, "threshold": threshold, **events})
        print(target.name, flush=True)
    fit_receipt = {"checkpoint": receipt["sha256"], "sources": [p.name for p in fit_paths],
                   "source_directory": str(folder.relative_to(root)), "mean": mean.tolist(),
                   "basis": basis.tolist(), "variance_fractions": ratio.tolist()}
    return entries, fit_receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    out = args.root / "project/recordings"
    out.mkdir(parents=True, exist_ok=True)
    verifier = shutil.which("rerun")
    if not verifier:
        raise RuntimeError("Install the matching Rerun CLI before export")
    manifest = {"schema": 1, "examples": [], "display_pca": {}, "rerun_sdk_version": rr.__version__}
    recovery_file = args.root / "project_hd_source/manifest.json"
    recovery = json.loads(recovery_file.read_text())["sources"] if recovery_file.exists() else {}
    if recovery:
        manifest["recovery_sha256"] = fingerprint(recovery_file)
    for stage, cases in (("feedback_repair", LATEST), ("pi_mini", ORIGINAL)):
        entries, fit_receipt = build(args.root, out, stage, cases, verifier, recovery)
        manifest["examples"].extend(entries)
        manifest["display_pca"][stage] = fit_receipt
    tmp = out / "manifest.partial.json"
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    tmp.replace(out / "manifest.json")


if __name__ == "__main__":
    main()
