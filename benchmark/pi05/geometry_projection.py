"""Project two native tapes onto one PCA fitted exclusively on official source openings."""
import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from PIL import Image
from scipy.linalg import eigh
from threadpoolctl import threadpool_limits
from eligibility import resolve

CASES = ("spatial_t00_i17", "spatial_t00_i43")
DEFAULT = Path("/media/raghav/HardDrive1/ActionTokenisation/libero_backend_v1/pi")


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    partial = path.with_suffix(".partial")
    partial.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    partial.replace(path)


def fit_axes(root, dest):
    lock = dest / "source_axes.json"
    output = dest / "axes.npz"
    if lock.exists():
        assert sha(output) == read(lock)["axes_sha256"]
        return True
    source = root / "return_evidence/geometry_return/step002048"
    if not (source / "verified.json").is_file():
        return False
    certified = read(source / "verified.json")
    assert certified["arm"] == "geometry_return" and certified["step"] == 2048
    assert len(certified["updates"])==2
    roster = root / "return_evidence/source_plan.json"
    assert sha(roster) == certified["source_registration"]
    registration = read(roster)["2048"]
    tapes, vectors, case_ids, ticks = [], [], [], []
    for group, update in enumerate(certified["updates"]):
        roster, mask_sha = resolve(root, 2048, group, registration[group])
        assert update["source_cases"] == [row["id"] for row in roster]
        if mask_sha: assert update["common_mask_sha256"] == mask_sha
        for idx, cid in enumerate(update["source_cases"]):
            p = source / f"batch{group}" / (cid + ".npz")
            if not p.is_file() or not p.with_suffix(".json").is_file():
                return False
            receipt = read(p.with_suffix(".json"))
            assert receipt["raw_sha256"] == sha(p)
            assert receipt["model"] == certified["model"] and receipt["behavior"] == update["before"]
            assert receipt["case"] == roster[idx]
            assert receipt["case"]["layout"] in (3, 13, 23, 33)
            with np.load(p) as d:
                x = d["history"][:, -1].astype("d")
                opening = d["open"]
            assert x.shape == (receipt["draws"], 2048) and len(opening) == len(x)
            assert np.isfinite(x).all() and opening[0] == 0 and np.all(np.diff(opening) > 0)
            tapes.append(dict(id=cid, group=group, openings=len(x), behavior=receipt["behavior"],
                              raw_sha256=receipt["raw_sha256"], receipt_sha256=sha(p.with_suffix(".json"))))
            vectors.append(x)
            case_ids.extend([cid] * len(x))
            ticks.extend(opening)
    assert len(set(case_ids)) == sum(g["episodes"] for g in certified["updates"])
    x = np.concatenate(vectors)
    mean = x.mean(axis=0)
    x -= mean
    with threadpool_limits(limits=2):
        cov = x.T @ x
        values, basis = eigh(cov, subset_by_index=(2045, 2047))
        basis = basis[:, ::-1].copy()
        signs = np.sign(basis[np.argmax(np.abs(basis), axis=0), np.arange(3)])
        basis *= signs
        ratios = values[::-1] / np.trace(cov)
        np.testing.assert_allclose(np.sum((x @ basis)**2, axis=0) / np.trace(cov), ratios, atol=2e-12)
    np.testing.assert_allclose(basis.T @ basis, np.eye(3), atol=1e-12)
    with output.with_suffix(".partial").open("wb") as f:
        np.savez_compressed(f, mean=mean, basis=basis, variance_ratio=ratios, source_id=case_ids, open_tick=ticks)
    output.with_suffix(".partial").replace(output)
    save(lock, dict(created_unix=time.time(), study="pi05/geometry_return/step002048", dimensions=2048,
                    source_roster_sha256=certified["source_registration"], verified_sha256=sha(source/"verified.json"),
                    model_sha256=certified["model"], axes_sha256=sha(output), source_episodes=len(tapes), registered_source_episodes=40,
                    source_openings=len(x), source_layouts=[3, 13, 23, 33], variance_ratio=ratios.tolist(),
                    source_fit="Exact unwhitened covariance PCA on all archived latest source opening states. Each opening contributes one row.",
                    held_states="Subtract source mean before projection.", held_turns="Project signed turn directly; zero maps to zero.",
                    tapes=tapes))
    return True


def fraction(x, projected):
    denominator = float(np.sum(x*x))
    return None if denominator == 0 else float(np.sum(projected*projected) / denominator)


def project_case(root, dest, cid, mean, basis):
    gallery = root / "native/gallery/geometry_return"
    folder = root / "native/trials/geometry_return/step002048"
    tape = gallery / (cid + ".geometry.npz")
    photos = gallery / (cid + ".npz")
    ep = folder / (cid + ".npz")
    receipt = read(ep.with_suffix(".json"))
    assert (sha(tape), sha(photos), sha(ep)) == tuple(receipt[k] for k in ("geometry_sha256","gallery_sha256","raw_sha256"))
    checkpoint = sha(root / "outputs/geometry_return/step002048/receipt.json")
    assert checkpoint == receipt["checkpoint_sha256"]
    source_model = read(dest / "source_axes.json")["model_sha256"]
    with np.load(tape) as d, np.load(photos) as film, np.load(ep) as trace:
        assert str(d["base_sha256"]) == source_model
        assert str(d["checkpoint_sha256"]) == str(film["checkpoint_sha256"]) == checkpoint
        assert bool(d["exact_tap_qualified"]) and int(d["from_vectors_choice_disagreements"]) == 0
        assert sha(gallery / "instrumentation_parity.json") == str(d["parity_sha256"])
        assert int(d["extra_camera_encoder_calls"]) == int(d["extra_full_motor_calls"]) == 0
        assert json.loads(str(d["case"]))["id"] == json.loads(str(film["case"]))["id"] == cid
        assert str(film["raw_sha256"]) == receipt["raw_sha256"]
        times = d["decision_tick"]
        np.testing.assert_array_equal(d["open_tick"], trace["launch_tick"])
        np.testing.assert_array_equal(d["score"], trace["score"][times].astype("f"))
        np.testing.assert_array_equal(d["elective_open"], np.isin(times, trace["launch_tick"]))
        opens = d["prefix"].astype("d") - mean
        path = d["mixed_path"].astype("d") - mean
        signed = d["signed_turn"].astype("d")
        initial, final = path[:,1] - path[:,0], path[:,2] - path[:,1]
        ni = np.linalg.norm(initial, axis=1, keepdims=True)
        nf = np.linalg.norm(final, axis=1, keepdims=True)
        relative = np.where((ni>1.e-5)&(nf>1.e-5), final/np.maximum(nf,1.e-12)-initial/np.maximum(ni,1.e-12), 0.)
        np.testing.assert_allclose(signed, relative, atol=3e-6)
        op, pp, tp = opens@basis, path@basis, signed@basis
        ticks = film["ticks"].tolist()
        images = film["rgb"]
        frames_dir = dest / "photos" / cid
        frames_dir.mkdir(parents=True, exist_ok=True)
        assert len(images) == len(ticks)
        for tick, pair in zip(ticks, images, strict=True):
            for name, im in zip(("front","wrist"), pair, strict=True):
                Image.fromarray(im).save(frames_dir / f"{tick}_{name}.webp", lossless=True, method=2)
        return dict(id=cid, instruction=str(d["instruction"]), case=json.loads(str(d["case"])),
                    control_steps=receipt["control_steps"], goal=bool(receipt["success"]), photos=ticks,
                    checksum={k:receipt[k] for k in ("checkpoint_sha256","geometry_sha256","gallery_sha256","raw_sha256")},
                    law_tensor_sha256=str(d["law_tensor_sha256"]), instrumentation_sha256=str(d["instrumentation_sha256"]),
                    parity_sha256=str(d["parity_sha256"]), logit_max_error=float(d["from_vectors_max_abs_score_error"]),
                    opening_tick=d["open_tick"].tolist(), opening=op.tolist(), ticks=times.tolist(), path=pp.tolist(),
                    turn=tp.tolist(), turn_length=np.linalg.norm(signed,axis=1).tolist(), age=d["age"].tolist(),
                    probability=d["probability"].tolist(), opened=d["elective_open"].tolist(), active_open=d["active_open_tick"].tolist(),
                    retained_energy={name:[fraction(full,proj[...,:k]) for k in (2,3)] for name,full,proj in
                                     (("clock_states",path,pp),("turns",signed,tp),("opening_states",opens,op))})


def figure(dest, axes, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, pane = plt.subplots(2,2,figsize=(10,7),layout="constrained",sharex="col",sharey="col")
    for n,r in enumerate(rows):
        select = len(r["ticks"])//2
        paths, turns = np.array(r["path"]), np.array(r["turn"])
        left,right = pane[n]
        left.scatter(*paths[:,-1,:2].T,s=5,c="#a2b2bc",alpha=.75)
        left.plot(*paths[select,:,:2].T,"-o",color="#166f74")
        t=turns[select,:2]
        x=paths[select,-1,:2]
        left.annotate("",xy=x+t,xytext=x,arrowprops=dict(arrowstyle="->",color="#ac4c1e"))
        right.scatter(*turns[:,:2].T,s=8,c="#a2b2bc",alpha=.75)
        right.annotate("",xy=t,xytext=(0,0),arrowprops=dict(arrowstyle="->",color="#ac4c1e",lw=2))
        right.scatter([0],[0],marker="+",c="#333")
        left.set_title(f'Layout {r["case"]["layout"]} · clock at control {r["ticks"][select]}',loc="left")
        right.set_title("Signed turn projected from zero",loc="left")
        for ax in pane[n]:
            ax.set_aspect("equal",adjustable="box")
            ax.set_xlabel(f'PC1 ({100*axes["variance_ratio"][0]:.1f}% of source variance)')
            ax.set_ylabel("PC2")
            ax.spines[["top","right"]].set_visible(False)
    fig.suptitle("A single source-fitted coordinate system for two robot rollouts",fontsize=16)
    fig.savefig(dest/"geometry_projection.png",dpi=180)
    fig.savefig(dest/"geometry_projection.pdf")
    plt.close(fig)


def browser_check(dest):
    import sys
    import tempfile
    location = Path(__file__).resolve().parents[2] / "artifacts/overnight_physics"
    sys.path.insert(0, str(location))
    from check_bundle import browser
    with tempfile.TemporaryDirectory(prefix="pi-geometry-qa-") as tmp:
        with browser(Path(tmp)) as chrome:
            chrome.go((dest/"index.html").resolve().as_uri())
            snapshots = chrome.evaluate("""(async()=>{
              const out = [];
              for(const n of [0, Math.floor(timeline.length/2), timeline.length-1]){
                slider.value=n; slider.dispatchEvent(new Event('input'));
                const panels=[...document.querySelectorAll('article')].filter(x=>!x.hidden);
                const images=panels.flatMap(el=>Array.from(el.querySelectorAll('img')));
                await Promise.all(images.map(im=>im.decode()));
                if(images.some(im=>!im.naturalWidth)) throw Error('Missing camera');
                const canvases=panels.flatMap(el=>Array.from(el.querySelectorAll('canvas')));
                const painted=canvases.map(el=>el.getContext('2d').getImageData(0,0,el.width,el.height).data.filter((b,i)=> i%4===3&&b>0).length);
                if(painted.some(v=>v<70)) throw Error('Empty plot');
                out.push({tick:timeline[n],image_paths:images.map(im=>im.getAttribute('src')),painted});
              } return out;
            })()""")
            assert not chrome.errors and not chrome.http_failures
            assert len(snapshots[1]["image_paths"])==4
            assert snapshots[0]["image_paths"]!=snapshots[-1]["image_paths"]
    return dict(browser="Chromium, standalone file URL", decisions=snapshots, script_errors=0, failed_requests=0)


def run(root):
    dest=root / "benchmark/geometry_projection"
    dest.mkdir(exist_ok=True, parents=True)
    if (dest/"verified.json").exists():
        return True
    if not fit_axes(root,dest):
        return False
    gallery=root/"native/gallery/geometry_return"
    cases=root/"native/trials/geometry_return/step002048"
    if not all((gallery/(cid+suffix)).is_file() for cid in CASES for suffix in (".geometry.npz",".npz")):
        return False
    if not all((cases/(cid+s)).is_file() for cid in CASES for s in (".npz",".json")):
        return False
    lock=read(dest/"source_axes.json")
    with np.load(dest/"axes.npz") as d:
        rows=[project_case(root,dest,cid,d["mean"],d["basis"]) for cid in CASES]
    atlas=dict(source={k:v for k,v in lock.items() if k!="tapes"}, cases=rows)
    save(dest/"projection.json",atlas)
    figure(dest,lock,rows)
    template=Path(__file__).with_suffix(".html").read_text()
    (dest/"index.html").write_text(template.replace("DATA_PLACEHOLDER",json.dumps(atlas,allow_nan=False).replace("<","\\u003c")))
    save(dest/"browser_qa.json",browser_check(dest))
    files=sorted(p for p in dest.rglob("*") if p.is_file() and p.name!="verified.json")
    save(dest/"verified.json",dict(files={str(p.relative_to(dest)):sha(p) for p in files},source_episodes=lock["source_episodes"],registered_source_episodes=40,
                                  source_openings=lock["source_openings"], target_cases=list(CASES),held_fit_rows=0))
    return True


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path,default=DEFAULT,nargs="?")
    p.add_argument("--watch",action="store_true")
    args=p.parse_args()
    while True:
        if run(args.root) or not args.watch:
            break
        if (args.root/"worker/retired.json").is_file():
            break
        time.sleep(40)
