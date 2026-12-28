"""Build the offline reader and its numerical evidence manifest after all rosters close."""
import argparse
import hashlib
import json
import zipfile
from robustness import run as measure_joint_intervals
from pathlib import Path


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def read(root, filename):
    return json.loads((root / filename).read_text())


def percent_pair(rates, metric="successes"):
    denominator = "trials" if metric == "successes" else "eligible"
    return f"{rates[metric]}/{rates[denominator]}"


def table(groups, options):
    lines = [
        "| Motor | Familiar tasks solved | Long tasks solved | Named target held and raised on familiar starts |",
        "|---|---:|---:|---:|"
    ]
    for key in options:
        familiar, long = groups["familiar"][key], groups["unseen"][key]
        lines.append(f"| {key} | {percent_pair(familiar)} | {percent_pair(long)} | {percent_pair(familiar,'held_lift_25mm')} |")
    return lines


def pack(root):
    source = root / "site"
    regional = root / "contrast/site"
    main = read(root, "native_scores.json")
    cameras = read(root, "contrast/scores.json")
    supplements = {k: read(root, k + "/scores.json") for k in ("camera_study", "coverage", "revision", "fragments")}
    assert all(v["complete"] for v in [main, cameras, *supplements.values()])
    paths = sorted(source.glob("traces/*.js"))
    assert len(paths) == main["expected"] == 1920
    assert len(list(regional.glob("frames/*.webp"))) == 8 and cameras["observed"] == 720
    assert {p.stem for p in paths} == {k.stem for k in (source / "frames").glob("*.webp")}
    totals = {k: v["observed"] for k, v in supplements.items()}
    totals.update(primary=main["observed"], regional=cameras["observed"])
    assert sum(totals.values()) == 3696
    measure_joint_intervals(root)
    lines = [
        "# INERTIA and learned temporal attention in robot control", "",
        "Open site/index.html in a browser. Its companion page at contrast/site/index.html follows eight identical physical camera trajectories through raw DINO, causal EMA-DINO and INERTIA. Both readers operate offline.", "",
        f"The six cohorts contain {sum(totals.values()):,} native LIBERO trajectories. "
        "The primary comparison holds the native action budget fixed. Every ten controls the policy predicts a new twenty-command ordered sequence. Each registered seed and start remains in the tables.", "",
        "## Full-dimensional INERTIA and the action mixer", "",
        *table(main["groups"], main["groups"]["familiar"]),
        "", "Familiar instructions were represented in the motor training set. The ten LIBERO-10 instructions were withheld from the original motor fits. A held lift requires concurrent named bilateral grasp and at least 25 mm vertical rise. Native whole-task success uses the full benchmark predicate.", "",
        "## Matched regional camera comparison", "",
        *table({k: v["arms"] for k, v in cameras["groups"].items()}, ("raw","ema","v1c")),
        "", "All three frozen sensors supplied 17 source-whitened 32-dimensional vectors. For each seed, the three ACT motors shared parameter initialization, demonstration indices, training schedule, action cadence and physical start roster.", "",
        "## Counterbalanced demonstration exposure", "",
    ]
    for name, v in supplements["coverage"]["groups"]["long"]["rates"].items():
        lines.append(f"- {name} solved {percent_pair(v)} and physically held the requested object above 25 mm on {percent_pair(v,'held_lift_25mm')}.")
    lines.extend(["", "Each fine-tune used exactly 25 long demonstrations. Their names were selected by a fixed hash before native evaluation. The two actors trained on complementary instructions. The parent had zero long-horizon motor demonstrations. No physical evaluation result selected source examples or checkpoints.", "",
                  "## Controlled interventions", ""])
    for label, study in (("Historical token revision","revision"),("Demonstration retrieval","fragments"),("Temporal camera augmentation","camera_study")):
        sub = supplements[study]
        lines.extend([f"### {label}",""])
        for name,v in sub["score"]["all"]["rates"].items():
            lines.append(f"- {name} solved {percent_pair(v)} and held a named target above 25 mm on {percent_pair(v,'held_lift_25mm')}.")
        lines.append("")
    lines.extend(["All uncertainty intervals, paired disagreements, exact common-prefix comparisons and numerical controls are available in the accompanying JSON. The visual precision replay reuses the eight frozen action sequences. Original v1c visual fitting used all 1,314 familiar demonstrations, including later motor-validation examples. The 379 long demonstrations were excluded from that encoder gradient fit; their geometry was inspected during development. Raw and EMA-DINO use pretrained public DINO. The native camera comparison identifies the delivered systems; it has no equally robot-exposed static-loss v1c control.", ""])
    (root / "FINDINGS.md").write_text("\n".join(lines))
    names = [root / "FINDINGS.md",root / "simultaneous_intervals.json",root / "camera_parity.json", root / "protocol.json", root / "native_scores.json",root / "prefix_audit.json",root / "rows.json",
             root / "contrast/camera_parity.json",root / "contrast/protocol.json",root / "contrast/scores.json",root / "contrast/rows.json",root / "contrast/prefixes.json"]
    for case in supplements:
        names.extend(root / case / f for f in ("protocol.json","scores.json"))
    names.extend([root / "ordinary_camera/camera_study/protocol.json",root / "coverage/source_start_audit.json",root / "revision/negative_control_exact.json"])
    for folder in (root/"axes",root/"offline",root/"spectrum",root/"live_audit",root/"contrast/paired_camera"):
        names.extend(folder.glob("*.json"))
    names.extend((root / "contrast/paired_camera/precision").glob("*.json"))
    for study in (root,root/"contrast",root/"camera_study",root/"coverage",root/"fragments",root/"ordinary_camera/camera_study",root/"revision"):
        # A reused baseline receipt can be an absolute on-pod alias. Include its
        # independently archived canonical copy rather than bundling a host link.
        for folder in ("models","locks"):
            for receipt in (study/folder).glob("*.json"):
                if receipt.is_symlink():
                    canonical=root/receipt.readlink().relative_to("/workspace/overnight_actor")
                    assert canonical.is_file() and not canonical.is_symlink()
                    names.append(canonical)
                else:
                    names.append(receipt)
    names.extend(p for folder in (source,regional) for p in folder.rglob("*") if p.is_file())
    files=sorted(set(names))
    assert all(p.is_file() and not p.is_symlink() for p in files)
    checksums={str(p.relative_to(root)):digest(p) for p in files}
    target=root/"temporal_attention_evidence.zip"
    temp=target.with_suffix(".part")
    with zipfile.ZipFile(temp,"w",compression=zipfile.ZIP_DEFLATED,compresslevel=3) as z:
        for p in files:
            key=str(p.relative_to(root))
            z.write(p,key,compress_type=zipfile.ZIP_STORED if p.suffix in (".webp",".pdf",".png") else zipfile.ZIP_DEFLATED)
        z.writestr("SHA256SUMS","".join(f"{h}  {k}\n" for k,h in checksums.items()))
    with zipfile.ZipFile(temp) as z:
        assert z.testzip() is None
        for name, expected in checksums.items():
            with z.open(name) as handle:
                assert hashlib.file_digest(handle, "sha256").hexdigest() == expected
    temp.replace(target)
    receipt=dict(native_rosters=totals,scientific_files=len(files),archive_sha256=digest(target),bytes=target.stat().st_size,reader="site/index.html")
    (root/"evidence_release.json").write_text(json.dumps(receipt,indent=2))
    print(json.dumps(receipt))


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("root",type=Path)
    pack(parser.parse_args().root)
