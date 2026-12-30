"""Assemble the research page from the verified replay, figure and experiment exports."""
import argparse
import html
import json
import shutil
import zipfile
from pathlib import Path

SOURCE = Path(__file__).resolve().parent
REPO = SOURCE.parents[1]
STUDY = Path("/media/raghav/HardDrive1/ActionTokenisation/fair_motion")
STATUS = {"green": "Supported", "yellow": "Mixed", "red": "Weak point"}


def evidence_rows():
    rows = []
    for color, title, stat, detail, *link in json.loads((SOURCE / "page/findings.json").read_text()):
        more = ""
        if link:
            url, label = map(html.escape, link)
            more = f' <a href="{url}">{label} ↗</a>'
        rows.append(
            f'<details class="evidence {color}"><summary><span class="chip">{STATUS[color]}</span>'
            f'<span class="fact">{html.escape(title)}</span><span class="stat">{html.escape(stat)}</span>'
            f'</summary><p class="detail">{html.escape(detail)}{more}</p></details>'
        )
    return "\n".join(rows)


def build(study):
    target = study / "project"
    evidence = target / "evidence"
    evidence.mkdir(parents=True, exist_ok=True)
    for path in [study / "reader/dino_trajectory.pdf", study / "reader/bend/episode_58.pdf",
                 study / "overview/displacement-replication-loss.pdf", REPO / "artifacts/fair_motion/benchmarks.json",
                 REPO / "artifacts/fair_motion/RESULTS.md"]:
        shutil.copy2(path, evidence / path.name)
    recordings = json.loads((target / "recordings/manifest.json").read_text())["examples"]
    replays = json.loads((target / "media/replays.json").read_text())
    camera_receipt = study / "project_hd_source/manifest.json"
    if camera_receipt.is_file():
        shutil.copy2(camera_receipt, evidence / "camera-recovery.json")
    in_player = {Path(case["rrd"]).name for case in replays["cases"]}
    extras = []
    for recording in recordings:
        filename = recording["file"]
        if filename in in_player:
            continue
        title = html.escape(recording["instruction"].capitalize())
        extras.append(f'<div class="extra">{title} · {recording["updates"]:,} updates &nbsp; '
                      f'<a class="http-viewer" href="recordings/viewer/?file={filename}">Open in Rerun ↗</a>'
                      f'<a href="recordings/{filename}" download>.rrd ↓</a></div>')
    panels = []
    for letter, label in zip("abcd", ["Camera and robot observations", "Temporal mixing", "Full-dimensional turn", "Action decoder and feedback"]):
        url = f"figures/architecture-panel-{letter}.svg"
        panels.append(f'<a href="{url}" target="_blank" rel="noopener"><img loading="lazy" src="{url}" alt="{label}"></a>')
    page = (SOURCE / "page/index.html").read_text().replace("<!--FINDINGS-->", evidence_rows())
    receipt_link = '<a href="evidence/camera-recovery.json">Camera verification ↗</a>' if camera_receipt.is_file() else ""
    page = page.replace("<!--CAMERA_RECEIPT-->", receipt_link)
    page = page.replace("<!--MOBILE_PANELS-->", "".join(panels)).replace("<!--EXTRA_RECORDINGS-->", "".join(extras))
    page = page.replace("__REPLAYS__", json.dumps(replays, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/"))
    (target / "index.html").write_text(page)
    for name in ["viewer.js", "design.css"]:
        shutil.copy2(SOURCE / "page" / name, target / name)
    return target


def package(target):
    output = target.parent / "motion-tokenization-project.zip"
    stage = output.with_suffix(".partial")
    with zipfile.ZipFile(stage, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        manifest = target / "media/replays.json"
        replays = json.loads(manifest.read_text())
        assets = {manifest, target / replays["hero"]["front"], target / replays["hero"]["wrist"]}
        for case in replays["cases"]:
            for stream in (case["ours"], case["stock"]):
                for view in (stream, *stream.get("eyes", {}).values()):
                    assets.update(target / path for path in view.get("atlases", [view["atlas"]]))
        for name in ["index.html", "design.css", "viewer.js", "figures", "recordings", "evidence"]:
            item = target / name
            if item.is_dir():
                assets.update(p for p in item.rglob("*") if p.is_file())
            else:
                assets.add(item)
        for path in sorted(assets):
            archive.write(path, path.relative_to(target))
    with zipfile.ZipFile(stage) as archive:
        error = archive.testzip()
        if error:
            raise RuntimeError(f"ZIP verification failed for {error}")
    stage.replace(output)
    print(output)


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--study", type=Path, default=STUDY)
    args.add_argument("--package", action="store_true")
    options = args.parse_args()
    target = build(options.study)
    if options.package:
        package(target)

