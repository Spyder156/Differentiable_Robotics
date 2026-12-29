"""Assemble and verify the portable offline reader for the closed native study."""
import argparse
import hashlib
import json
from pathlib import Path
import zipfile


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def pack(root):
    mandatory = ["architecture.pdf", "architecture.png", "architecture.svg", "native_results.json",
                 "native_verified.json", "lineage_audit.json", "event_alignment.json", "protocol.json",
                 "compact_complete.json", "mature_complete.json", "strong_reference_parity.json", "constant6_control.json",
                 "geometry/turn_11/native_turns.png", "geometry/turn_11/fp32_replay.json",
                 "displacement/replay.html", "displacement/replay.png", "displacement/replay_selection.json",
                 "displacement/native_scores.json", "displacement/complete.json"]
    files = [root / f for f in mandatory]
    files += sorted((root / "stories").glob("*"))
    files += [p for p in (root / "viewer").rglob("*") if p.is_file()]
    files += [p for p in (root / "capable_complete.json", root / "return_heads_complete.json") if p.exists()]
    named = {str(p.relative_to(root)): p for p in files}
    named["README.md"] = Path(__file__).with_name("README.md")
    final = root / "native-reader.zip"
    tmp = final.with_suffix(".zip.part")
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as archive:
        for name, path in sorted(named.items()):
            archive.write(path, name)
        archive.writestr("START.html", '<!doctype html><meta charset="utf-8"><meta http-equiv="refresh" content="0; url=viewer/index.html"><a href="viewer/index.html">Open the native visual reader</a>')
    with zipfile.ZipFile(tmp) as archive:
        assert archive.testzip() is None
        assert set(archive.namelist()) == set(named) | {"START.html"}
    tmp.replace(final)
    (root / "reader_receipt.json").write_text(json.dumps(dict(archive=final.name,sha256=digest(final),
        bytes=final.stat().st_size,entries=len(named)+1,first_page="START.html",
        native_receipt=digest(root/"native_verified.json")),indent=2)+"\n")


if __name__ == "__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    pack(p.parse_args().root)
