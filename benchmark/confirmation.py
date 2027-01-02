"""Reserve a distinct reset panel for testing changes suggested by the first panel."""
import argparse
import json
from pathlib import Path

from benchmark.registry import STUDY, fingerprint, seal
from benchmark.score import held_cases


def register(primary, extension):
    extension.mkdir(parents=True, exist_ok=True)
    reference = held_cases(primary)
    source = json.loads((primary / "source_starts.json").read_text())["cases"]
    layouts = (25, 49)
    if set(layouts) & {r["layout"] for r in [*reference.values(), *source]}:
        raise ValueError("A confirmation layout overlaps the primary study")
    roster = []
    for layout in layouts:
        for row in reference.values():
            if row["layout"] != 17:
                continue
            cid = f"{row['suite']}_t{row['task']:02d}_i{layout:02d}"
            noise = int(fingerprint(f"{STUDY}/confirmation/{cid}")[:8], 16)
            roster.append(dict(row, layout=layout, id=cid, noise=noise))
    if len({r["id"] for r in roster}) != 80:
        raise ValueError("Incomplete confirmation roster")
    digest = seal(extension/"held.json", dict(cases=roster))
    return seal(extension/"registration.json", dict(study=STUDY+"_confirmation",
                files={"held.json":digest}, held_starts=len(roster), layouts=layouts,
                freeze="Select checkpoint, procedure and reference before opening results. Score both arms from fresh reset."))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("primary", type=Path)
    p.add_argument("extension", type=Path)
    a = p.parse_args()
    print(register(a.primary, a.extension))
