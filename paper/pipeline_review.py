"""Build the offline project review from recorded evidence on the research drive."""
import argparse
import base64
import json
import mimetypes
import re
import subprocess
from pathlib import Path

from bs4 import BeautifulSoup

HERE = Path(__file__).resolve().parent


def inline(path):
    kind = mimetypes.guess_type(path.name)[0]
    return f"data:{kind};base64," + base64.b64encode(path.read_bytes()).decode()


def appendix(path):
    html = subprocess.run(["pandoc", "-f", "latex", "-t", "html5", "--mathml", str(path)],
                          capture_output=True, text=True, check=True).stdout
    doc = BeautifulSoup(html, "html.parser")
    for img in doc.select("img[src]"):
        img["src"] = inline(path.parent / img["src"])
        img["class"] = ["wide"]
        img["loading"] = "lazy"
    for node in doc.select("[id]"):
        del node["id"]
    for table in doc.select("table"):
        table.wrap(doc.new_tag("div", attrs={"class": "scroll"}))
    return str(doc)


def build(root, output):
    paper = root / "full_chunks_dec25/paper"
    multi = root / "multichunk"
    lift = multi / "lift_pairs"
    display = multi / "display"
    demo = json.loads((display / "trajectories.json").read_text())["episodes"][0]
    for frame in demo["frames"]:
        frame["image"] = inline(display / frame["image"])
    lift_results = json.loads((lift / "results.json").read_text())
    data = dict(demo=demo, metrics=lift_results["metrics"])
    replacements = {
        "PAYLOAD": json.dumps(data, separators=(",", ":")).replace("<","\\u003c"),
        "MOVIE": inline(lift / "same_command_lift.mp4"),
        "POSTER": inline(lift / "same_command_lift.jpg"),
        "ARCH": inline(paper / "architecture.png"),
        "FEATURES": inline(root / "walkthrough/figures/spatial-feature-images.png"),
        "HDD": root.resolve().as_uri(), "REPO": HERE.parent.as_uri(),
    }
    for key, name in [("NATIVE","native_results"),("FORK","fork_results"),("FORECAST","forecast_results")]:
        replacements[key] = appendix(paper / (name + ".tex"))
    template = (HERE / "pipeline_review.html.in").read_text()
    result = re.sub(r"@@([A-Z]+)@@", lambda m: replacements[m[1]], template)
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    build(args.root, args.output)
