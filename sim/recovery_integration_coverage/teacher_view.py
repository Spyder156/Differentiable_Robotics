"""Show the recovery demonstration controller beside its student on the same held-out starts."""
import json
import shutil
import sys
from pathlib import Path

from view import HERE, atlas, read


def main(root):
    teacher = root / "coverage_teacher"
    training = root / "coverage"
    out = root / "reader/coverage-teacher"
    (out / "frames").mkdir(parents=True, exist_ok=True)
    reference = read(teacher / "summary.json")
    policy = read(training / "summary.json")
    cases = []
    names = {"ordinary": "Ordinary ACT", "early": "Reference controller · early entry",
             "late": "Reference controller · late entry", "learned": "Broader learned controller · late entry"}
    for row in policy["rows"]:
        case = row["id"]
        filename = case + ".npz"
        paths = {"ordinary":training/"test/carry"/filename, "early":teacher/"early"/filename,
                 "late":teacher/"late"/filename, "learned":training/"test/late_expanded"/filename}
        methods = {}
        for key, path in paths.items():
            film = atlas.save_film(path, out)
            methods[key] = dict(frames=film["times"], image=film["src"], success=film["goal"],
                                decision=film["switch"], terminal=film["steps"])
        cases.append(dict(id=case, task=row["task"], layout=row["layout"], mode=row["mode"],
                          instruction=film["instruction"], arms=methods))
    panels = {}
    match = {"all":"all","familiar":"previously_supervised","newly_taught":"newly_supervised","withheld":"withheld"}
    for key, group in reference["panels"].items():
        goals = {k:group[k] for k in ("ordinary","early","late")}
        goals["learned"] = policy["panels"][match[key]]["goal"]["late_expanded"]
        panels[key] = dict(n=group["n"], goals=goals)
    intro = ("The reference controller has a successful demonstration and its grasp phase. It can reopen, retract and use live vision to retarget the grasp. "
             "The student was trained on corrective examples and generates new actions from ordinary observations. We ran the reference controller after seeing the first student results to ask how many fresh tasks were physically recoverable with that stronger information.")
    payload = dict(title="Can the reference controller recover the fresh scenes?", intro=intro,
                   names=names, cases=cases, panels=panels)
    (out/"data.js").write_text("window.STUDY="+json.dumps(payload, separators=(",",":"))+";\n")
    shutil.copyfile(HERE.parent/"recovery_integration_mechanism/replays.html", out/"index.html")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
