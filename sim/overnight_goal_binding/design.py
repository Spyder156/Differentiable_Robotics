"""Seal a same-object, same-world comparison of competing instructed destinations."""
import hashlib
import json
import re
import sys
from pathlib import Path

PAIRS = {
    "bowl": [(8, 10, "put_the_bowl_on_the_plate", "akita_black_bowl_1", "plate_1"),
             (1, 17, "put_the_bowl_on_the_stove", "akita_black_bowl_1", "flat_stove_1_cook_region")],
    "bottle": [(9, 11, "put_the_wine_bottle_on_the_rack", "wine_bottle_1", "wine_rack_1_top_region"),
               (2, 14, "put_the_wine_bottle_on_top_of_the_cabinet", "wine_bottle_1", "wooden_cabinet_1_top_side")],
}
ARMS = [("fixed", "own"), ("direct", "own"), ("turn", "own"), ("turn", "other_clock")]
SEEDS = [11, 22, 33]
INITS = [9, 23, 41]


def sha(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        while buf := f.read(2**20):
            h.update(buf)
    return h.hexdigest()


def section(s, label):
    start = s.index("(:" + label)
    depth = 0
    for j in range(start, len(s)):
        depth += int(s[j] == "(") - int(s[j] == ")")
        if depth == 0:
            return " ".join(s[start:j+1].split())
    raise ValueError(label)


def register(root):
    bddl = Path("/workspace/sim/LIBERO/libero/libero/bddl_files/libero_goal")
    world = {}
    cases = []
    for pair, destinations in PAIRS.items():
        entries = []
        for scene_id, word_id, file, obj, target in destinations:
            p = bddl / (file + ".bddl")
            text = p.read_text()
            settings = [section(text, k) for k in ("regions", "fixtures", "objects", "init")]
            assert f"(on {obj} {target})" in section(text, "goal").lower()
            entries.append(settings)
            world[file] = sha(p)
            for i in INITS:
                for request in (0, 1):
                    cases.append(dict(pair=pair, origin=scene_id, init=i, request=request))
        assert entries[0] == entries[1], pair
    weights = {}
    for model in ("fixed","direct","turn"):
        for seed in SEEDS:
            name = f"{model}_{seed}"
            lock = json.loads((root/"locks"/(name+".json")).read_text())
            weights[name] = sha(root/"models"/(name+".pt"))
            assert lock["weight"] == weights[name]
    p = root/"goals"/"protocol.json"
    p.parent.mkdir(exist_ok=True)
    spec = dict(cases=cases, weights=weights, seeds=SEEDS, arms=ARMS, pairs=PAIRS, world=world,
        source={f:sha(root/"goal_code"/f) for f in ("design.py","server.py","rollout.py")},
        primary="First of two official, mutually exclusive destination predicates attained on the instructed object within 300 native controls. Count all assigned trials, timeouts and incorrect destinations.",
        isolation="Each start is reconstructed from the same original BDDL and init under each requested destination. Both candidate BDDLs must share region declarations, objects, fixtures and initial constraints. The policy sees the requested text and ordinary sensors. The evaluator uses the two native predicates and stops at first completion of either. Same physical layout and common allocation uniform across instructions.",
        within_actor="For the geometric actor retain the requested goal in the motor and change only which goal the same mixer receives for boundary decisions. On identical observed histories also save both signed changes, timing probabilities and candidate motor differences. Two task pairs, twelve distinct world states, three trained motor seeds.",
        scope="Focused competing-destination experiment in familiar manipulation scenes. Initial layouts are native benchmark variants. This panel cannot estimate general LIBERO success.")
    spec = json.loads(json.dumps(spec))
    if p.exists():
        assert json.loads(p.read_text()) == spec
    else:
        assert not list((root/"goals").glob("native/*/*.npz"))
        p.write_text(json.dumps(spec,indent=2)+"\n")
    return spec


if __name__ == "__main__":
    register(Path(sys.argv[1]))

