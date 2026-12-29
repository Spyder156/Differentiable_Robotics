"""Run the supplied recovery motor at both recorded opportunities in fresh matched scenes."""
import json
import numpy as np
from driver import ROOT, HORIZON, h, photo
from live import vector
from stream import save, finish


def run(row, prefix, stage):
    case = row["id"]
    obs = yield ("reset", dict(cmd="reset", row=row))
    assert obs["initial"] == str(prefix[case + "__initial"])
    target = obs["target"]
    carry = prefix[case + "__a"]
    fork = int(prefix[case + "__" + stage])
    history = {k: [] for k in ("a","q","physics","front","wrist_hash","frames","rgb","wrist","grasp","rise")}
    for tick in range(HORIZON[row["meta"]["suite"]] + 1):
        for key, value in (("q",obs["q"]),("physics",obs["physics"]),("front",h(obs["img"])),
                           ("wrist_hash",h(obs["wrist"])),("grasp",obs["grasp"][target]),("rise",obs["rise"][target])):
            history[key].append(value)
        done = obs["done"] or tick == HORIZON[row["meta"]["suite"]]
        if tick % 8 == 0 or done:
            history["frames"].append(tick)
            history["rgb"].append(photo(obs["img"]))
            history["wrist"].append(photo(obs["wrist"]))
        if done:
            break
        packet = dict(cmd="step", a=carry[tick].tolist()) if fork < 0 or tick < fork else dict(cmd="retry", age=tick-fork)
        obs = yield ("step", packet)
        history["a"].append(obs["applied"])
    data = {k: np.asarray(v) for k, v in history.items()}
    data.update(id=case, instruction=row["meta"]["instruction"], initial=str(prefix[case+"__initial"]),
                fork=fork, success=bool(obs["done"]), steps=tick, launch=np.empty(0, dtype=int))
    save(f"coverage_teacher/{stage}/{case}.npz", data)


def main():
    rows = json.loads((ROOT/"coverage_protocol.json").read_text())["target"]
    with np.load(ROOT/"coverage_teacher_prefix.npz") as src:
        prefix = dict(src)
    def case(r):
        for stage in ("early", "late"):
            yield from run(r, prefix, stage)
    vector(rows, 2, case)


if __name__ == "__main__":
    try:
        main()
    finally:
        finish()
