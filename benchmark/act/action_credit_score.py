"""Verify the paired ordered-action study from checkpoints and real robot tapes."""
import argparse
import csv
import json
import time
from collections import defaultdict

import numpy as np

from benchmark.act.neutral_score import read, sha
from pathlib import Path


ARMS = ("fixed_return", "geometry_detached", "geometry_joint")


def verify(root):
    folder = root / "action_credit"
    done = read(folder / "native_complete.json")
    protocol = sha(folder / "code/action_credit_protocol.json")
    if done["status"] == "skipped":
        summary = dict(**done, protocol=protocol)
    else:
        assert done == dict(status="complete", source=120, held=320)
        roster = read(folder / "enrollment.json")
        lock = read(folder / "weight_lock.json")
        assert sha(folder / "enrollment.json") == lock["roster"] and protocol == lock["protocol"]
        assert len(roster["held"]) == 80 and len(roster["source"]) == 40
        fits, source, terminal = {}, {}, {}
        for arm in ARMS:
            fit = read(folder / "fit" / arm / "step_2000.json")
            old = "native_return" if arm == "fixed_return" else "geometry_return"
            motor = folder / "models" / (arm + "_bc.pt")
            final = folder / "models" / (arm + ".pt")
            assert sha(root / "models" / (old + "_40000.pt")) == fit["parent"]
            assert fit["step"] == 2000 and fit["arm"] == arm
            model, final_meta = read(motor.with_suffix(".json")), read(final.with_suffix(".json"))
            version = sha(motor)
            assert model["sha256"] == final_meta["parent"] == version
            assert lock["weights"][arm] == final_meta["sha256"] == sha(final)
            fits[arm] = fit
            outcomes = []
            for i in range(0, 40, 8):
                receipt = folder / "return" / arm / f"group_{i}.json"
                rec = read(receipt)
                assert rec["before"] == version and rec["after"] == sha(receipt.with_suffix(".pt"))
                assert rec["conditional_action_drift"] == 0
                for c, term in zip(roster["source"][i:i + 8], rec["episode_terms"], strict=True):
                    cid = c["id"]
                    p = folder / "runs/source" / arm / (cid + ".npz")
                    r = read(p.with_suffix(".json"))
                    assert r["checkpoint_sha256"] == version and sha(p) == r["raw_sha256"]
                    assert r["noise"] == c["noise"] and r["case_id"] == cid == term["id"]
                    assert r["success"] == int(all(r["goals"])) and term["coefficient"] == 2*r["success"]-1
                    with np.load(p, allow_pickle=False) as tape:
                        assert term["openings"] == len(tape["launch"]) == r["plans"]
                        assert np.all(tape["coefficient"] == term["coefficient"])
                    outcomes.append(r["success"])
                    terminal.setdefault(cid, set()).add((r["initial_sha256"], r["sensors_sha256"]))
                version = rec["after"]
            assert version == final_meta["latest"]
            source[arm] = sum(outcomes)
        assert len(terminal) == 40 and all(len(v) == 1 for v in terminal.values())
        assert len({v["source_draw_sha"] for v in fits.values()}) == 1
        assert fits["geometry_joint"]["first"]["first_forward"] == fits["geometry_detached"]["first"]["first_forward"]
        assert fits["geometry_joint"]["first"]["clock_grad"] > 0 == fits["geometry_detached"]["first"]["clock_grad"]
        assert lock["weights"]["geometry_joint"] == lock["weights"]["geometry_joint_fixed10"]
        rows, starts, scores = [], defaultdict(set), {}
        for arm, weight in lock["weights"].items():
            values, controls, plans = {}, 0, 0
            for c in roster["held"]:
                cid = c["id"]
                p = folder / "runs/held" / arm / (cid + ".npz")
                record = read(p.with_suffix(".json"))
                assert record["checkpoint_sha256"] == weight and record["raw_sha256"] == sha(p)
                assert record["success"] == int(all(record["goals"])) and record["noise"] == c["noise"]
                starts[cid].add((record["initial_sha256"], record["sensors_sha256"]))
                with np.load(p, allow_pickle=False) as tape:
                    opens = tape["launch"]
                    n = len(tape["action"])
                    assert n == record["controls"] and len(opens) == record["plans"]
                    if arm in ("fixed_return","geometry_joint_fixed10"):
                        np.testing.assert_array_equal(opens, np.arange(0,n,10))
                    else:
                        for b in range(n // 60):
                            assert ((opens >= 60*b) & (opens < 60*(b+1))).sum() == 6
                values[cid] = record["success"]
                plans += len(opens)
                controls += n
                rows.append(dict(arm=arm, case_id=cid, success=record["success"], plans=len(opens),
                                 controls=n, raw_sha256=record["raw_sha256"], initial_sha256=record["initial_sha256"]))
            scores[arm] = dict(solves=sum(values.values()), calls_per100=100*plans/controls, values=values)
        assert len(rows) == 320 and len(starts) == 80 and all(len(v) == 1 for v in starts.values())
        effects = {}
        for ref in ("geometry_detached", "fixed_return", "geometry_joint_fixed10"):
            per_task = defaultdict(list)
            for case in roster["held"]:
                cid = case["id"]
                effect = scores["geometry_joint"]["values"][cid] - scores[ref]["values"][cid]
                per_task[case["suite"], case["task"]].append(effect)
            assert len(per_task) == 40 and all(len(v)==2 for v in per_task.values())
            d = np.array(list(per_task.values()))
            by_task = d.mean(1)
            lo,hi = 100*np.quantile(np.random.default_rng(461).choice(by_task,(10000,40)).mean(1),[.025,.975])
            effects[ref] = dict(wins=int((d>0).sum()), losses=int((d<0).sum()), pp=100*float(d.mean()),
                                interval_pp=[float(lo),float(hi)])
        with (folder / "held.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        for s in scores.values():
            s.pop("values")
        stats = dict(held=scores, joint_vs=effects, source_solves=source, full_fits=fits)
        (folder / "scores.json").write_text(json.dumps(stats, indent=2) + "\n")
        summary = dict(**done, protocol=protocol, scores_sha256=sha(folder/"scores.json"),
                       case_sha256=sha(folder/"held.csv"), weights=lock["weights"])
    tmp = folder / "verified.tmp"
    tmp.write_text(json.dumps(summary, indent=2) + "\n")
    tmp.replace(folder / "verified.json")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--wait", action="store_true")
    args = p.parse_args()
    dest = args.root / "action_credit"
    if args.wait:
        deadline = read(args.root/"worker/clock.json")["deadline_epoch"] + 900
        while time.time() < deadline and not (dest/"verified.json").is_file():
            receipt = dest/"native_complete.json"
            if receipt.is_file():
                if read(receipt)["status"] == "skipped" or (
                    len(list((dest/"runs").glob("*/*/*.npz"))) == 440
                    and len(list((dest/"return").glob("*/*.pt"))) == 15
                    and len(list((dest/"models").glob("*.pt"))) == 6):
                    print(json.dumps(verify(args.root)), flush=True)
                    break
            time.sleep(45)
    else:
        print(json.dumps(verify(args.root)))
