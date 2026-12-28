"""Audit native fork equality and analyze locked recovery policies at complete task level."""
import collections
import json
import os
from pathlib import Path

import numpy as np

R = Path(os.getenv("ACQUISITION_ROOT", "/workspace/evidence"))
S = R / "recovery"


def summarize_path(f, decision):
    idx = int(f["truth_target"])
    target = str(f["truth_objects"][idx])
    z = f["truth_positions"][:, idx, 2] - f["truth_z0"][idx]
    grasp = f["truth_grasp"][:, idx].astype(bool)
    held = (z >= .025) & grasp
    sustained = held[2:] & held[1:-1] & held[:-2]
    clauses = json.loads(str(f["truth_clause_names"]))
    vals = f["truth_clauses"].astype(bool)
    relevant = [j for j, c in enumerate(clauses) if len(c) >= 3 and c[0].lower() in ("in", "on") and c[1] == target]
    place = any(vals[max(decision, 0):, j].any() and not vals[0, j] for j in relevant)
    after = sustained[max(0, decision-2):]
    return dict(goal=int(f["goal"]), acquired_after_decision=int(after.any()), named_placement=int(place),
                placement_supported=bool(relevant), calls=int(f["started"] >= 0),
                terminal_tick=int(f["terminal_tick"]), started=int(f["started"]),
                ever_acquired=int(sustained.any()), terminal_target_height_mm=float(z[-1]*1000))


def contrast(a, b, tasks):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    if not len(a):
        return None
    d = a - b
    groups = sorted(set(tasks))
    sums = np.array([d[tasks == key].sum() for key in groups])
    counts = np.array([(tasks == key).sum() for key in groups])
    draw = np.random.default_rng(999).integers(len(groups), size=(5000, len(groups)))
    boot = sums[draw].sum(1) / counts[draw].sum(1)
    return dict(n=len(d), tasks=len(groups), a=int(a.sum()), b=int(b.sum()),
                wins=int((d > 0).sum()), losses=int((d < 0).sum()), difference=float(d.mean()),
                task_cluster_ci95=np.quantile(boot, [.025, .975]).tolist())


def main():
    proto = json.loads((S/"protocol.json").read_text())
    lock = json.loads((S/"decision_lock.json").read_text())
    specs = [json.loads(v) for v in (S/"manifest.jsonl").read_text().splitlines()]
    modes = proto["native_branches"]
    records = {}
    live = []
    tally = collections.Counter()
    for r in specs:
        uid, split = r["id"], r["split"]
        with np.load(S/"prefix"/split/(uid+".npz")) as f:
            decision = int(f["decision"])
            initial = str(f["initial"])
            expected = json.loads(str(f["prefix_hash"]))
            early = int(f["source_close"])+3
        actions = {}
        records[uid] = {}
        runs = list(modes)
        if split == "test" and r["init"] == 38 and r["mode"] in ("nominal", "offset_far", "slip"):
            runs.append("live")
        for arm in runs:
            folder = "live" if arm == "live" else "branches"
            with np.load(S/folder/split/(uid+"_"+arm+".npz")) as f:
                assert initial == str(f["initial"]), (uid, arm, "initial")
                s = summarize_path(f, decision)
                hashes = json.loads(str(f["prefix_hash"]))
                until = s["started"] if s["started"] != -1 else s["terminal_tick"]
                for tick, value in expected.items():
                    if int(tick) <= until:
                        assert hashes.get(tick) == value, (uid, arm, tick)
                        tally["verified_prefix_digests"] += 1
                records[uid][arm] = s
                actions[arm] = f["actions"].copy()
                tally[split+"/"+arm] += 1
                if arm == "live":
                    prediction = json.loads(str(f["online_score"]))
                    intended = lock["choices"]["prefix_all_decision_b50"][uid]
                    did = "decision" if s["calls"] else "carry"
                    # If the simulation had already succeeded, earlier termination precludes a decision.
                    live.append(dict(id=uid, task=r["task_name"], intended=intended, actual=did,
                                     score=prediction, gate_reached=s["terminal_tick"]>=decision,
                                     recombined_goal=records[uid][intended]["goal"], actual_goal=s["goal"],
                                     same_length=s["terminal_tick"]==records[uid][intended]["terminal_tick"],
                                     same_applied_commands=np.array_equal(actions[intended], actions[arm])))
        for arm in runs:
            if arm == "carry":
                continue
            valid = records[uid][arm]["started"]
            if valid < 0:
                valid = min(len(actions[arm]), len(actions["carry"]))
            assert np.array_equal(actions["carry"][:valid], actions[arm][:valid]), (uid, arm, "commands")
            tally["common_prefix_action_ticks"] += valid
    assert len(live) == 27
    tests = [r for r in specs if r["split"] == "test"]
    assert len(tests) == len(lock["choices"]["always_carry"]) == proto["n_test"]
    groups = {"all": tests, "familiar": [r for r in tests if not r["heldout"]],
              "heldout_instruction": [r for r in tests if r["heldout"]]}
    for k in sorted(set(r["mode"] for r in tests)):
        groups["physical_"+k] = [r for r in tests if r["mode"] == k]
    policy_stats = {}
    checks = {}
    extracts = {}
    costs = {}
    bases = ["always_carry", "hash_matched_prefix_calls", "hash_matched_sequential_times", "privileged_condition_return_budget", "prefix_state_decision_b50",
             "causal_all_decision_b50", "last_all_decision_b50", "prefix_all_decision_b50"]
    endpoints = ["goal", "named_placement", "acquired_after_decision"]
    for split, rows in groups.items():
        ids = [r["id"] for r in rows]
        tasks = np.array([r["task_name"] for r in rows])
        scores = {}
        costs[split] = {}
        checks[split] = {}
        extracts[split] = {}
        for name, choices in lock["choices"].items():
            result = [records[i][choices[i]] for i in ids]
            scores[name] = {e: np.array([v[e] for v in result]) for e in endpoints}
            costs[split][name] = dict(n=len(ids), tasks=len(set(tasks)), requested=sum(choices[i]!="carry" for i in ids),
                    executed=sum(v["calls"] for v in result), total_steps=sum(v["terminal_tick"] for v in result),
                    goal=int(scores[name]["goal"].sum()), placement_eligible=sum(v["placement_supported"] for v in result))
            extracts[split][name] = {task: [int(scores[name]["goal"][tasks==task].sum()), int((tasks==task).sum())] for task in sorted(set(tasks))}
        for name, sc in scores.items():
            checks[split][name] = {base: {e:contrast(sc[e], scores[base][e], tasks) for e in endpoints} for base in bases}
        gains = np.array([records[i]["decision"]["goal"] - records[i]["carry"]["goal"] for i in ids])
        policy_stats[split] = dict(n=len(ids), decision_only=int((gains>0).sum()), carry_only=int((gains<0).sum()),
                     both_goal=sum(records[i]["decision"]["goal"] and records[i]["carry"]["goal"] for i in ids),
                     neither_goal=sum(not(records[i]["decision"]["goal"] or records[i]["carry"]["goal"]) for i in ids),
                     four_branch_goal_ceiling=sum(max(records[i][k]["goal"] for k in modes) for i in ids))
    out = dict(physical_paths=dict(tally), live=live, options=policy_stats, budgets=costs, contrasts=checks,
               task_goals=extracts, cases=records)
    tmp = S/"outcomes.part"
    tmp.write_text(json.dumps(out,indent=1,allow_nan=False)+"\n")
    tmp.replace(S/"outcomes.json")
    print("Archived", dict(tally), "native paths and", len(live), "online replicates",flush=True)


if __name__ == "__main__":
    main()
