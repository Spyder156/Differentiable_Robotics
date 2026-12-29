"""Recompute integrity and freeze complete matched native cohorts for the local paper."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

from score import sha


def write(path, data):
    tmp=path.with_suffix(".part");tmp.write_text(json.dumps(data,indent=2)+"\n");tmp.replace(path)


def main(root,final):
    logs={r["name"]:r["sha256"] for line in (root/"transfer.jsonl").read_text().splitlines()
          if line.strip() for r in [json.loads(line)]}
    results=json.loads((root/"native_results.json").read_text())
    roster=json.loads((root/"protocol.json").read_text())["cases"][:40]
    trial_ids={c["id"] for c in roster}
    for level in ("compact","mature","capable","return_heads"):
        prefix={"compact":"","mature":"mature_","capable":"strong_","return_heads":"reward_fixed_"}[level]
        modes=("turn","direct") if level=="return_heads" else ("fixed","direct","turn")
        tags=[prefix+m+"_11" for m in modes]
        dest=root/(level+"_complete.json")
        if dest.exists():
            continue
        exact={}
        valid=True
        for tag in tags:
            files=[r for r in results["rows"] if r["tag"]==tag and r["init"]==12]
            if {r["id"] for r in files} != trial_ids:
                valid=False;break
            for row in files:
                assert sha(root/row["path"])==row["sha256"]==logs[row["path"]]
                exact[row["path"]]=row["sha256"]
        if not valid:
            continue
        groups={tag:sorted([r for r in results["rows"] if r["tag"]==tag and r["init"]==12],key=lambda r:r["id"])
                for tag in tags}
        strict=sum(all(groups[t][i]["start"]==groups[tags[0]][i]["start"] for t in tags) for i in range(40))
        rec=dict(cohort=level,tags=tags,conditions=len(tags),common_starts=40,physical_rollouts=len(exact),
                 exact_receipts=exact,all_four_reset_hashes_equal=strict,protocol_sha256=sha(root/"protocol.json"),
                 native={tag:results["goals"][tag]["first"] for tag in tags},
                 cadence="Two genuinely decoded proposals in every complete 20-control window; all applied motors reconstructed exactly from the held plan and its launched age.",
                 controls=sum(i["steps"] for group in groups.values() for i in group),
                 paid_queries=sum(i["queries"] for group in groups.values() for i in group))
        write(dest,rec)
    if not final:
        return
    assert (root/"compact_complete.json").exists() and (root/"mature_complete.json").exists()
    rows=results["rows"];files={r["path"]:sha(root/r["path"]) for r in rows}
    assert all(files[r["path"]]==r["sha256"]==logs[r["path"]] for r in rows)
    native=set(str(p.relative_to(root)) for p in (root/"trials").glob("*/*.npz"))
    assert native==set(files)
    dependencies={}
    for folder in ("locks","locks_next","locks_strong","producer"):
        for p in sorted((root/folder).rglob("*")):
            if p.is_file():
                dependencies[str(p.relative_to(root))]=sha(p)
    record=dict(physical_trajectories=len(rows),unique_layout_tasks=len({r["id"]for r in rows}),
                physically_applied_controls=sum(r["steps"]for r in rows),actual_decoder_calls=sum(r["queries"]for r in rows),
                condition_counts={t:len([r for r in rows if r["tag"]==t]) for t in sorted({r["tag"] for r in rows})},
                full_cohorts={p.name:sha(p) for name in ("compact", "mature", "capable", "return_heads")
                              if (p:=root/(name+"_complete.json")).exists()},
                registration={f:sha(root/f) for f in ("protocol.json","schedule_crossover.json","continuation.json","reward_complete.json")},
                execution_source=dependencies,results=sha(root/"native_results.json"),traces=files,
                lineage=sha(root/"lineage_audit.json"),source_width_parity=sha(root/"source_width_parity.json"),
                exact_base=sha(root/"strong_reference_parity.json"),event_alignment=sha(root/"event_alignment.json"),
                exact_turn=sha(root/"geometry/turn_11/fp32_replay.json"),viewer=sha(root/"viewer/index.html"),
                concerns="All comparisons use frozen original camera weights, registered source-only policies and shared layouts. Unequal terminal observation lengths affect total call counts. Conditional reach/grasp labels are post hoc. The source demonstration clock is 10 Hz; the ordinary native loop is 20 Hz. Temporal encoder pretraining used existing robot images. Dataset has simulation dynamics and one start per task in the primary panel.")
    constant = root / "constant6_control.json"
    if constant.exists():
        record["registration"]["constant6_control.json"] = sha(constant)
    shift = root / "displacement" / "complete.json"
    if shift.is_file():
        record["displacement_native_rollouts"] = json.loads(shift.read_text())["verified"]
        record["displacement_receipt_sha256"] = sha(shift)
        record["total_native_including_displacement"] = len(rows) + record["displacement_native_rollouts"]
    write(root/"native_verified.json",record)


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);p.add_argument("--final",action="store_true");a=p.parse_args();main(a.root,a.final)
