"""Record the independently verified physical budgets and portable evidence for each assay."""
import json

from study import ROOT, digest, record


def read(relative):
    return json.loads((ROOT / relative).read_text())


def collect():
    splits = [read(f"{split}/release/verified.json") for split in ("fit", "validation", "test")]
    jaw = read("jaw_factorial/verified_cases.json")
    phase = read("phase_preserving/summary.json")
    archive = read("phase_complete_archive_verified.json")
    assert digest(ROOT / archive["file"]) == archive["sha256"]
    assert digest(ROOT / "phase_preserving/summary.json") == archive["native"]
    assert sum(row["complete"] for row in splits) == sum(row["registered"] for row in splits)
    assert len(jaw) == read("jaw_factorial/complete.json")["registered"]
    experiments = {
        "single_event_pacing": {
            "completed_cases": sum(row["complete"] for row in splits),
            "strict_cases": sum(row["strict"] for row in splits),
            "native_futures": sum(row["complete"] * len(row["arms"]) for row in splits),
            "applied_controls": sum(sum(row["native_controls"]) for row in splits),
            "paid_queries": sum(sum(row["paid_queries"]) for row in splits),
            "summary_sha256": digest(ROOT / "summary.json"),
        },
        "arm_jaw_factorial": {
            "completed_cases": len(jaw),
            "strict_cases": sum(row["strict"] for row in jaw),
            "native_futures": sum(len(row["actual"]) for row in jaw),
            "applied_controls": sum(arm["steps"] for row in jaw for arm in row["actual"]),
            "paid_queries": sum(arm["calls"] for row in jaw for arm in row["actual"]),
            "summary_sha256": digest(ROOT / "jaw_factorial/summary.json"),
        },
        "phase_at_requery": {
            "completed_cases": phase["completed"],
            "registered_cases": phase["registered"],
            "strict_cases": phase["strict"]["n"],
            "native_futures": sum(len(row["metrics"]) for row in phase["all_cases"]),
            "applied_controls": sum(phase["all"]["controls"]),
            "paid_queries": sum(phase["all"]["calls"]),
            "summary_sha256": archive["native"],
        },
    }
    totals = {key: sum(row[key] for row in experiments.values())
              for key in ("native_futures", "applied_controls", "paid_queries")}
    record(ROOT / "final_receipt.json", {
        "experiments": experiments, "totals": totals, "archive": archive,
        "comparison_unit": "A physical start can be reused at different event times. Each assay has its own paired denominator.",
    }, True)


if __name__ == "__main__":
    collect()
