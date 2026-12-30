"""Build the source-exposure, model-cost and camera-capacity rows from their published receipts."""
import json
from mirror import BASE


def read(path):
    return json.loads(path.read_text())


def populate():
    audit = []
    for path in sorted((BASE / "compute").glob("*.json")):
        row = read(path)
        if "profiled_operator_sum" not in row:
            continue
        audit.append(dict(model=path.stem, batch=row["batch"], frames=row["images_per_update"],
                          active=sum(row["active_parameter_count"].values()), camera=row["active_parameter_count"]["image"],
                          flops=row["profiled_operator_sum"], latency=row["all_controls_ms_p50_p90"]))
    capacity = []
    scale = BASE / "demonstrations" / "scale" / "paired_summary.json"
    if scale.exists():
        for name, row in read(scale)["comparisons"].items():
            if name.endswith("_unseen"):
                capacity.append(dict(model=name.split("_")[0], seeds=row["seeds"], episodes=row["distinct_episodes"],
                                     controls=row["distinct_controls"], tasks=row["tasks"], **row["metrics"]["own_arm"]))
    contacts = {}
    paired = BASE / "contact" / "paired_intervals.json"
    if paired.exists():
        for split, rows in read(paired)["results"].items():
            item = rows.get("released_v1c/vision", {}).get("paired_difference", {}).get("released_dino/vision")
            if item:
                contacts[split] = dict(effect=item["percentage_points"], **item["task_cluster"])
    return dict(audit=audit, capacity=capacity, contact_intervals=contacts)
