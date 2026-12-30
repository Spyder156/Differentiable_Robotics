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
    optical = {}
    if (BASE / "contact" / "optical_summary.json").exists():
        assay = read(BASE / "contact" / "optical_summary.json")
        for split, measures in assay["results"].items():
            item = measures["Exterior patches"]
            optical[split] = dict(n=item["released_dino"]["n"], dino=item["released_dino"]["higher"],
                                  v1c=item["released_v1c"]["higher"], paired=item["paired_v1c_minus_dino"],
                                  rank_dino=item["released_dino"]["effective_rank_within_last_frame"],
                                  rank_v1c=item["released_v1c"]["effective_rank_within_last_frame"])
    return dict(audit=audit, capacity=capacity, contact_intervals=contacts, optical=optical)
