"""Export compact, independently inspectable benchmark numbers without raw recordings or weights."""
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def export(root, dest):
    def read(relative):
        return json.loads((root/relative).read_text())
    groups=read("overview/paired_summary.json")
    data=dict(study="LIBERO matched timing and motor study, 30 December 2026",
              unit="One official binary terminal outcome for one instruction, layout and model seed or sampled noise field. Instruction-cluster percentile intervals across the observed instructions.",
              sources={}, paired_native={})
    for name,parts in groups.items():
        if any(name.startswith(prefix) for prefix in ("INERTIA ", "native-calibrated", "Independent calibrated",
                "Reserved full-width", "intact ", "literal ", "anticipation ", "Anticipation ", "flow 9600",
                "upstream mini ", "Prospective disturbance", "pi05 /", "pi05 +", "Lift disturbance",
                "released binary", "New layouts", "Measured feedback", "visited vs demonstration")):
            data["paired_native"][name]={split:{k:t[k] for k in ("n","tasks","goals","only","by_seed",
                "instruction_balance","paid","pooled_steps","task_mean_pp","paired_task_interval_pp","physics_reset","strict_reset")}
                for split,t in parts.items() if t}
    src={
        "placement":"demonstrations/summary.json", "transplanted_clock":"demonstrations/literal_cross/summary.json",
        "pixel_motion":"contact/optical_summary.json", "held_progress":"native/native_goal_progress.json",
        "perturbation_discovery":"disturbance_tapes/verified.json", "perturbation_replication":"tape_replication/verified.json",
        "slip":"slip/verified.json", "pi_scaling":"pi_mini/learning_curve.json", "pi_feedback":"pi_mini/feedback_results.json",
        "pi_gradient_check":"pi_mini/loss_parity.json", "pi_sampler_check":"pi_mini/parity.json",
        "hand_off":"correction/handoff_audit.json", "cut_training":"credit/training_exposure.json",
        "weak_motor_reward":"credit/onpolicy/confirmation/summary.json", "mature_motor_reward":"credit/mature/summary.json",
        "released_calendar":"calendar/audit.json", "cost":"anticipation/latency.json",
        "mature_replication":"credit/mature_replication/summary.json","response_lag":"native/physical_pulse_response.json","paired":"overview/paired_summary.json"}
    for name, rel in src.items():
        if (root/rel).is_file():
            data["sources"][name]=dict(relative_to_study_archive=rel,sha256=sha(root/rel))
    data["literal_interaction"]=read(src["placement"])["placement_interaction"]["9600_unseen"]
    cross=read(src["transplanted_clock"])["splits"]["unseen"]["recipients"]["fixed"]
    data["independent_fixed_motor"]=dict(
        credited_and_stopped={k:{key:v["metrics"]["arm"][key] for key in ("own","permutation")}
                              for k,v in cross["clocks"].items()},
        interaction=cross["credited_minus_stopped_placement"]["arm"])
    for key in ("perturbation_discovery","perturbation_replication","slip"):
        data[key]=read(src[key])["groups"]
    data["long_goal_progress"]={k:v["withheld_long"] for k,v in read(src["held_progress"])["cohorts"]["final/9600"]["policies"].items()}
    data["matched_scaling"]={k:{field:v[field] for field in ("n","expected","rows")}
                             for k,v in read(src["pi_scaling"])["panels"].items()}
    if (root/src["pi_feedback"]).is_file():
        data["source_feedback"]=read(src["pi_feedback"])["summary"]
    for key in ("weak_motor_reward","mature_motor_reward"):
        if (root/src[key]).is_file():
            arms=read(src[key]).get("arms",{})
            data[key]={k:{f:v[f] for f in ("n","goals","calls","steps","calls_per_100") if f in v} for k,v in arms.items()}
    if (root/src["mature_replication"]).is_file():
        repeat=read(src["mature_replication"])
        data["mature_replication"]={k:{s:{f:v[f] for f in ("n","goals","steps","calls","calls_per_100")} for s,v in split.items()}
                                    for k,split in repeat["arms"].items()}
    data["producer_deliveries"]={}
    for study in ("flow","anticipation","overlap","correction","anticipation_controls","disturbance_tapes",
                  "tape_replication","teacher","reference","calendar","slip","binary","pi_mini","feedback_repair"):
        p=root/study/("verified.json" if study=="reference" else "delivery.json")
        if p.exists():
            raw=json.loads(p.read_text())
            data["producer_deliveries"][study]=dict(sha256=sha(p), **{k:v for k,v in raw.items() if k in ("files","complete","utc","verified_utc")})
    dest.parent.mkdir(parents=True,exist_ok=True)
    dest.write_text(json.dumps(data,separators=(",",":"),ensure_ascii=False,sort_keys=True)+"\n")


if __name__ == "__main__":
    import sys
    export(Path(sys.argv[1]),Path(sys.argv[2]))

