"""Independently verify all matched motor schedules and collate their source measurements."""
from pathlib import Path
import json

import numpy as np

from drive import LOCAL,json_file
from prepare import digest


def verify():
    source=json.loads((LOCAL/"source_manifest.json").read_text())
    rows=[];weights={}
    for seed in (11,22,33):
        group=[]
        for kind in ("ordinary","corrected"):
            tag=f"{kind}_{seed}";base=LOCAL/"models"/tag
            result=json.loads(base.with_suffix(".json").read_text());weights[tag]=digest(base.with_suffix(".pt"))
            assert result["checkpoint_sha256"]==weights[tag]
            assert result["anchor"]==source["actor_sha"] and result["source_manifest"]==digest(LOCAL/"source_manifest.json")
            assert result["ordinary_training_episodes"]==1183 and result["steps"]==1800 and result["seed"]==seed
            assert len(result["updates"])==6 and all(r["action_head_gradient"]>0 and r["visual_gradient"]>0 for r in result["updates"])
            assert result["source_trajectories"]==55 and result["source_cases"]==32
            group.append(result);rows.append(dict(seed=seed,kind=kind,weight_sha256=weights[tag],
               schedule=result["common_schedule"],normalized_demonstration_validation_mae=result["ordinary_validation_action_l1"],
               source_fork_fit=result["calibration_fork_plans"],training_seconds=result["seconds"]))
        assert group[0]["common_schedule"]==group[1]["common_schedule"]
        assert group[0]["trainable_parameters"]==group[1]["trainable_parameters"]
    gate=LOCAL/"gates";lock=json.loads((gate/"weights_lock.json").read_text())
    assert lock["weights_sha256"]==digest(gate/"gates.pt") and lock["source_features"]==digest(gate/"source_features.npz")
    audit=json.loads((gate/"gate_audit.json").read_text())
    credit=[]
    for family in ("act_query","reference_retry"):
        for i,seed in enumerate((11,22,33)):
            signed=audit[family]["signed"]["fits"][i];direct=audit[family]["direct"]["fits"][i]
            assert signed["seed"]==direct["seed"]==seed
            assert signed["parameters"]==direct["parameters"]==103745 and signed["schedule"]==direct["schedule"]
            for kind in ("signed","direct","age","blind_signed"):
                f=audit[family][kind]["fits"][i];assert f["future_to_prefix_max"]<2e-6
                gradient=f["early_late_credit_at_step10"]
                assert gradient["analytic_max_error"]<2e-7
                credit.append(dict(family=family,kind=kind,seed=seed,**gradient))
    def merged(name):
        fits=[r for r in rows if r["kind"]==name]
        five=[r["source_fork_fit"]["source_recovery"]["5"]for r in fits]
        return dict(mean_demonstration_validation_mae=float(np.mean([r["normalized_demonstration_validation_mae"]for r in fits])),
          mean_calibration_five_command_translation_mae=float(np.mean([r["translation_mae"]for r in five])),
          calibration_five_command_gripper_counts=[r["gripper_same"]for r in five],gripper_denominator_per_seed=five[0]["commands"])
    json_file(LOCAL/"fit_summary.json",dict(source_cases=60,source_corrective_cases=len({x["id"]for x in source["selected"]}),
             source_corrective_trajectories=len(source["selected"]),successful_post_trigger_controls=sum(x["corrective_controls"]for x in source["selected"]),
             ordinary_demo_train=1183,ordinary_demo_validation=131,models=rows,mean_by_kind={k:merged(k)for k in ("ordinary","corrected")},
             gate_weights=lock["weights_sha256"],gate_gradient_audit=credit,cutoffs=0,
             original_paired_source_returns={f:audit[f]["source_outcome_counts"]for f in ("act_query","reference_retry")},
             fork_disagreement=json.loads((LOCAL/"source_fork_disagreement.json").read_text()),
             source_only=True))
    checks={f:digest(LOCAL/f)for f in ("fit_summary.json","protocol.json","source_manifest.json","source_fork_disagreement.json","source_recovery.png",
                                        "source_stream_parity.json","gates/weights_lock.json","worker/worker_retired.json")}
    json_file(LOCAL/"fit_verified.json",dict(files=checks,weights=weights))
    print("Six trained motor checkpoints and 24 clock fits verified.")


if __name__=="__main__":verify()
