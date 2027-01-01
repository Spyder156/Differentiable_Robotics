"""Verify durable prerequisites, then run and summarize both independent physical grades."""
import argparse
from datetime import datetime, timezone

from coverage_data import COVERAGE, NATIVE, OUT, STUDY
from coverage_grade import cross_worker, grade_panel
from data import read
from protocol import BASE, save, sha


def archive():
    lock = read(COVERAGE/"combined_lock.json")
    files = ["protocol.json","models/folds.json","models/weights.npz","models/weights_lock.json","combined_lock.json"]
    for panel in ("original_disturbed","arrival_test"):
        files.extend(panel+"/"+k for k in ("decision_lock.json","decisions.json"))
        d=COVERAGE/panel
        assert sha(d/"decision_lock.json")==lock[panel]
        assert sha(d/"decisions.json")==read(d/"decision_lock.json")["decisions"]
    for part in ("fit","validation","test"):
        d=COVERAGE/"sensors"/part
        files.extend("sensors/"+part+"/"+k for k in ("sensor_lock.json","observed.npz","enrolled.json"))
        seal=read(d/"sensor_lock.json")
        assert sha(d/"observed.npz")==seal["observed"]
        for cid,digest in seal["source_files"].items():
            assert sha(NATIVE/part/"exposed"/(cid+".npz"))==digest
    for part in ("fit","validation"):
        source=read(COVERAGE/"models/weights_lock.json")["sources"][part]["physical"]
        assert sha(NATIVE/part/"verified.json")==source["verified"]
        assert sha(NATIVE/part/"rewards.json")==source["rewards"]
    retained={k:sha(COVERAGE/k) for k in files}
    path=STUDY.parent/"attention_resume_20270101"/"selector.archived.json"
    save(path,dict(coverage_root=str(COVERAGE), files=retained, combined_lock=sha(COVERAGE/"combined_lock.json"),
                   status="Verified full source folds, weights, observed windows, original and arrival choices on local disk. Further branch grading uses only locally verified raw records."),True)


def complete():
    from bridge import released
    from score import grade
    from secondary_report import run
    released(BASE/"native",OUT,"disturbed")
    grade(OUT,"disturbed")
    run(OUT,"disturbed")
    for panel in ("original_disturbed","arrival_test"):
        grade_panel(panel)
    cross_worker()
    result={}
    for panel in ("original_disturbed","arrival_test"):
        path=COVERAGE/panel/"results.json"
        rec=read(path)
        s=rec["panels"]["strict"]
        primary={}
        for opt,entry in s["by_option"].items():
            primary[opt]={}
            for mode in ("latest","turn","common_turn"):
                row={}
                for regime in ("clean_equal","mix_equal","shift_equal","both_expanded"):
                    p=entry["policies"]["/".join((regime,mode,"rank50"))]
                    row[regime]={k:p[k] for k in ("goals","uses","gains","losses")}
                row["mix_minus_clean"]=entry["paired_half_budget"]["mix_equal_vs_clean/"+mode]
                primary[opt][mode]=row
        result[panel]=dict(enrolled=rec["n"], reached=rec["reached"], strict=rec["strict"],
            all_alternatives=rec["panels"]["all"]["always_goals"], strict_alternatives=s["always_goals"],
            discordant=s["task_prefix_discordant"], oracle=s["oracle_any"], primary=primary, full_sha=sha(path))
    old=read(OUT/"disturbed/results.json")["panels"]["strict"]
    result["preexisting_disturbance"]=dict(n=old["n"], physical_goals=old["physical_goals"],
         prior_turn_vs_latest={k:v["turn_vs_direct_50"] for k,v in old["pairwise"].items()},
         results=sha(OUT/"disturbed/results.json"), secondary_results=sha(OUT/"disturbed/secondary_results.json"))
    schemas=read(COVERAGE/"models/weights_lock.json")
    result["sources"]={part:{k:v for k,v in rec.items() if k in ("enrolled","reached","strict","eligible_groups","registered_groups")}
                       for part,rec in schemas["sources"].items()}
    result["source_support"]=schemas["source_support"]
    result["validation_support"]=schemas["validation_support"]
    result["cross_worker"]=read(COVERAGE/"cross_worker.json")
    save(COVERAGE/"summary.json",result)
    save(COVERAGE/"verified.json", dict(complete=True, summary_sha=sha(COVERAGE/"summary.json"),
         weights_lock=sha(COVERAGE/"models/weights_lock.json"), choices_lock=sha(COVERAGE/"combined_lock.json"),
         old_decisions=sha(OUT/"disturbed/all_choices_lock.json"), archive=sha(STUDY.parent/"attention_resume_20270101/selector.archived.json"),
         finished=datetime.now(timezone.utc).isoformat()))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("action",choices=("archive","complete"))
    {"archive":archive,"complete":complete}[p.parse_args().action]()
