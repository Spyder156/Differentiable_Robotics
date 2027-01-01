"""Seal all choices for both held sensor streams before either endpoint table can open."""
import numpy as np

from coverage_data import COVERAGE, OUT, STUDY, arrays, extract, input_for, load_sensors
from coverage_protocol import MODES, OPTIONS, REGIMES
from data import read
from features import BUDGETS, online_budget, top
from protocol import save, sha
from runtime import unpack


def seal(panel, opts):
    x, cases, inputs = load_sensors(panel)
    registry = read(STUDY / "protocol.json")["forks"]
    registered = {c["id"]: c for c in registry["test"]}
    assert len(cases) == len(registered) == 66
    source_tasks = {(c["suite"], c["task"]) for part in ("fit","validation") for c in registry[part]}
    assert not source_tasks.intersection((r["suite"], r["task"]) for r in cases)
    for c in cases:
        assert all(c[k] == registered[c["id"]][k] for k in ("suite","task","layout","fork","pulse"))
    ids = np.array([c["id"] for c in cases])
    available = np.array([c["reached"] for c in cases], bool)
    wdir = COVERAGE / "models"
    lock = read(wdir / "weights_lock.json")
    assert sha(wdir / "weights.npz") == lock["weights"]
    weights = arrays(wdir / "weights.npz")
    scores, choices = {}, {}
    for option in opts:
        for regime in REGIMES:
            for mode in MODES:
                key = "/".join((regime,mode,option))
                name = regime + "/" + mode
                m = unpack(weights,name,option)
                m.method = "turn" if mode == "common_turn" else mode
                predictions = m.predict(input_for(x,mode))
                scores[key] = predictions.tolist()
                all_scores = np.zeros(len(cases))
                all_scores[available] = predictions
                choices[key+"/positive"] = (available & (all_scores>0)).astype(int).tolist()
                for rate in BUDGETS:
                    pct = str(round(rate*100))
                    price = lock["fit"][key]["prices"][pct]
                    mask = np.zeros(len(cases), bool)
                    mask[available] = top(predictions,ids[available],rate)
                    choices[key+"/rank"+pct] = mask.astype(int).tolist()
                    choices[key+"/threshold"+pct] = (available & (all_scores>price)).astype(int).tolist()
                    choices[key+"/online"+pct] = online_budget(all_scores,ids,rate,price,available).astype(int).tolist()
        for rate in BUDGETS:
            mask = np.zeros(len(cases), bool)
            mask[available] = top(np.zeros(available.sum()),ids[available],rate,"blind-fixed-1")
            choices["hash/"+option+"/"+str(round(rate*100))] = mask.astype(int).tolist()
    dest = COVERAGE / panel
    save(dest / "decisions.json", dict(ids=ids.tolist(), reached_ids=x["ids"].tolist(), options=list(opts),
         scores=scores, choices=choices, choice_encoding="Each binary vector is for the single native option in its key. Zero carries the ordinary plan."), True)
    save(dest / "decision_lock.json", dict(decisions=sha(dest / "decisions.json"), weights_lock=sha(wdir / "weights_lock.json"),
         observed=inputs, enrolled=len(cases), reached=int(available.sum()), choices=len(choices), code=sha(__file__)), True)


def both():
    seal("original_disturbed", OPTIONS[:2])
    extract("test")
    seal("arrival_test", OPTIONS)
    prior = OUT / "disturbed"
    old = read(prior / "all_choices_lock.json")
    assert old["primary"] == sha(prior / "decision_lock.json")
    primary = read(prior / "decision_lock.json")
    assert primary["sha256"] == sha(prior / "decisions.json")
    assert all(row["choices"]==sha(prior / (k+"_decisions.json")) for k,row in old["secondary"].items())
    save(COVERAGE / "combined_lock.json", dict(
        registration=sha(COVERAGE / "protocol.json"), weights_lock=sha(COVERAGE / "models/weights_lock.json"),
        arrival_test=sha(COVERAGE / "arrival_test/decision_lock.json"),
        original_disturbed=sha(COVERAGE / "original_disturbed/decision_lock.json"),
        original_preexisting=sha(prior / "all_choices_lock.json"),
        message="Both independent complete 66-case measured input streams were scored before either terminal table was exposed."), True)


if __name__ == "__main__":
    both()
