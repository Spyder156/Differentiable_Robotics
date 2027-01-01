"""Fit the registered, equal-source-budget native advantage readouts."""
import hashlib

import numpy as np

from coverage_data import (COVERAGE, NATIVE, STUDY, cases_xy, eligible, extract, input_for,
                           load_sensors, read_native, write_npz)
from coverage_protocol import MODES, OPTIONS, REGIMES
from features import BUDGETS, PENALTIES, ReturnModel
from fit import support
from protocol import HERE, save, sha
from runtime import pack, unpack


def select_ids(groups, regime):
    names = sorted(groups, key=lambda s: hashlib.sha256(("coverage-source-mix/" + s).encode()).digest())
    if regime == "both_expanded":
        return [groups[g][c] for g in names for c in ("clean", "shift")]
    if regime == "mix_equal":
        return [groups[g][("clean", "shift")[i % 2]] for i, g in enumerate(names)]
    return [groups[g][regime.split("_")[0]] for g in names]


def fit():
    sources, seals = {}, {}
    for part in ("fit", "validation"):
        extract(part)
        obs, cases, sensor = load_sensors(part)
        rows, verification = read_native(NATIVE / part, cases, ("carry", *OPTIONS))
        groups = eligible(cases, rows)
        sources[part] = (obs, rows, groups)
        eligible_rows = {cid for pair in groups.values() for cid in pair.values()}
        by_condition = {}
        for c in cases:
            for tag in {"all", c["condition"], c["shift"]}:
                by_condition.setdefault(tag, []).append(c["id"])
        strata = {}
        for key, cids in by_condition.items():
            selected = [cid for cid in cids if cid in eligible_rows]
            if not selected:
                continue
            goals = np.array([[rows[cid]["arms"][a]["goal"] for a in ("carry",*OPTIONS)] for cid in selected], int)
            strata[key] = dict(registered=len(cids), paired_eligible=len(selected),
                               goals=dict(zip(("carry",*OPTIONS),map(int,goals.sum(0)))),
                               discordant=int((np.ptp(goals,axis=1)>0).sum()),
                               support={a:support(goals[:,j]-goals[:,0]) for j,a in enumerate(OPTIONS,1)})
        seals[part] = dict(sensors=sensor, physical=verification, enrolled=len(cases),
                           reached=len(obs["ids"]), strict=sum(r["strict"] and r["reached"] for r in rows.values()),
                           eligible_groups=len(groups), registered_groups=len(cases)//2, physical_strata=strata)
    train, labels, groups = sources["fit"]
    valid, vlabels, vgroups = sources["validation"]
    assert len(groups) and len(vgroups) and set(groups).isdisjoint(vgroups)
    v_ids = select_ids(vgroups, "both_expanded")
    v, v_y = cases_xy(valid, vlabels, v_ids, OPTIONS)
    weights, fits, support_rows, fold_ids = {}, {}, {}, {}
    for regime in REGIMES:
        ids = select_ids(groups, regime)
        fold_ids[regime] = ids
        tr, y = cases_xy(train, labels, ids, OPTIONS)
        support_rows[regime] = {arm: support(y[:, j]) for j, arm in enumerate(OPTIONS)}
        for mode in MODES:
            name = regime + "/" + mode
            real_mode = "turn" if mode == "common_turn" else mode
            x, xv = input_for(tr, mode), input_for(v, mode)
            for j, option in enumerate(OPTIONS):
                candidates = []
                for penalty in PENALTIES:
                    m = ReturnModel(real_mode, penalty).fit(x, y[:, j])
                    raw = m.predict(xv)
                    candidates.append((float(np.mean((raw-v_y[:, j])**2)), -penalty, m, raw))
                mse, _, winner, raw = min(candidates, key=lambda c: c[:2])
                key = name + "__" + option + "__"
                for k, value in pack(winner).items():
                    weights[key+k] = value
                prices = {str(round(100*r)): float(np.quantile(raw, 1-r)) for r in BUDGETS}
                reconstructed = unpack(weights, name, option)
                reconstructed.method = real_mode
                assert np.allclose(reconstructed.predict(xv), raw, rtol=1e-11, atol=1e-11)
                fits[name+"/"+option] = dict(penalty=winner.penalty, validation_mse=mse, prices=prices,
                                            candidates=[[float(-p), loss] for loss,p,_,_ in candidates])
    d = COVERAGE / "models"
    write_npz(d / "weights.npz", **weights)
    save(d / "folds.json", dict(train=fold_ids, validation=v_ids), True)
    save(d / "weights_lock.json", dict(weights=sha(d / "weights.npz"), sources=seals, fit=fits,
         folds=sha(d / "folds.json"), source_support=support_rows,
         validation_support={arm:support(v_y[:,j]) for j,arm in enumerate(OPTIONS)},
         registration=sha(COVERAGE / "protocol.json"), native_protocol=sha(STUDY / "protocol.json"),
         files={k:sha(HERE/k) for k in ("coverage_data.py","coverage_fit.py","coverage_protocol.py","features.py","runtime.py")}), True)


if __name__ == "__main__":
    fit()
