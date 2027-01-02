"""Run the matched full-actor ordered-command credit study on an admitted worker."""
import argparse
import hashlib
import time

import cv2
import torch

from action_credit_fit import ARMS, BATCH, CALIBRATION, STUDY, UPDATES, base_arm, fit
from credit import apply
from engine import load, read, stored, subset
from fit import Bank, R, dump, sha, weights
from physical import init_pool
from volume import acquire, seconds_per_case
from wide import executor_digest


def enroll():
    roster = read(R / "registry/held.json")["cases"]
    held = []
    for layout in (8, 46):
        for case in roster:
            if case["layout"] != 17:
                continue
            cid = f"{case['suite']}_t{case['task']:02d}_i{layout:02d}"
            noise = int(hashlib.sha256(("action-credit/" + cid).encode()).hexdigest()[:8], 16)
            held.append(dict(case, id=cid, layout=layout, noise=noise))
    source = [c for c in read(R / "registry/source_starts.json")["cases"] if c["layout"] == 33]
    assert len(source) == 40 and len(held) == len({c["id"] for c in held}) == 80
    contents = dict(held=held, source=source)
    pathname = STUDY / "enrollment.json"
    if pathname.exists() and contents != read(pathname):
        raise ValueError("Study enrollment changed")
    dump(pathname, contents)
    return source, held


def update_returns(arm, source, pool, engines, goals):
    base = STUDY / "models" / (arm + "_bc.pt")
    final = STUDY / "models" / (arm + ".pt")
    if final.with_suffix(".json").exists():
        assert sha(final) == read(final.with_suffix(".json"))["sha256"]
        return final
    model = load(base)
    executor = executor_digest(model)
    version = sha(base)
    optimizer = torch.optim.AdamW(model.return_params(), lr=3e-4, weight_decay=0)
    old = R / "return" / (base_arm(arm) + "_40000/group_32.pt")
    assert sha(old) == read(old.with_suffix(".json"))["after"]
    optimizer.load_state_dict(torch.load(old, map_location="cpu", weights_only=True)["opt"])
    out = STUDY / "runs/source" / arm
    for i in range(0, len(source), BATCH):
        cases = source[i:i + BATCH]
        receipt = STUDY / "return" / arm / f"group_{i}.json"
        receipt.parent.mkdir(parents=True, exist_ok=True)
        path = receipt.with_suffix(".pt")
        if receipt.exists():
            rec = read(receipt)
            assert rec["before"] == version and rec["after"] == sha(path)
            snap = torch.load(path, map_location="cpu", weights_only=True)
            model.load_state_dict(snap["delta"], strict=False)
            optimizer.load_state_dict(snap["optimizer"])
            version = rec["after"]
            continue
        acquire(model, cases, engines, pool, 9, "source", out, version, goals)
        report = apply(model, [stored(out, c) for c in cases], optimizer)
        weights(path, dict(delta=subset(model), optimizer=optimizer.state_dict()))
        after = sha(path)
        dump(receipt, dict(before=version, after=after, **report))
        version = after
    assert executor == executor_digest(model)
    weights(final, dict(arm=base_arm(arm), step=42000, seed=11,
                        state={n:t.cpu() for n,t in model.state_dict().items()}))
    dump(final.with_suffix(".json"), dict(sha256=sha(final), parent=sha(base), executor=executor, latest=version))
    return final


def finish(status, **fields):
    dump(STUDY / "native_complete.json", dict(status=status, **fields))


def run(drain_at):
    for folder in ("profiles", "logs"):
        (STUDY / folder).mkdir(parents=True, exist_ok=True)
    source, held = enroll()
    if (STUDY / "native_complete.json").exists():
        return
    while not (R / "volume/native_complete.json").exists():
        if time.time() > drain_at - 80*60 or (R / "drain").exists():
            finish("skipped", reason="Prior study still running at 80-minute predrain admission")
            return
        time.sleep(30)
    decision = STUDY / "calibration_admission.json"
    if not decision.exists():
        left = drain_at - time.time()
        dump(decision, dict(remaining=left, admitted=left >= 80*60))
    if not read(decision)["admitted"]:
        finish("skipped", reason="Less than 80 minutes before predrain")
        return
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    cv2.setNumThreads(0)
    bank = Bank(R, only_split="train")
    try:
        results = [fit(bank, arm, CALIBRATION) for arm in ARMS]
        assert len({r["source_draw_sha"] for r in results}) == 1
        assert results[1]["first"]["first_forward"] == results[2]["first"]["first_forward"]
        assert results[1]["first"]["clock_grad"] == 0 < results[2]["first"]["clock_grad"]
        admission = STUDY / "full_admission.json"
        if not admission.exists():
            # First iterations include kernel warmup. Use the directly measured whole-fit time per arm.
            fit_seconds = sum(r["wall_seconds"] for r in results) * (UPDATES - CALIBRATION) / CALIBRATION
            physical_seconds = sum(40 * seconds_per_case(base_arm(a), "source") +
                                   80 * seconds_per_case(base_arm(a), "held") for a in ARMS)
            physical_seconds += 80 * seconds_per_case("geometry_return", "held")
            forecast = 1.25 * (fit_seconds + physical_seconds) + 12*60
            left = drain_at - time.time()
            dump(admission, dict(remaining=left, full_forecast_with_margin=forecast, admitted=forecast < left,
                                 measured_calibration=results))
        if not read(admission)["admitted"]:
            finish("skipped", reason="Measured full three-arm forecast exceeded the remaining window")
            return
        results = [fit(bank, arm, UPDATES) for arm in ARMS]
        assert len({r["source_draw_sha"] for r in results}) == 1
    finally:
        bank.pool.shutdown()
    goals = read(R / "stats.json")["goals"]
    pool, engines = init_pool(BATCH, base_port=33940, evidence_root=STUDY)
    try:
        paths = {a:update_returns(a,source,pool,engines,goals) for a in ARMS}
        paths["geometry_joint_fixed10"] = paths["geometry_joint"]
        lock = dict(weights={a:sha(p) for a,p in paths.items()}, roster=sha(STUDY / "enrollment.json"),
                    protocol=sha(STUDY / "code/action_credit_protocol.json"))
        mark = STUDY / "weight_lock.json"
        if mark.exists() and read(mark) != lock:
            raise ValueError("Sealed weights changed before target scoring")
        dump(mark, lock)
        for arm, path in paths.items():
            model = load(path)
            out = STUDY / "runs/held" / arm
            for i in range(0, len(held), BATCH):
                cases = held[i:i + BATCH]
                if (R/"drain").exists():
                    raise SystemExit("Scoped drain")
                if arm == "geometry_joint_fixed10":
                    from physical import collect
                    missing = [c for c in cases if not (out / (c["id"] + ".json")).exists()]
                    if missing:
                        collect(model,missing,engines[:len(missing)],pool,2,"action_credit_held",out,
                                lock["weights"][arm],goals,force_fixed=True)
                else:
                    acquire(model,cases,engines,pool,2,"action_credit_held",out,lock["weights"][arm],goals)
    finally:
        list(pool.map(lambda s:s.close(),engines))
        pool.shutdown()
    finish("complete", source=120, held=320)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--drain-at", type=float, required=True)
    run(p.parse_args().drain_at)
