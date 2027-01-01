"""Run fitting, prospective locks and grading locally as verified simulator receipts arrive."""
import time
from datetime import datetime, timezone

from coverage_data import COVERAGE, NATIVE, OUT, STUDY, extract, roster
from coverage_decisions import both
from coverage_finish import archive, complete
from coverage_fit import fit
from protocol import BASE, save


def ready_sensors(part):
    expected = [NATIVE/part/"exposed"/(c["id"]+".npz") for c in roster(part)]
    return len(expected),sum(p.is_file() for p in expected)


def run():
    while not (COVERAGE/"verified.json").exists():
        ready={part:ready_sensors(part) for part in ("fit","validation","test")}
        for part,(total,observed) in ready.items():
            if total==observed and not (COVERAGE/"sensors"/part/"sensor_lock.json").exists():
                extract(part)
        source_ready = all((NATIVE/part/"verified.json").is_file() for part in ("fit","validation"))
        if source_ready and not (COVERAGE/"models/weights_lock.json").is_file():
            fit()
        weights=(COVERAGE/"models/weights_lock.json").exists()
        if weights and ready["test"][0]==ready["test"][1] and not (COVERAGE/"combined_lock.json").is_file():
            both()
        locked=(COVERAGE/"combined_lock.json").is_file()
        archived=STUDY.parent/"attention_resume_20270101"/"selector.archived.json"
        if locked and not archived.is_file():
            archive()
        released=all((p/"verified.json").is_file() for p in (NATIVE/"test",BASE/"native/forks/disturbed"))
        if locked and released:
            complete()
        save(COVERAGE/"progress.json",dict(
            utc=datetime.now(timezone.utc).isoformat(), native_histories=ready,
            verified_source=source_ready, fitted=weights, both_locked=locked,
            archive_verified=archived.is_file(), released=released, complete=(COVERAGE/"verified.json").is_file()))
        if not (COVERAGE/"verified.json").exists():
            time.sleep(15)


def render():
    from coverage_reader import build
    from coverage_plot import figure
    from coverage_qa import check
    from closeout import build as original_reader
    from protocol import sha
    receipt=COVERAGE/"presentation_verified.json"
    if receipt.exists():
        return
    figure()
    build()
    check()
    original_reader(OUT,"complete")
    save(receipt,dict(archive=sha(COVERAGE/"verified.json"),reader=sha(COVERAGE/"index.html"),
        browser=sha(COVERAGE/"browser_verified.json"),pdf=sha(COVERAGE/"coverage-effects.pdf"),
        old_disturbance=sha(OUT/"disturbed.html")))


if __name__=="__main__":
    run()
    render()
