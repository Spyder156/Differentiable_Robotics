"""Seal the cross-policy recovery comparison without reading native test outcomes."""
import hashlib
import json
import sys
from pathlib import Path


def register(native, out):
    spec=json.loads(native.read_text())
    rows=[r for r in spec["rows"] if r["split"]=="test"]
    quick={r["id"] for r in rows if r["init"]==spec["layouts"]["test"][0] and r["mode"] in ("nominal","slip")}
    assert len(rows)==90 and len(quick)==18
    rows.sort(key=lambda r:(r["id"] not in quick,hashlib.sha256(("pirecovery/"+r["id"]).encode()).hexdigest()))
    out.mkdir(parents=True,exist_ok=True)
    protocol=dict(native_source_sha256=hashlib.sha256(native.read_bytes()).hexdigest(),cases=rows,
        first_panel=sorted(quick),arms=["carry10","early_retry10","late_retry10","carry5"],
        model="Official unmodified pi05_libero, commit 215abfb217dbac7d5f1273282331b9b1866c0479, released checkpoint digest manifest, deterministic ten-step flow noise keyed by task, native start and query tick. Ordinary released motor owns both cameras and receives the true issued instruction.",
        reset="Use the on-policy ACT experiment's same nine instruction IDs, official initialization, disturbance seed and absolute intervention schedule, 256px robot and wrist images and native goal completion. Compare physical, camera and state fingerprints explicitly; cross-device pixel or floating differences are reported. Nine tasks on two layouts and five nominal or disturbed conditions, 90 starts.",
        retry="At the same criterion as ACT, detect a planned close halfway through a fixed-ten proposal or fall back to the source close-relative deadline. The ordinary fixed-ten pi0.5 future and both retry alternatives agree up to the respective opportunity. Choosing retry activates the identical annotated-reference motor for the remaining episode. Different actors may hit their own queued-close trigger at different ticks.",
        comparisons="First compare both original motors with fixed ten cadence, then both with the same source-assisted recovery and opportunity criterion. Report pi0.5's five-command cadence separately. Per-motor timing opportunity recomputed causally. No outcome is read for configuration, arm or sample selection. Results with the reference primitive estimate the value of a supplied capability. Relative sizes/pretraining and unequal original camera access are disclosed.")
    (out/"protocol.json").write_text(json.dumps(protocol,indent=2)+"\n")


if __name__=="__main__":register(Path(sys.argv[1]),Path(sys.argv[2]))
