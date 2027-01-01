"""Create an offline result packet from verified cameras, readouts and native receipts."""
from pathlib import Path
import zipfile

from coverage_data import BASE, COVERAGE, NATIVE, OUT
from data import read
from protocol import save,sha


def package():
    assert read(COVERAGE/"verified.json")["complete"]
    qa=read(COVERAGE/"browser_verified.json")
    assert sha(COVERAGE/"index.html")==qa["reader"]
    members={}
    local=["index.html","summary.json","models/weights_lock.json","models/weights.npz","models/folds.json",
           "combined_lock.json","coverage-effects.png","coverage-effects.pdf","cross_worker.json",
           "execution_repeatability.json","protocol.json","browser_verified.json","reader.png",
           "implementation_lock.json","implementation_chronology.json","verified.json","presentation_verified.json"]
    for panel in ("arrival_test","original_disturbed"):
        local.extend(panel+"/"+f for f in ("decision_lock.json","decisions.json","results.json"))
    for p in local:
        members[p]=COVERAGE/p
    for part in ("fit","validation","test"):
        for f in ("sensor_lock.json","enrolled.json","observed.npz"):
            name="sensors/"+part+"/"+f;members[name]=COVERAGE/name
        for f in ("verified.json","rewards.json"):
            members["native/"+part+"/"+f]=NATIVE/part/f
    for name in ("verified.json","rewards.json"):
        members["historical/native/"+name]=BASE/"native/forks/disturbed"/name
    for name in ("all_choices_lock.json","decision_lock.json","decisions.json","time_decisions.json","imitation_decisions.json",
                 "rewards.json","results.json","secondary_results.json","donor_results.json","sensor_lock.json",
                 "observed.npz","time_features.npz","time_verified.json"):
        members["historical/"+name]=OUT/"disturbed"/name
    digests={k:sha(p) for k,p in members.items()}
    dest=COVERAGE/"coverage-panels.zip";tmp=dest.with_suffix(".part")
    with zipfile.ZipFile(tmp,"w",zipfile.ZIP_DEFLATED,compresslevel=4) as archive:
        for k,p in members.items():
            archive.write(p,k)
    tmp.replace(dest)
    import hashlib
    with zipfile.ZipFile(dest,"r") as archive:
        assert set(archive.namelist())==set(members)
        for k,d in digests.items():
            assert hashlib.sha256(archive.read(k)).hexdigest()==d
    save(COVERAGE/"zip_verified.json",dict(zip=dest.name,sha256=sha(dest),bytes=dest.stat().st_size,members=digests))


if __name__=="__main__":
    package()
