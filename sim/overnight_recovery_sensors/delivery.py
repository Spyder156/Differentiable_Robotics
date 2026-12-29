"""Validate each source-to-prediction chain and deliver a checksum inventory of the study."""
from pathlib import Path
import shutil
import sys

from score import read,save,sha


def main(base):
    root=base/"sensor_readout";source=Path(__file__).parent;archive=root/"code";archive.mkdir(exist_ok=True)
    for path in sorted(source.iterdir()):
        if path.is_file():shutil.copy(path,archive/path.name)
    panels={}
    for name,n in (("third",45),("early",54),("timing",54),("timing_independent",54),("timing_union",90)):
        folder=root/name;receipt=read(folder/"decision_lock.json");weights=read(folder/"weight_lock.json");d=read(folder/"decisions.json")
        assert sha(folder/"decisions.json")==receipt["decisions_sha256"] and sha(folder/"weight_lock.json")==receipt["weight_lock_sha256"]
        assert len(d["rows"])==n and len(set(row["id"]for row in d["rows"]))==n
        mapping=weights.get("initial_reference_and_weights") or weights.get("fitted") or weights.get("checkpoints") or weights["weights"]
        for file,h in mapping.items():assert sha(folder/file)==h
        panels[name]=dict(n=n,methods=list(d["models"]),source=sha(folder/"source.npz"),heldout_inputs=sha(folder/"new.npz"),
                  weight_receipt=sha(folder/"weight_lock.json"),choice_receipt=sha(folder/"decision_lock.json"),n_checkpoint_files=len(mapping))
    assert read(root/"third/trace_browser.json")["case_surface_checks"]==90
    assert read(root/"verified.json")["browser"]["pair_time_checks"]==56
    candidates=[p for p in root.rglob("*") if p.is_file() and p.name not in ("final_delivery.json","file_manifest.json")]
    inventory={str(p.relative_to(root)):{"bytes":p.stat().st_size,"sha256":sha(p)}for p in sorted(candidates)}
    save(root/"file_manifest.json",inventory)
    save(root/"final_delivery.json",dict(exploratory_results=sha(root/"scores.json"),verified_panels=panels,
          stated_cohorts_overlap=True,source_code_copies="code/",files=len(inventory),bytes=sum(v["bytes"]for v in inventory.values()),
          file_manifest_sha256=sha(root/"file_manifest.json"),exploratory_reader="report/index.html",learned_surface_reader="third/reader/index.html",
          role="Sensor processing, source-only fitting, prospective decision locking and presentational evidence. Independent graders own the native endpoint joins."))


if __name__=="__main__":main(Path(sys.argv[1]))
