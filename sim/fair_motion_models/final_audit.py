"""Independently join the finished policy, film, demonstration and native receipts on the HDD."""
import argparse
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path

from mirror import BASE, write


def digest(path):
    with path.open("rb") as stream:
        result=hashlib.sha256()
        for block in iter(lambda:stream.read(1024*1024),b""):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(path.read_text())


class LocalLinks(HTMLParser):
    def __init__(self):
        super().__init__()
        self.destinations=set()
    def handle_starttag(self,tag,attrs):
        options=dict(attrs)
        target=options.get("href") if tag=="a" else options.get("src")
        if target and not target.startswith(("#","https:","http:","data:")):
            self.destinations.add(target.split("#")[0])


def audit():
    sources={}
    model_count=0
    for family,names,budgets in (
        ("compact",("fixed","direct","turn","conventional"),(600,2400,9600)),
        ("curvature",("magnitude","magnitude_stop"),(600,2400,9600)),
        ("intact",("fixed","direct","turn"),(600,2400)),
        ("bridge",("fixed","direct","turn"),(600,2400))):
        folder=BASE if family=="compact" else BASE/family
        receipt=folder/"archive_verified.json"
        archive=read(receipt)
        assert "fit.complete" in archive
        audited={}
        for seed in (11,22,33):
            for budget in budgets:
                draws=set()
                for name in names:
                    tag=f"{name}_{seed}_{budget}"
                    path=folder/"models"/(tag+".pt")
                    trained=read(path.with_suffix(".json"))
                    checksum=digest(path)
                    assert checksum==archive[f"models/{tag}.pt"]==trained["weights"]
                    assert digest(path.with_suffix(".json"))==archive[f"models/{tag}.json"]
                    draws.add(trained["schedule_sha256"]);audited[tag]=checksum
                assert len(draws)==1
        if family in ("intact","bridge"):
            released=read(folder/"released.json")
            assert released["normal_process_exit"] and len(released["weights"])==18
        sources[family]=dict(count=len(audited),archive=digest(receipt),sha256=audited)
        model_count+=len(audited)
    assert model_count==90
    demos=BASE/"demonstrations"
    roster=read(demos/"roster.json")["cases"]
    assert len(roster)==94 and len({r["episode"] for r in roster})==94
    stream={}
    for name,folder,keys in (
        ("compact",demos,read(demos/"compact_complete.json")["results"]),
        ("curvature",demos,read(demos/"curvature_complete.json")["results"]),
        ("scale",demos/"scale",read(demos/"scale/complete.json"))):
        for key,expected in keys.items():
            path=folder/key
            assert digest(path)==expected
            rows=read(path)["rows"]
            assert [(r["episode"],r["task"],r["split"]) for r in rows]==[(r["episode"],r["task"],r["split"]) for r in roster]
        stream[name]=len(keys)
    assert stream=={"compact":36,"curvature":18,"scale":18}
    contacts=read(BASE/"contact/complete.json")
    assert len(contacts)==10
    for name in contacts:
        r=read(BASE/"contact/encoders"/name/"scores.json")["readout"]["vision"]["splits"]
        assert (r["newlayout"]["pair"]["n"],r["newtask"]["pair"]["n"])==(248,148)
    compute={}
    for family,methods in (("compact",("fixed","direct","turn","conventional")),("intact",("fixed","direct","turn")),("bridge",("fixed","direct","turn"))):
        for key in methods:
            path=BASE/"compute"/f"{family}_{key}.json"
            row=read(path)
            assert row["weights"]==sources[family]["sha256"][f"{key}_11_{row['updates']}"]
            compute[family+"/"+key]=digest(path)
    shared=None
    for family in ("intact","bridge"):
        for method in ("fixed","direct","turn"):
            record=read(BASE/"native"/family/"final/2400/balanced_core"/f"{method}_11_live.json")
            cases=sorted(record["portions"]);assert len(cases)==16
            if shared is None:shared=cases
            assert cases==shared
            assert record["official_goals"]==sum(v[0] for v in record["portions"].values())
    landmark=("contact/complete.json","contact/paired_intervals.json","contact/optical_summary.json",
              "curvature_credit/report.json","curvature_credit_240/report.json","math_and_credit.json",
              "native/backbone_comparison/matched16.json","demonstrations/summary.json",
              "demonstrations/quota_cross/summary.json","demonstrations/scale/paired_summary.json")
    reader=BASE/"reader"
    links=LocalLinks();links.feed((reader/"index.html").read_text())
    assert all((reader/target).is_file() for target in links.destinations)
    qa=read(reader/"browser_verified.json");assert qa["embedding_exercised"] and len(qa["optical_scrub"])==4
    for entry in read(reader/"optical_case/case.json")["files"].items():
        name,expected=entry;assert digest(reader/"optical_case"/name)==expected
    report=dict(source_models=model_count,source=sources,held_roster_episodes=94,recording_replays=stream,
                registered_contact_encoders=len(contacts),cost_audits=compute,paired_native_start_ids=shared,
                independent_evidence={k:digest(BASE/k) for k in landmark},linked_reader_files=sorted(links.destinations),
                actual_browser_qa_sha=digest(reader/"browser_verified.json"))
    destination=BASE/"model_evidence_verified.json"
    write(destination,(json.dumps(report,indent=2,allow_nan=False)+"\n").encode())
    print(destination,digest(destination),flush=True)


if __name__=="__main__":
    audit()
