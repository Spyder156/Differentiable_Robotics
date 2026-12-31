"""Apply frozen decisions to a different physical layout at the same task/time band."""
from pathlib import Path
import argparse
import numpy as np
from data import read
from protocol import OUT,OPTIONS,sha,save
from score import Paired


def register(root):
    save(root/"donor_protocol.json",dict(publication="Before any test rewards or analysis.",primary=sha(root/"protocol.json"),
        main="For each held task and decision-time band, require both enrolled layouts reached and exact. Exchange their frozen spend decisions, applying each to the other physical case's measured futures. The task, band and the number choosing each intervention are identical.",
        disturbed="Same held instruction and registered fork on layout32, exchange the decisions of opposite signed X disturbances. Compare the matched neutral branch separately.",
        counts="Report all matched pairs, pairs on which allocations actually differ and cases with discordant native return across choices. Official end-to-end returns. Signed turn, raw latest, aligned turn, static turn, and imitation-turn. 50% frozen ranking and source threshold. No threshold recalibration after matching.",
        limitation="Time bands need not have identical absolute ticks across layouts. Report actual absolute-tick mismatches alongside layout distances. Pairs can be deterministically uninformative."),True)


def grade(root,part):
    folder=root/part;rows=read(folder/"rewards.json")["rows"];enrolled=read(folder/"enrolled.json")
    primary=read(folder/"decisions.json");extra=read(folder/"time_decisions.json");proxy=read(folder/"imitation_decisions.json")
    ids=primary["ids"];i_of={k:i for i,k in enumerate(ids)}
    by={}
    for c in enrolled:
        if part=="disturbed":
            if c["pulse"]==0:continue
            key=(c["suite"],c["task"],c["band"])
        else:key=(c["suite"],c["task"],c["band"])
        by.setdefault(key,[]).append(c)
    assert all(len(pair)==2 for pair in by.values())
    eligible=[pair for pair in by.values() if all(rows[c["id"]]["strict"] and rows[c["id"]]["reached"] for c in pair)]
    if not eligible:
        save(folder/"donor_results.json",{"pair_count":0,"enrolled_pairs":len(by)});return
    ix=np.array([i_of[c["id"]] for pair in eligible for c in pair]);donor_ix=ix.reshape(-1,2)[:,::-1].ravel()
    y=np.array([rows[k]["goals"] for k in ids]);groups=np.array([rows[ids[i]]["group"] for i in ix]);cluster=Paired(groups)
    out={};baseline={"turn":primary,"latest":primary,"common_turn":extra,"static_turn":extra,"imitation_turn":proxy}
    for arm in OPTIONS:
        for m,record in baseline.items():
            if arm=="refresh" and record is proxy:continue
            for rule in ("rank","threshold"):
                name=f"{rule}/{arm}/"+("turn" if m=="imitation_turn"else m)+"/50"
                actual=np.asarray(record["choices"][name]);own=actual[ix];foreign=actual[donor_ix]
                assert np.bincount(own,minlength=3).tolist()==np.bincount(foreign,minlength=3).tolist()
                a=y[ix,own];b=y[ix,foreign]
                out[rule+"/"+arm+"/"+m]=dict(own=int(a.sum()),donor=int(b.sum()),spent=int((own!=0).sum()),
                    pairs_different=int(np.sum(own!=foreign)//2),**cluster.differences(a,b))
    gaps=[abs(pair[0]["fork"]-pair[1]["fork"]) for pair in eligible]
    save(folder/"donor_results.json",dict(registered=sha(root/"donor_protocol.json"),pair_count=len(eligible),enrolled_pairs=len(by),
        tasks=len(set(groups)),absolute_fork_tick_gap={"min":min(gaps),"median":float(np.median(gaps)),"max":max(gaps)},
        outcomes=out,pairs=[[c["id"] for c in pair] for pair in eligible]))


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("mode",choices=("register","grade"));p.add_argument("--part",default="test");p.add_argument("--root",type=Path,default=OUT)
    a=p.parse_args();register(a.root) if a.mode=="register" else grade(a.root,a.part)
