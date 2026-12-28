"""Export the PRE-registered second landmark as its own exact eight-frame native archive."""
import json
from pathlib import Path

import numpy as np

from gentle_physics import G, put, sha


def main():
    roster=[json.loads(s) for s in (G/"manifest.jsonl").read_text().splitlines()]
    truth={r["id"]:r for r in json.loads((G/"physics_inventory.json").read_text())["episodes"]}
    dest=G/"retention_transfer";dest.mkdir(exist_ok=True)
    metadata=[];omitted=[];packs={};counts={}
    for split in ("newtask","newlayout"):
        rows=[r for r in roster if r["split"]==split]; tally={"total":len(rows),"included":0,"early_terminated_or_missing_history":0,"retention_eligible":0}
        for s in range(0,len(rows),50):
            examples=[]
            for r in rows[s:s+50]:
                v=truth[r["id"]]
                with np.load(G/"data"/split/(r["id"]+".npz")) as f:
                    t=f["ticks"];decision=v["retention_tick"];want=np.arange(decision-7,decision+1);ix=np.searchsorted(t,want)
                    meta=dict(id=r["id"],task_name=r["task_name"],instruction=str(f["language"]),target_object=v["target"],target_index=r["target_idx"],
                              group=r["group"],source_tape=r["case"],init=r["init"],split=split,condition=r["mode"],initial_digest=str(f["start"]),
                              decision=decision,acquisition_decision=v["decision"],retention_tick=decision,
                              held_by_decision=v["held_by_decision"],held_at_retention=v["held_at_retention"],held_before_pulse=v["held_before_pulse"],
                              retention_eligible=v["retention_eligible"],reference_opportunity=v["reference_opportunity"],
                              sustained_loss_under_closed_jaw=v["sustained_loss_under_closed_jaw"],bilateral_loss_under_closed_jaw=v["bilateral_loss_under_closed_jaw"])
                    if ix.max()>=len(t) or not np.array_equal(t[ix],want):
                        omitted.append(dict(**meta,first_tick=int(t[0]),last_tick=int(t[-1]),reason="incomplete_eight_tick_prefix"))
                        tally["early_terminated_or_missing_history"]+=1;continue
                    prev=np.concatenate((f["previous"][None],f["actions"]))
                    examples.append(dict(**meta,rgb=f["rgb"][ix],ticks=t[ix],q=f["q"][ix],prev=prev[ix]))
                    metadata.append(dict(**meta,file=f"{split}_{s//50:03d}.npz",row=len(examples)-1))
                    tally["retention_eligible"]+=v["retention_eligible"];tally["included"]+=1
            if examples:
                p=dest/f"{split}_{s//50:03d}.npz";tmp=p.with_suffix(".part")
                with tmp.open("wb") as f:np.savez_compressed(f,**{k:np.stack([e[k] for e in examples]) for k in examples[0]})
                tmp.replace(p);packs[p.name]=dict(n=len(examples),bytes=p.stat().st_size,sha256=sha(p))
        counts[split]=tally
    for name,rows in (("rows",metadata),("excluded",omitted)):
        (dest/(name+".jsonl")).write_text("".join(json.dumps(r,sort_keys=True)+"\n" for r in rows))
    assert len(metadata)+len(omitted)==588
    put(dest/"complete.json",dict(total=len(metadata),excluded=len(omitted),splits=counts,files=packs,payload_bytes=sum(x["bytes"] for x in packs.values()),
        rows_sha256=sha(dest/"rows.jsonl"),excluded_sha256=sha(dest/"excluded.jsonl"),protocol_sha256=sha(G/"protocol.json"),
        physics_sha256=sha(G/"physics_inventory.json"),landmark="Retention: source first held lift +18 or first source planned open, whichever is earlier. Prefix ends before applying the command at this landmark. Some source phases do not have five further closed-jaw ticks; refer to explicit flags. The original held_by_decision label remains historical acquisition at acquisition_decision, not the retention target.",
        principal_label="held_at_retention among retention_eligible pairs: held at previous two plus current tick; both variants actually preheld at onset, reference closed >=5 ticks, and observations complete. sustained_loss_under_closed_jaw covers any three consecutive non-held ticks during that opportunity."))
    print(counts,flush=True)
if __name__=="__main__":main()
