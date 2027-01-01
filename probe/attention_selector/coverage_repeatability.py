"""Quantify measured differences between two independent executions at the same official starts."""
import numpy as np

from coverage_data import BASE, COVERAGE, OUT, STUDY
from data import read
from protocol import save, sha


def audit():
    population=read(OUT/"disturbed/enrolled.json")
    rows=[]
    for c in population:
        cid=c["id"]
        aa=BASE/"native/raw/disturbed"/(cid+"__carry.npz")
        bb=STUDY/"native/raw/test"/(cid+"__carry.npz")
        with np.load(aa,allow_pickle=False) as a,np.load(bb,allow_pickle=False) as b:
            n=min(c["fork"],int(a["steps"]),int(b["steps"]))
            qa,qb=a["q"][:n+1],b["q"][:n+1]
            ca,cb=a["a"][:n],b["a"][:n]
            first8=np.abs(ca[:8,:6]-cb[:8,:6])
            rows.append(dict(id=cid,reached=bool(a["reached"]) and bool(b["reached"]),
                equal_initial_proprio=np.array_equal(qa[0],qb[0]),
                equal_initial_exterior=bool(a["front_hash"][0]==b["front_hash"][0]),
                equal_initial_wrist=bool(a["wrist_hash"][0]==b["wrist_hash"][0]),
                equal_initial_native_state=bool(a["initial"]==b["initial"]),
                equal_query_seeds=np.array_equal(a["seeds"][a["pi_ticks"]<n],b["seeds"][b["pi_ticks"]<n]),
                first_proposal_linf=float(np.max(abs(a["proposals"][0]-b["proposals"][0]))),
                first_applied_linf=float(np.max(abs(ca[0]-cb[0]))),
                mean_first8_arm_abs=float(first8.mean()),jaw_sign_disagreements=int(np.sum((ca[:,6]>0)!=(cb[:,6]>0))),
                last_compared_hand_distance_mm=float(np.linalg.norm(qa[-1,:3]-qb[-1,:3])*1000)))
    def stats(field,group):
        values=[r[field] for r in group]
        return dict(n=len(group),minimum=float(np.min(values)),median=float(np.median(values)),
                    p90=float(np.quantile(values,.9)),maximum=float(np.max(values)),exact_zero=int(sum(v==0 for v in values)))
    measured=[r for r in rows if r["reached"]]
    output=dict(matched_starts=len(rows),true_fork_position_mm=stats("last_compared_hand_distance_mm",measured),
        first_proposal_linf=stats("first_proposal_linf",rows),first_applied_linf=stats("first_applied_linf",rows),
        first8_arm_mean_abs=stats("mean_first8_arm_abs",rows),any_jaw_sign_disagreement=sum(r["jaw_sign_disagreements"]>0 for r in rows),
        exact_initial={k:sum(r[k] for r in rows) for k in rows[0] if k.startswith("equal_")},
        source_summary=sha(COVERAGE/"cross_worker.json"),source=sha(__file__),rows=rows)
    save(COVERAGE/"execution_repeatability.json",output)
    return output


if __name__=="__main__":
    audit()
