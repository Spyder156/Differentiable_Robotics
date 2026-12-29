"""Separate observed recovery evidence from independent physical replication."""
import json


def sensor_findings(root, sections, parts):
    exp=root/"encoder_ablation"
    sensor=exp/"sensor_readout"
    if (sensor/"report/index.html").is_file():
        g=json.loads((sensor/"scores.json").read_text())["groups"]["replication/all"]
        rows=[]
        for arm in ("exterior","fingers","wrist","exterior_fingers","exterior_wrist","exterior_wrist_fingers"):
            v=g["models"]["mixer/"+arm];sib=v["siblings"]
            rows.append([arm.replace("_"," + "),f"{v['goals']}/{g['n']}",v["calls"],v["half_goals"],
                         f"{sib['wins']}/{sib['n']}",f"{sib['both_correct']}/{sib['n']}"])
        sections.append(dict(title="Which sensors can support a recovery decision when each head is trained separately?",
            note="Exploratory replay using the already measured 90 paired cases. Each temporal mixer trains on the same 60 earlier reward differences with the same instruction and twenty observation times. Each camera has all 2,304 coordinates. Equal-budget scores allocate one retry between two layouts of every instruction and disturbance, 45 total. A sibling pair has identical commands and opposite optimal decisions.",
            head=["Inputs in addition to instruction","Full goals","Retry calls","Goals at 45 calls","Correct sibling ranking","Both individual decisions correct"],rows=rows))
        parts.append(dict(name="Recovery sensors · can the wrist image distinguish the useful regrasp?",
            color="mixed",text="Inspect 28 same-command sibling pairs, with wrist and external video and measured fingers. On the second panel, a linear wrist readout ranked ten of twelve pairs correctly. Only one pair straddled its action threshold with both choices correct. Separate training on fingers alone worked better for the action choice on this panel.",href="../encoder_ablation/sensor_readout/report/index.html"))
    if (exp/"modality_fork/finger_history_overlap.json").is_file():
        parts.append(dict(name="Finger feedback · were the two opposite decisions mechanically indistinguishable?",color="mixed",
            text="All 28 opposite-preference sibling pairs shared the same twenty commands and instruction. None stayed within two millimetres on each of the two finger joints throughout those twenty ticks. The current paired evidence cannot separate visual recognition of a failed grasp from the physically different finger response in these cases.",
            href="../encoder_ablation/modality_fork/finger_history_overlap.json"))
    native=exp/"recovery_third"
    if (native/"reader/index.html").is_file() and (native/"independent_scores.json").is_file():
        d=json.loads((native/"independent_scores.json").read_text())
        comp=d["groups"]["all"]["geometry_vs_direct"]
        rows=[]
        for model,v in d["groups"]["all"]["models"].items():
            rows.append([model.replace("_"," "),f"{v['goals']}/{v['n']}",v["retry_calls"],v["vs_carry"]["wins"],v["vs_carry"]["losses"]])
        sections.append(dict(title="Can dual-view geometric recovery beat a direct gate on a newly collected layout?",
            note=f"The full native result uses {d['cases']} shared prefixes, {d['branch_episodes']} terminal futures and one new layout on each instruction. Both tangents use all 4,610 input coordinates. The primary scalar projects their change onto one fixed calibration direction. A separate magnitude comparison retains orthogonal changes. The decision threshold was set on the original sixty cases. The new branch outcomes were unavailable when predictions were locked. Same recovery opportunity and motor for each rule.",
            head=["Decision rule","Full task goals","Retries","Rescued vs carrying","Spoiled vs carrying"],rows=rows))
        lo,hi=comp["task_interval_pp"]
        parts.append(dict(name="Prospective recovery · two camera views, measured fingers and a fixed signed turn",color="mixed",
            text=f"The trained mixer followed by fixed geometry solved {comp['a']}/{comp['n']} new native cases. The matched direct gate solved {comp['b']}. Paired geometric gains and losses were {comp['wins']} and {comp['losses']}, with a task interval of {lo:+.1f} to {hi:+.1f} percentage points. Watch both physical futures for every decision.",href="../encoder_ablation/recovery_third/reader/index.html"))

