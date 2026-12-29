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
        comp=d["groups"]["all"]["primary_vs_comparator"]
        rows=[]
        for model,v in d["groups"]["all"]["models"].items():
            rows.append([model.replace("_"," "),f"{v['goals']}/{v['n']}",v["retry_calls"],v["vs_carry"]["wins"],v["vs_carry"]["losses"]])
        sections.append(dict(title="Can dual-view geometric recovery beat a direct gate on a newly collected layout?",
            note=f"The full native result uses {d['cases']} shared prefixes, {d['branch_episodes']} terminal futures and one new layout on each instruction. Both tangents use all 4,610 input coordinates. The primary scalar projects their change onto one fixed calibration direction. A separate magnitude comparison retains orthogonal changes. The decision threshold was set on the original sixty cases. The new branch outcomes were unavailable when predictions were locked. Same recovery opportunity and motor for each rule.",
            head=["Decision rule","Full task goals","Retries","Rescued vs carrying","Spoiled vs carrying"],rows=rows))
        lo,hi=comp["task_interval_pp"]
        parts.append(dict(name="Prospective recovery · two camera views, measured fingers and a fixed signed turn",color="mixed",
            text=f"The trained mixer followed by fixed geometry solved {comp['a']}/{comp['n']} new native cases. The matched direct gate solved {comp['b']}. Paired geometric gains and losses were {comp['wins']} and {comp['losses']}, with a task interval of {lo:+.1f} to {hi:+.1f} percentage points. Watch both physical futures for every decision.",href="../encoder_ablation/recovery_third/reader/index.html"))


    early=exp/"recovery_early"
    if (early/"reader/index.html").is_file() and (early/"independent_scores.json").is_file():
        d=json.loads((early/"independent_scores.json").read_text())
        comp=d["groups"]["all"]["primary_vs_comparator"]
        batch=d["equal_budget"]
        parts.append(dict(name="Precontact recovery · can images help while the fingers are still open?",color="mixed",
            text=f"At a decision six controls before nominal closure, both cameras solved {comp['a']}/{comp['n']} and finger readings solved {comp['b']}. Both primary readouts were identically fit on 36 genuine terminal differences. Giving each method exactly one retry per instruction and layout yielded {batch['goals'][d['primary']]} and {batch['goals'][d['direct']]} goals. Inspect both new native futures and all prespecified comparators.",
            href="../encoder_ablation/recovery_early/reader/index.html"))
        rows=[]
        for scope,group in d["groups"].items():
            for name in (d["primary"],d["direct"],"goal","carry","retry"):
                if name not in group["models"]:continue
                v=group["models"][name]
                rows.append([scope,name.replace("_"," "),f"{v['goals']}/{v['n']}",v["retry_calls"],v["vs_carry"]["wins"],v["vs_carry"]["losses"]])
        sections.append(dict(title="Which observations support a useful regrasp before the fingers have closed?",
            head=["Task exposure","Source-trained rule","Native goals","Retries","Gains vs carry","Losses vs carry"],rows=rows,
            note="Actual nominal, near-shifted, and far-shifted object positions on two new layouts per instruction. Both the calibration and evaluation decisions occur six ticks before the nominal reference first commands gripper closure. Linear readouts keep the complete ordered camera or finger histories. Every terminal outcome was independently reconstructed after the 54 predictions were sealed."))


    timing=exp/"recovery_timing"
    if (timing/"reader/index.html").is_file():
        d=json.loads((timing/"independent_scores.json").read_text())
        g=d["groups"]["all"];p=g["primary"];rows=[]
        for name,v in g["models"].items():
            rows.append([name.replace("_"," "),f"{v['goals']}/{v['n']}",v["early"],v["late"],v["never"],f"{v['blind_matched_by_instruction']:.1f}"])
        sections.append(dict(title="Can a single shared mixer choose between early recovery, later recovery and carrying?",rows=rows,
            head=["Policy","Complete goals","Early retry","Wait, then retry","Continue both times","Blind expected goals at matched per-task frequencies"],
            note="One shared policy receives final-goal credit through both time points using the three genuine terminal futures. Each of 36 calibration trees supplies the early, late and carry returns. During evaluation a positive early score ends the decision process. A late observation can affect behavior only when the policy continues early. Both opportunity times and the recovery motor are provided."))
        parts.insert(0,dict(name="Whole-trajectory credit · watch one mixer choose early, late or continue",color="mixed",
            text=f"Geometry completed {p['a']}/{p['n']} test trees and direct timing {p['b']}/{p['n']}. An oracle choosing among the three actual futures could solve {g['oracle']}. Inspect every native branch, both scores from the shared mixer and the exact differentiation of final goal success.",
            href="../encoder_ablation/recovery_timing/reader/index.html"))


    surprise=exp/"recovery_surprise"
    if (surprise/"reader/index.html").is_file():
        d=json.loads((surprise/"independent_scores.json").read_text())
        g=d["groups"]["all"];p=g["primary"];n=d["new_disturbances"]["all"]["primary"]
        cells=[]
        for label,scores in (("54 reused static perturbations",d["reused_conditions"]),("36 new late disturbances",d["new_disturbances"]),("All 90 test trees",d["groups"])):
            for k in ("angle_true","direct_true","angle_intact","magnitude_true","always_early_retry","always_late_retry","always_carry"):
                v=scores["all"]["models"][k]
                cells.append([label,k.replace("_"," "),f"{v['goals']}/{v['n']}",v["early"],v["late"],v["never"]])
        sections.append(dict(title="Can shared timing adapt when the disturbance starts after the early observation?",
            head=["Test population","Timing policy","Whole goals","Early retry","Late retry","No retry"],rows=cells,
            note="The union model trains on 60 complete three-branch native trees, including unannounced changes in friction or a physical slip. The model receives the same sensors and goal at either opportunity. We report the 36 new late-disturbance test cases separately from the 54 reused static-placement cases."))
        x=d["early_sensor_equality"]
        parts.insert(0,dict(name="Unified timing · see a disturbance arrive after identical early pictures",color="mixed",
            text=f"Using one shared signed-turn rule at both times solved {p['a']}/{p['n']}; direct timing solved {p['b']}. On just the 36 new late disturbances they solved {n['a']} and {n['b']}. All early measurements were identical to their nominal siblings in {x['exact']}/{x['pairs']} comparisons. Scrub the three real futures and compare every alternative timing.",
            href="../encoder_ablation/recovery_surprise/reader/index.html"))


    credit=exp/"recovery_timing/credit_contrast.json"
    if credit.is_file():
        t=json.loads(credit.read_text())["groups"];a=t["angle_true/all"]["joint_vs_independent"];b=t["direct_true/all"]["joint_vs_independent"]
        parts.append(dict(name="Return credit · joint timing versus separate early and late losses",color="mixed",
            text=f"With identical calibration windows, source thresholds, model sizes and training samples, full-tree and separate decision rewards yielded {a['a']} versus {a['b']} geometric solves and {b['a']} versus {b['b']} direct solves on the original 54 test trees. Both rules were executed with a maximum of one retry.",
            href="../encoder_ablation/recovery_timing/credit_contrast.json"))
    support=exp/"recovery_early/matched_support.json"
    if support.is_file():
        parts.append(dict(name="Physical control · same finger histories and different images before closure",color="mixed",
            text="All 36 prospective siblings stayed within one millimetre in both finger readings for twenty ticks. Both camera sequences changed. Zero qualifying pairs strictly reversed which branch completed the task. The preregistered visual-versus-finger accuracy on those pairs is undefined.",href="../encoder_ablation/recovery_early/matched_support.json"))


    remaining=exp/"recovery_surprise/failure_stages.json"
    if remaining.is_file():
        parts.append(dict(name="When timing cannot finish the goal · inspect all forty failed starts",color="negative",
            text="Nineteen of forty starts lifted the recovery target on at least one of the three native trajectories but still missed the final goal. Four never touched it, ten touched without grasping, and seven grasped without a held lift. The record lists the observed stage, object, branch and actual time for each start.",
            href="../encoder_ablation/recovery_surprise/failure_stages.json"))

