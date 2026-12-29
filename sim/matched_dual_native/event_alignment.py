"""Measure observed boundary timing near real physical interactions with a phase-matched null."""
import argparse
import json
from pathlib import Path
import numpy as np

EVENTS=("target_grasp_onset","target_grasp_release","target_held25_onset","previous_jaw_switch")


def onsets(x):
    x=np.asarray(x,bool)
    return np.flatnonzero(x[1:] & ~x[:-1])+1


def trial(path):
    with np.load(path) as f:
        steps=int(f["steps"]);blocks=steps//20
        labels=f["terminals"].astype(int)
        g=f["grasp"][:,labels]
        held=g&(f["rise"][:,labels]>.025)
        if blocks==0:return {}
        cuts=f["launch"];second=cuts[(cuts<blocks*20)&(cuts%20!=0)]
        assert len(second)==blocks
        phases=second%20
        choices=np.arange(5,16)
        dist=np.bincount(phases,minlength=16)[choices]/blocks
        mark={"previous_jaw_switch":np.flatnonzero(np.diff(f["a"][:,6])!=0)+2}
        if len(labels):
            target_g=g.any(1)
            mark.update(target_grasp_onset=onsets(target_g),target_grasp_release=onsets(~target_g),
                        target_held25_onset=onsets(held.any(1)))
        rows={}
        for name,events in mark.items():
            # If no permitted second launch could land at or at most two ticks after the
            # event, exclude the event for BOTH observed and counterfactual schedules.
            eligible=events[(events<blocks*20)&(events%20>=3)&(events%20<=15)]
            if not len(eligible):
                rows[name]=[0,0,0.,0];continue
            event_phase=eligible%20
            near=(choices[None,:]>=event_phase[:,None])&(choices[None,:]<=event_phase[:,None]+2)
            realized=phases[eligible//20]
            observed=int(((realized>=event_phase)&(realized<=event_phase+2)).sum())
            expected=float((near@dist).sum())
            fixed10=int(((10>=event_phase)&(10<=event_phase+2)).sum())
            rows[name]=[len(eligible),observed,expected,fixed10]
        return rows


def summarize(root):
    cache=root/"event_rows";cache.mkdir(exist_ok=True);allrows={}
    for path in sorted((root/"trials").glob("*/*_i12.npz")):
        tag=path.parent.name;name=path.stem
        f=cache/f"{tag}__{name}.json"
        if not f.exists():
            data=trial(path);tmp=f.with_suffix(".part");tmp.write_text(json.dumps(data));tmp.replace(f)
        allrows.setdefault(tag,{})[name]=json.loads(f.read_text())
    result={}
    for tag,rows in allrows.items():
        tasks=sorted(rows)
        modes={}
        for name in EVENTS:
            values=np.array([rows[t].get(name,[0,0,0.,0]) for t in tasks])
            n,obs,expected,fixed=values.sum(0)
            stats=dict(eligible_events=int(n),observed_calls_within_0_to_2_ticks=int(obs),
                       within_episode_phase_permutation_expected=expected,fixed10_on_same_states=int(fixed))
            if n:
                rng=np.random.default_rng(1072);ix=rng.integers(len(tasks),size=(10000,len(tasks)))
                denominator=values[ix,0].sum(1);ok=denominator>0
                delta=(values[ix,1]-values[ix,2]).sum(1)[ok]/denominator[ok]
                stats.update(observed_minus_expected_pp=float(100*(obs-expected)/n),
                             task_cluster_bootstrap_95_pp=(100*np.quantile(delta,[.025,.975])).tolist())
            modes[name]=stats
        result[tag]=dict(cases=len(tasks),by_event=modes)
    doc=dict(measure="Count every target event at phase3..15 in complete 20-control blocks. Recorded native second launch must arrive between event and event+2 ticks. Compute the exact expected alignment under a random reassignment of this same episode's observed second-cut phases to its complete macroblocks. A second descriptive reference uses phase10 throughout. No counterfactual success is inferred; each actor visited its own states.",
             sensors="Target events are post-hoc Robosuite bilateral-grasp and measured 25 mm height. Jaw switch is first observation after a real actuator sign change, including at grasp release. An event is counted even when phases are constant. Multiple events in a physical trial stay clustered in uncertainty estimates. One distinct task/layout12 per policy row.",
             policies=result)
    tmp=root/"event_alignment.part";tmp.write_text(json.dumps(doc,indent=2,allow_nan=False)+"\n");tmp.replace(root/"event_alignment.json")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("root",type=Path);summarize(p.parse_args().root)
