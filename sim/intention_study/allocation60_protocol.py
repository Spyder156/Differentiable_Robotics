"""Lock an exactly six renewal allocation over sixty controls before any native return."""
import hashlib
from pathlib import Path
from return_protocol import H,key,write

def main():
    modes=('signed','direct');seeds=(11,22);source={}
    for seed in seeds:
        schedules=[]
        for suite in ('spatial','object','goal'):
            for task in range(6):
                ls=sorted((1,5,10,21,35,48),key=lambda l:key('alloc60-order',seed,suite,task,l))
                schedules.append([dict(suite=suite,task=task,layout=l,id=f'{suite}_t{task:02d}_i{l:02d}') for l in ls])
        seq=[]
        for sweep in range(6):
            seq+=sorted([s[sweep] for s in schedules],key=lambda c:key('alloc60-sweep',seed,sweep,c['id']))
        source[str(seed)]=seq[:96]
        assert len(set(c['id'] for c in seq[:96]))==96
    held=[dict(suite=s,task=t,layout=l,id=f'{s}_t{t:02d}_i{l:02d}') for l in (14,39)
          for s in ('spatial','object','goal','10') for t in (range(10) if s=='10' else range(6,10))]
    p=H/'models/command_11_5400.pt';sha=hashlib.sha256(p.read_bytes()).hexdigest()
    assert sha=='41d373490cebf0866a4fed2f5daefc6b69e0913fee6d4d5f54b678566cec2fff'
    reg=dict(version=1,motor_sha256=sha,modes=modes,seeds=seeds,source=source,held=held,nominal_physics=True,
        enrolled=dict(source=768,updates_per_fit=16,actual_source_resets_per_fit=192,held=308,held_distinct_starts=44,reward_held_instructions=22),
        motor='Single immutable mature command_11_5400. Each renewal issues its actual 96D token and [20,7] plan from its current 12-state causal history. Between renewals apply the exact ordered action at the true age.',
        timing='Six openings per 60 including tick zero. The six positive integer gaps sum to 60 including the gap from last opening to next block. Every gap lies in [1,20]. No 20-tick subwindow calendar. Count all positive gaps completing the block after each candidate option. If both options are legal, use log(count_open/count_wait) plus learned evidence. Otherwise execute the sole legal action and omit it from REINFORCE.',
        architecture='Equal learned dimensions and layer initialization across readouts. Reuse the 96D causal temporal mixer, condition on the currently held token and a learnable zero-initialized linear embedding of age/20, remaining openings/5 and physical phase/60. Signed compares outgoing-minus-incoming normalized motion in all coordinates with the learned signed reference. Direct replaces that vector with the normalized current mixed state. Each subtracts its own immutable initial readout on identical causal inputs. At update zero both laws are identically the same uniform-over-feasible-compositions distribution. No fitted per-arm threshold.',
        learning='For each update use six different source task-layout states and two independent full native timing draws per state. Both initial schedules/returns are eligible without filtering. Adam .0002; source terminal return only, paired difference baseline. Sum over all genuinely discretionary Bernoulli actions; divide by fixed 12 episodes and scalar 30. Gradient clip norm1; up to eight backtracks to mean conditional Bernoulli KL <=.02. All 16 updates retained, no early stopping, model or threshold selection. Matched draws for competing gates per seed/tick and identical starting motor.',
        controls='Run fixed10 once. Run signed and direct and signed source-calendar exogenous, each seed on all 44. Donor chooses an entire feasible six-opening calendar from complete blocks in that seed’s final four signed-source updates, hash sampled per held block independent of target observations. Partial terminal blocks reported. Seal all weights and source calendars before first held reset.',
        endpoints='Official whole-task returns on all held starts; task/seed paired bootstrap separately familiar-short (12 return-unseen) vs long (10 return-and-action-unseen). Report same motor, equal six launches per complete block, schedules, gap histograms, fraction of twenty-control subdivisions with different opening counts (ordered by position), incomplete block costs, gripper sign changes aligned against schedules as descriptive only. All initial fingerprints and complete reports certified. This is separate from the two-in-twenty test and evaluates this budget family only.',
        freshness='Source layouts and both target layouts are disjoint from this experiment’s earlier enrolled intention-study cohorts checked during registration. Public benchmark may have seen them in outside work. 30 short instructions familiar to warm action model; only 18 are return fit.')
    write(H/'allocation60/protocol.json',reg,True)
if __name__=='__main__':main()
