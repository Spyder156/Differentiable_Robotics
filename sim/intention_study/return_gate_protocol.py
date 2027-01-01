"""Prospective terminal-only joint opening and intention pilot on fresh held layouts."""
import hashlib
import json
from return_protocol import H,SEEDS,write


def register():
    primary=H/'return/protocol.json';p=json.loads(primary.read_text())
    cases=[]
    for layout in (11,37):
        for old in p['held_primary']:
            if old['layout']!=16:continue
            cases.append(dict(suite=old['suite'],task=old['task'],layout=layout,id=f"{old['suite']}_t{old['task']:02d}_i{layout:02d}"))
    assert len(cases)==44
    design=dict(
        title='Can official terminal return jointly train when to replace an intention and which intention to execute?',
        relation='Separate matched pilot. Primary fixed10 return study remains unchanged. Reuse its same 300-update parent, chosen stochastic token scale, optimizer, 96-dimensional motor, source cases/order, pairs and 24 source updates. Its trained fixed10 control had its own actual on-policy measurement; no closed-loop or token samples are borrowed for the two new arms.',
        source='For each of fit seeds11/22/33 each new signed and direct policy executes its own 288 true source episodes while its weights evolve. Each batch contains six task/initialization groups with two independent native trajectories. Recorded return is the sole learning signal. All source rollouts are nominal from reset, with naturally sampled tokens and choices. The registered target layouts 11/37 are excluded from every source/sigma/threshold computation.',
        train_rosters=p['prospective_rosters'],seeds=SEEDS,
        model='Two identically initialized 96D issuers, motion mixers and readout networks per fit seed. Current normalized plan-conditioned state versus full signed difference of two normalized displacement vectors across actual t−4,t−2,t emitted measurements. Both share the direction projection on the preceding mixed state + held intention. Reinitialize the plan/path/orientation networks with the same seed before outcomes; do not give the signed arm a pre-trained orientation head. The actual action motor and observation executor remain frozen.',
        cadence='Every native 20-control block opens at phase0. At phases5..14 while the second opening is unspent, draw a Bernoulli event from the current conditional propensity; phase15 forces an opening. Exactly two launches per complete block for all arms; count actual launches on all unfinished blocks. Fixed second opening is10. All policies have the same 20-action motor horizon.',
        calibration='Fit only a source-demonstration global logit scale (SD with .1 floor) and intercept per new arm so expected second opening on 256 clean recorded expert blocks is phase10 before terminal training. Clip standardized logits to ±8. Keep calibration fixed; record true source and held cut distributions and every mandatory action. No source terminal result, hidden event or target time is used to initialize gates.',
        gradient='Add score functions of all genuine sampled Gaussian tokens and Bernoulli continues/opens; never assign a Bernoulli gradient to mandatory openings. Use independent sibling terminal return as baseline. Detach previous sampled held tokens and live sensor history before scoring. Report token-only and hazard-only derivative norms into the true causal motion mixer, hazard readouts and issue head before combining, plus real parameter distances. Fixed per-episode divisor30. Same 2e−4 Adam and gradient clipping as primary; constrain each update to mean latent KL<=.08 per actual opening and Bernoulli KL<=.02 per actual nonforced candidate by identical backtracking. No demonstrations in gradient, no latent/phase/return target, no detector or engineered functional reward.',
        testing='For each completed fit seed seal both trained dynamic actors, source calibration, donor phase pool and fixed actor before any of its 44 prospective outcomes. All44, 22 reward-excluded instructions × 2 within-study unused layouts. Both online candidate policies deploy mean tokens and the same deterministic pseudorandom uniforms keyed only by suite/task/layout, fit seed and physical candidate tick (shared common random numbers). This preserves learned probabilities instead of thresholding a per-tick hazard at 0.5. Endpoint statistic is paired native success, paired by task and layout with bootstrap clusters by instruction. Report realized query counts; never pool independent repetitions as distinct physical cases.',
        arms=['signed_live','direct_live','fixed_trained','signed_fixed10','signed_source_clock'],
        controls='The last two retain the signed-trained token issuer and frozen executor. A fixed second launch at ten or an exogenous source-derived clock (phase histogram from last 4 source batches of that same signed training, sampled via hash of held ID, fit seed and block index) pays the same two genuine openings per complete block. Collection and grading preserve all earlier incomplete suffixes and unsuccessful goals.',
        enrollment=cases,source_fixed_sha=hashlib.sha256(primary.read_bytes()).hexdigest(),
        planned=dict(new_source=1728,held=660,source_updates_per_arm_seed=24,staged='Complete both trained issuers and entire five-way held roster for seed11, then seeds22/33. All three fit seeds are enrolled in advance; if the clock guard binds, report only complete paired waves and exact outstanding counts. No efficacy-based stopping.'))
    write(H/'return_gate/protocol.json',design,True)


if __name__=='__main__':register()
