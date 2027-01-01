"""Lock the nominal timing-only experiment before its first native reset."""
import hashlib
import json
from return_protocol import H,SEEDS,ordered,write


def register():
    motor=H/'models/command_11_5400.pt'
    source_digest=hashlib.sha256(motor.read_bytes()).hexdigest()
    assert source_digest=='41d373490cebf0866a4fed2f5daefc6b69e0913fee6d4d5f54b678566cec2fff'
    held=[dict(id=f'{suite}_t{task:02d}_i{layout:02d}',suite=suite,task=task,layout=layout)
          for layout in (29,42) for suite in ('spatial','object','goal','10')
          for task in (range(10) if suite=='10' else range(6,10))]
    assert len(held)==44
    source={str(seed):[c for cycle in range(2) for c in ordered(seed,cycle)] for seed in SEEDS}
    out=H/'queue_clock'
    reg=dict(source=source,held=held,seed_order=SEEDS,motor_sha256=source_digest,
        source_roles='Eighteen source short instructions indexed zero through five in each of three suites; official initializations 3,13,23,33. Two prespecified shuffled sweeps. For each mode and training seed, 24 updates each consume six starts and two independent stochastic native rollouts per start, with the true official terminal bit as the sole gradient supervision. Nominal physics, no injected failures.',
        model='Freeze every tensor of the mature seed11 command motor, including RGB encoder, motion mixer, token issuer, 20x7 ordered forecasts and all execution weights. Issue only from that motor at a paid opening, apply exact native forecast[age]. Separate same-capacity timing copies of the causal temporal mixer and path/reference projections are optimized by score functions. Signed uses the difference between normalized consecutive turn directions in 96D, direct uses the normalized current path state with the same contextual projection and observation history. No token/domain randomization, demonstration labels in the objective or close opportunity labels.',
        timing='Renew at block start and once during phases5..15; each genuine candidate at5..14 either opens or continues; forced15 if unspent. Source-only initial calibration per mode/seed centers expected second opening at phase10 using the same 256 prespecified expert RGB-derived histories. Independent sibling Bernoulli draws train each policy. Adam2e-4, clip norm1, mean KL <=.02 with up to eight backtracks; zero-advantage/no-gradient skips optimizer. All24 updates included.',
        test='Layouts 29 and 42 unused by the intention campaign before this study; possible historical exposure outside it. All 12 unseen-by-return short instructions and all 10 unseen-by-action and return long instructions, one sample per layout. Source geometry calibration common with earlier warm demonstrations; the 12 short names are familiar to the frozen motor. Seal all six head checksums and all source-donor phase pools before any held reset or officially measured held outcome. No target tuning.',
        controls='Signed, capacity-matched direct and exogenous signed source-clock each run all44 for each fit seed. Donor opening phases sampled from the signed fit’s last four native source batches, independently of target observations. Each mode uses the same frozen strong motor. The fixed10 baseline (same deterministic motor for every fit seed) is physically run once per target start, identified as a reused 44-case comparison. Common prespecified uniforms per physical tick and fit seed across the two learned modes. Report per-task/native reset parity and per-completed-block call counts; partial terminal blocks retained.',
        endpoints='All official goals, signs of paired differences, eligible object grasp/25mm lift and actual applied controls/query cost; report held-short and long separately, all discordant pairs irrespective of success, realized phase distributions and rates, exact source informative-pair count and genuine derivative/timehead update. 10,000 whole-instruction and fit-seed paired bootstrap draws. Native equal-calendar baseline issue/command parity checked against immutable motor. Static preflight and per-trajectory queued command checks independently audited.',
        counts=dict(source=1728,held=440,fully_distinct_physical_trajectories=2168,source_per_fit=288,fit_updates=24))
    write(out/'protocol.json',reg,True)
    print(len(held),hashlib.sha256((out/'protocol.json').read_bytes()).hexdigest())


if __name__=='__main__': register()
