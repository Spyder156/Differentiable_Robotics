from pathlib import Path
import hashlib,json,sys

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb')as f:
        for s in iter(lambda:f.read(1048576),b''):h.update(s)
    return h.hexdigest()

def main(root):
    from paths import MODES
    root=Path(root);cases=[dict(suite=k,task=t,init=i) for k in ('spatial','object','goal','10') for t in range(10) for i in (18,36)]
    spec=dict(modes=list(MODES),seeds=[11,22,33],cases=cases,steps=6000,batch=20,select=[1500,3000,4500,6000],
      demo_hz=10,native_hz=20,source_train=1183,source_validation=131,ordered_horizon=12,cut_candidates=[2,4,6,8,10],
      task="Reproduce previous startup/mature-window bends. Compare geometric paths with ordinal slots, parameter-matched seconds-based position lookup, and physically timed unique observations. Final physical geometry gates its continuous lag modulation by the change between adjacent distinct sensory observations and excludes padded keys from attention and motor. The full policy separately preserves real elapsed time, absolute time and actual held command times elapsed interval in its motor memory using the parameter-shared existing sensor projector. Thus static observations over physically advancing time can change the action plan without producing a turn. Every enriched point retains all 2304 visual coordinates and a learned 2304D residual. Same initialized architecture and full ordered action loss per seed. Stop and fewer than three physical times have zero geometric evidence. Historical-emission variant computes each of the three end states from its own real prefix of up to eight distinct observations. Emitted clocks leave the latest revisable motor memory intact.",
      native="All four LIBERO suites × ten task identities × starts 18,36; 30 source-task, 10 unseen-task names. Same starts as original permits baseline matching; these are confirmatory ablation starts, not new suite items. Two full ordered commands-sequence queries in each completed 12-control block. Identical case/block/candidate hash draws for conditional and source-duration clocks. Standard motor, contact endpoints and source assets unchanged. Execute all three policy seeds, with same-turn-motor duration for full physical and emitted geometries. On each of the two geometric actors independently substitute the other full-dimensional three-vector readout while preserving original motor memory, decoder, and weights. The full physical turn also runs fixed six on its own motor. Costs include every applied command and every incomplete final macroblock. Report no held-out tuning, endpoint uncertainty clustered by distinct task.",
      analysis="At frozen legacy weights measure identical all-input/time histories, static images/proprio/actions with advancing clock, natural histories and prefix-latest vs retrospective bends at native t0/2/4 and mature >=8. Within weighted actors test padding, repeated interior timestamps, variable sampling, clean 3-time path, stationary hold, source-window motor plan equality under alias insertion, no future peek, effective full-state rank and raw turn spread. Restrict explanatory component attribution to the matched single positional substitution; full physical is bundled.",
      legacy_assets_sha256=sha(root/'legacy/protocol.json'),split_sha256=sha(root/'data/multichunk/cache/manifest.json'),
      trainer_sha256={k:sha(root/'code'/k) for k in ('paths.py','fit_time.py','protocol_time.py','native_time.py')},
      original_source_sha256={k:sha(root/'legacy/code'/k) for k in ('joint.py','fit_joint.py','native_joint.py')})
    p=root/'protocol.json';data=json.dumps(spec,indent=2,sort_keys=True)+'\n'
    if p.exists():assert p.read_text()==data
    else:p.write_text(data)
if __name__=='__main__':main(sys.argv[1])
