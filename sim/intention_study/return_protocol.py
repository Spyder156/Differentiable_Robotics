"""Register paired stochastic whole-episode policy gradient, its controls and exposure."""
import hashlib
import json
from pathlib import Path

H=Path('/media/raghav/HardDrive1/ActionTokenisation/intention_study')
SEEDS=(11,22,33)
SUITES=('spatial','object','goal')
TRAIN_LAYOUTS=(3,13,23,33)
SOURCE_TASK_IDS={'spatial':[34,37,38,35,31,32],'object':[24,22,26,23,21,28],'goal':[19,17,14,12,18,15]}


def key(*values):
    return hashlib.sha256(json.dumps(values,separators=(',',':')).encode()).hexdigest()


def ordered(seed,cycle):
    jobs=[dict(suite=s,task=t,layout=l,id=f'{s}_t{t:02d}_i{l:02d}')
          for s in SUITES for t in range(6) for l in TRAIN_LAYOUTS]
    return sorted(jobs,key=lambda j:key('return-source-v1',seed,cycle,j['id']))


def write(path,obj,immutable=False):
    data=(json.dumps(obj,sort_keys=True,indent=2,allow_nan=False)+'\n').encode();path.parent.mkdir(parents=True,exist_ok=True)
    if immutable and path.exists():
        if path.read_bytes()!=data:raise ValueError(f'Receipt changed {path}')
        return
    tmp=path.with_suffix('.part');tmp.write_bytes(data);tmp.replace(path)


def register():
    pool=H/'native/roster.json';parent=json.loads(pool.read_text());all_cases=parent['nominal']
    assert len(all_cases)==80
    held=[c for c in all_cases if not c['source_reward_task']]
    assert len(held)==44
    write(H/'return/protocol.json',dict(
        version=1,start='One common earliest announced trained seed-11 intention snapshot; explicit checkpoint activation and SHA before any adaptation. Competent parent fixed_11_9600 has 1183 original source demonstrations from the 30 short-suite tasks. All methods share exact initial parameters.',
        execution='Existing 96D intention, real ordered 20x7 proposal, closed-loop motor receiving actual current state; fixed physical launch every10. Each native control state is exclusively a causal function of the recorded stereo camera, measured robot, instruction and previously applied command. Whole official task endpoint is primary, no manipulator or robot labels enter objective. No disturbances injected to create failures.',
        source=dict(suites=SUITES,tasks=list(range(6)),layouts=TRAIN_LAYOUTS,public_task_ids=SOURCE_TASK_IDS,
                    per_seed='Two sweeps over all 72 starts. Each sweep shuffles these starts with a fixed hash. Six independent starts per gradient update, two independent 96D Gaussian action draws from the SAME currently deployed token issuer for every start; 144 groups=288 true native sampled episodes, 24 prospective updates per fit seed.'),
        learning='At each real query sample token from N(motion-and-opening mean, sigma^2 I_96). Feed the sampled token into both the frozen ordered-action predictor and frozen feedback controller. Only the genuine existing motion mixer and opening-map parameters on an issuance-only copy get gradients. The entire within-chunk executor, including its observation mixer, and the upstream pixel encoder are held fixed. Sum per-episode token log probabilities (never length-normalize an episode); use detached return minus independent same-reset partner return, averaged over episodes and divided by a fixed scale of 30 queries. No value model, score clipping, behavior cloning, auxiliary targets, movement reward, or detector in the policy-gradient loss.',
        exploration='On 256 source-demonstration windows, use four fixed noise draws at each of .05/.1/.2/.35/.5/.8 times the RMS token coordinate standard deviation. Select scale nearest .04 native arm RMS over the ten actually executable commands, subject to at most 5% gripper sign changes; fallback smallest disagreement then smallest miss. Same scalar scale in three fits, at every query. No calibration from native goals.',
        updates='Adam 2e-4 motion/issue learning rate, no weight decay. Zero-advantage batch skips the parameter update. Other gradients clip at norm 1 and take at most the proposed parameter step scaled by backtracking halves down to 1/128 for mean per-query conditional Gaussian KL <=0.08 on that step’s observations. No progress if even the smallest proposed step violates it. Preserve learning histories/selected not based on any target.',
        control='Same immutable initialized intent/feedback executor and trainable motion/issue copy; demo-only Adam with matching learning rate, scheduled count and trust region. For each collection batch, match the number of source expert query windows to actual policy query exposure, and supervise ten ordered physically executable actions, using source states/time alignment. SmoothL1 for standardized six arm coordinates and BCEWithLogits for jaw. Source windows from training demonstrations of the same 18 native instructions. No sampled terminal labels enter this objective. Also deploy unchanged prior, same fixed cadence. Report difference in native interaction versus offline demo exposure explicitly.',
        validation='All 18 source instruction identities at independent init28. Deploy prior, and deterministic RL/BC finals; same initial reset in all treatments. Results do not select the final step. Report source trajectories, stochastic terminal counts by suite and seed, ties, opposite-result rates and true mixer gradients.',
        test='Fixed-step deterministic models, sealed before own whole-policy held outcomes. Primary 22 reward-held instruction identities (12 familiar demonstrations but no reward learning, plus all10 genuinely action/reward-held long instructions) at in-study unused layouts16/46. All36 reward-familiar instruction/layout starts are secondary; prior is counted once independent of three adaptation seeds. Use support of all equally paired cases and task-cluster bootstrap intervals; report paired gains/losses per fit and suite, actual command/query costs and initial fingerprints. These layouts were used in distinct earlier studies.',
        held_primary=held,held_secondary=[c for c in all_cases if c['source_reward_task']],base_roster=hashlib.sha256(pool.read_bytes()).hexdigest(),
        fit_seeds=SEEDS,prospective_rosters={str(s):[ordered(s,i) for i in range(2)] for s in SEEDS},
        recovery='Use naturally observed successful full goals. Only describe recovery of a named target if actual passive evidence supports a same-target loss and re-acquisition; otherwise label jaw reversal and physical completion separately. No inference about a specific recovery response from aggregate task success.'),True)


if __name__=='__main__':register()
