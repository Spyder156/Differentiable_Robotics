"""Prospective matched native control schedule. No existing outcome is read."""
import argparse
import hashlib
import json
from pathlib import Path

SUITES = ("spatial", "object", "goal", "10")
# Both partial waves are balanced across suites. All subjects appear before repeats.
TASK_ORDER = (0, 4, 2, 6, 8, 1, 3, 5, 7, 9)
MODES = ("fixed", "direct", "turn")
REWARD_MODES = ("reward_fixed_turn", "reward_fixed_direct")


def register(dest):
    cases = [dict(suite=suite, task=task, init=init, id=f"{suite}_t{task:02}_i{init:02}",
                  exposure="withheld_long" if suite == "10" else "familiar")
             for init in (12, 42) for task in TASK_ORDER for suite in SUITES]
    spec = dict(cases=cases, modes=MODES, seeds=[11, 22, 33], reward_modes=REWARD_MODES,
                training="1183 train and 131 validation short-suite demonstrations; all 10 long-suite instruction trajectories excluded from new motor optimization. Historical camera pretraining is separate.",
                cases_source="Official initial-state indices chosen before new weights or native outcomes. These benchmark scenes can have historical exposure in other studies.",
                primary="All 40 task identities at index 12, seed 11, all three modes. A second full block at 42 and seeds 22 then 33 enter as time permits. Counts and fully paired blocks always reported.",
                returns_panel="Two fixed-motor clocks trained on native returns: prioritize same eight identities (suite x indices 0 and 4) at 12, then all other matched cases. Source layout indices 17 and 36; valuation 7.",
                controls="One natural action for each 20 Hz physical observation. Goal or suite horizon ends the trial. Every complete 20-tick block launches two newly decoded native 20-action proposals. At t%20==0 all launch. The next launch occurs once at phase 5..15. Fixed uses 10. The current observation precedes any new proposal.",
                inputs="Frozen ordered camera networks with separate exterior/wrist PCA; 17 x 32 coefficients per view, eight-observation state mixer on 12 observed rows for causal secants, actual gripper and hand q[8], previous applied action[7], mean-pooled instruction CLIP[512]. Native encoder source precision BF16 and FP16 coefficients; actor full FP32. No oracle, future inputs, recorded target states or phase labels.",
                measures="Primary native whole task. Secondary documented target grasp and held lift over 25mm; log real paid launches, actual time remaining at termination, exact applied command vs held plan and all four initial fingerprints.",
                source_camera="26920884f24061ea3e65237c608fe64a9e8e6ddd9fb276042cea9c493cbff732",
                horizon={"spatial":220,"object":280,"goal":300,"10":520}, control_hz=20)
    contents = json.dumps(spec, indent=2) + "\n"
    if dest.exists() and dest.read_text() != contents:
        raise ValueError("Previously registered protocol differs")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(contents)
    print(hashlib.sha256(contents.encode()).hexdigest())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    register(p.parse_args().destination)
