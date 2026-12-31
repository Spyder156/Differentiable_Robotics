"""A fresh source-coverage comparison after the original clean validation ceiling."""
from pathlib import Path
from protocol import save,OUT,sha

STUDY=OUT.parents[1]/"attention_arrival"
COVERAGE=STUDY/"selector_coverage"
MODES=("schedule","robot_plan","latest","turn","common_turn")
REGIMES=("clean_equal","shift_equal","mix_equal","both_expanded")
OPTIONS=("extra_pass","refresh","arrival")


def register():
    save(COVERAGE/"protocol.json",dict(
        question="Does adding actual failure-inducing source experience teach when to spend extra attention or a new motor query on fresh physical starts?",
        separation="The original 88 cases and original 108/54 source protocol remain independent. This new experiment was designed after the original 44 reached clean validation cases all solved; before any of the 66 fresh disturbance target returns were produced or opened.",
        design="18 source instructions, four fit layouts 8/18/33/41, one validation layout 23, two cue bands. Each underlying case is attempted with nominal actuator and prescribed lag/drift. Group by the source native physical case and cue band. No hidden mode, target labels, task ID, layout, perturbation identity or commanded disturbance enters any selector.",
        source_budget="Primary matched sample sizes restrict to groups where both clean and shifted cases reached the prescribed decision and every relevant branch shares its exact prefix. For n such groups, clean_equal uses n clean rows, shift_equal n measured shifted rows, and mix_equal n rows: exactly one per group, clean or shifted alternating groups sorted by fixed SHA('coverage-source-mix/'+group). both_expanded uses all 2n. Report excluded and all-registered counts and source intervention contrast, including zero signs. Validation uses both clean and shift on common eligible groups with equal weight.",
        readouts=dict(schedule="Time and queue age",robot_plan="Measured robot history summary, issued plan, time and age",latest="Latest 96D goal-conditioned camera context plus robot and plan",
                      turn="Full signed observation-time turn in relative slots plus common context",common_turn="Full signed turn across three genuine trailing windows evaluated at a common last position; latest endpoint remains identical"),
        training="Same frozen base motor and first-pass observer, one independent regularized paired-return regressor per native option. Predict binary official option success minus ordinary success, including ties. Same shared-context kernel and .01/.1/1/10 penalty grid as original registration; choose lowest squared error on matched clean+shift validation and retain source-only fit. No original test labels. Diagnostic held stale variant inherits decisions from authentic arrival model and supplies no target in fitting.",
        prospective="Score exact same independently preregistered 66 case IDs (22 excluded instructions at layout32 × signed/neutral disturbance) on the ORIGINAL native worker for extra_pass and refresh, and on the independent arrival worker for all three source-supervised options. Sensor inputs from each worker are measured separately. Seal model, both workers' sensor digests, scores and all choices before the first of either target endpoint tables is released. State-identical cross-node cases will be identified after release; each physical within-node comparison stands independently.",
        primary="At 50% offers compare equal-size mix vs clean, comparing common-position turn and latest-state selectors for each outcome family. Use procedural exact rankings on reached strict and prospective integer choices for all reached rows. Source threshold, within four-case online budgets and 25%/75% sensitivity separate from the matched rank. Primary grading unit is a task; bootstrap whole instructions and report actual discordant gains/losses, native calls, rates, and source/held support. Report three new sensor-based arrival refinements alongside measured stale reuse where available.",
        artifacts=dict(original_selector=sha(OUT/"protocol.json"),original_disturbance=sha(OUT/"disturbed/protocol.json"))) ,True)


if __name__=="__main__":register()
