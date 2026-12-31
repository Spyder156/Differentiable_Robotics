"""Freeze the enrollment, causal feature definitions and analysis before source labels arrive."""
import argparse
import hashlib
import json
from pathlib import Path

from features import METHODS, BUDGETS, PENALTIES

HERE = Path(__file__).resolve().parent
BASE = Path("/media/raghav/HardDrive1/ActionTokenisation/attention_motor")
OUT = BASE / "selector"
OPTIONS = ("extra_pass", "refresh")
ARMS = ("carry", *OPTIONS)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value, immutable=False):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = (json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    if immutable and path.exists():
        if path.read_bytes() != data:
            raise ValueError(f"Existing immutable record differs: {path}")
        return
    staging = path.with_suffix(path.suffix + ".part")
    staging.write_bytes(data); staging.replace(path)


def registration():
    return dict(
        title="When does extra attention or replanning improve the same robot's return?",
        base="Released pi0.5 with the one-pass computation of the frozen two-pass-trained seed11 refiner. Ordinary query calendar every eight controls.",
        split=dict(fit="Short suites, task indices 0–5, official layouts 4,14, three decision-time strata (108).",
                   validation="Same short task identities, official layout 26, three strata (54).",
                   test="Short suite indices 6–9 and all ten long tasks, layouts 28,45, two time strata (88)."),
        deployment="One enrolled event per independent physical trajectory. Comparisons with overlapping physical initializations across strata are paired and clustered by instruction.",
        physical_choices=list(ARMS),
        exposures="All selectors see only pre-branch quantities available with a single shared baseline attention pass. The supplementary query or second attention output is never an input.",
        signal=dict(turn="All 96 signed coordinates of the change in normalized forward tangents of three chronological one-pass camera-context vectors. A zero-length chord yields a zero turn.",
                    latest="Latest of the same 96-dimensional camera-context vectors.", history="Three original chronological 96D camera vectors, without constructing a turn.",
                    planned_turn="Same full-vector tangent-change operator on forecast action tokens at slots 0,4,8. Prospective action order and observed physical time are distinct.",
                    bend="Euclidean norm of the signed observation-time turn.", schedule="Pre-event time and held-plan age, including grid phase.",
                    robot_plan="Measured proprioception/delta, issued parent plan, time and age.", context="Every camera model receives the same robot, plan and schedule context."),
        models=list(METHODS),regularization=list(PENALTIES),
        estimation="Kernel ridge on paired official terminal success differences, including ties. Same shared contextual, full-dimensional linear and RBF kernel recipe for every sensory readout. Fit the two advantages independently. Choose regularization by lowest mean squared error on reached strict validation states (ties favor stronger shrinkage). Keep fit-only weights. No test fitting.",
        choices="For each intervention vs carry: no intervention, always, benefit>0, source-validation quantile, a hash schedule, sequential four-case token reservations, and exact held-cohort score ranking (transductive resource allocation). A learned three-way policy may buy either treatment if its predicted advantage over carry is positive. Separate costs of an extra foundation call and an attention pass.",
        budgets=list(BUDGETS),primary_budget=.5,primary="Terminal success at 50% available extra interventions on strict held pairs; direct comparator uses latest 96D camera state with matched head and common queue. For whole prospective enrollment also retain unrequested/unavailable events.",
        analyses="Report raw counts, paired rescues and harms, always/never, equal-count policy swaps, held-population task-cluster 95% bootstrap, per-suite task outcomes, carry vs optional support (actual gains, losses, ties, reward detection). Long-suite and short-suite strata separate. Scored one-opportunity branch-table choices and actual live deployment are labeled separately.",
        budget_interpretation="Global ranking fixes exactly how many cases receive the option and sees the score distribution across independent cases. The four-case reservation serves in predeclared hashed order, reading only the current score and remaining enrolled seats. Positive utility and validation thresholds run with no access to later cases. No policy assumes probabilities inferred from target outcomes.",
        checks="Freeze all source parameters and then all held choices. Verify checksums, physical prefix audits, actual branch costs, ordinary-plan reuse, non-leakage, source/test identities and official endpoints. Any unreached or divergent prefix remains in the audit and is outside the strict sensor comparison.",
        code=dict(features=sha(HERE / "features.py"), registration=sha(__file__)),
    )


if __name__ == "__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--out", type=Path, default=OUT)
    args=parser.parse_args();save(args.out/"protocol.json",registration(),immutable=True)
