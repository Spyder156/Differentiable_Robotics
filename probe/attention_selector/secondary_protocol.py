"""Prespecify independent physical-time, stationary image and imitation-credit diagnostics."""
from protocol import OUT,BASE,HERE,save,sha


def register():
    save(OUT/"secondary_protocol.json",dict(
        instrument="Same registered native starts/options, original release proof and source labels. No additional measured branch outcomes for scoring these variants.",
        physical_observer="Goal-conditioned frozen two-pass actor run for one pass. True t−8,t−6,t−4,t−2,t stereo images, observed robot state, actually issued nominal plan. New common-time path uses last observed token from each of three successive causal three-pair windows. Last common token must match original last token on every case.",
        stationary="Repeat one real stereo pair across all nominal observation times; hold goal, robot and plan fixed. Measure relative-slot bend and common-slot bend separately. Compare vectors from the same adjacent changing frame pair when it occurs in two adjacent encoder slots; preceding context and slot embeddings both change in that contrast. No terminal labels are needed for these controls.",
        alternative="Fit identical source-only kernel and validation hyperparameter grid on full common-position turn vs ordinary latest. Also fit stationary repeated-image turns on the same source returns and same held prefixes to test whether static appearance alone predicts intervention benefit. No second-pass computation enters selectors.",
        proxy="Use original recorded π0.5 proposal and actual demonstration actions, the exact original 864 train and 132 validation windows from 18 source instruction IDs in refiner goal_fit/source.json, disjoint episodes. Build real expert observations at the decision four ticks after issue from matching original public parquet. Label ONLY cached second-pass option's comparative imitation benefit: one-pass minus two-pass mean native absolute six-coordinate error over executable slots 4..7, plus 0.15×binary jaw disagreement. Use actual original REAL 10-step plan, fixed source correction strengths. Regress paired loss advantages with same kernel/penalties. Carry and new foundation refresh have no fictitious imitation labels. Apply frozen proxy turn/latest/history and common-time positions to the NEW physically forked events before opening any goals; identical 50% resource allocation and 25/75% sensitivity. Expert stream includes no own-action feedback and historical frame clocks differ from native clocks.",
        reporting="All-enrolled, reached, and exact common prefix; prospective stored integer decisions and scores. Terminal labels remain withheld for the joint decision lock from primary, these secondary fits and the parent end-to-end readout.",
        parent_sha256="a40e03a42c1d15a8f01e793cb19ad450fc0ad99827b672c62bc790dce5464027",
        motor_source=sha(BASE/"goal_fit/source.json"),main=sha(OUT/"protocol.json"),time_code=sha(HERE/"time_basis.py")),True)


if __name__=="__main__":register()
