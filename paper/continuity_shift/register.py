"""Register bidirectional object moves and physically checkable inclusion rules before evaluation."""
import json
from pathlib import Path
import argparse

def register(base):
    original=json.loads((base/"continuity_reference/protocol.json").read_text())
    d=dict(cases=original["cases"],source_only_inits=[6,31],fresh_init=29,variants=original["variants"],layouts=["sham","plus","minus"],
           source_axis_candidates=["x","y","x+y","x-y"],sizes_mm=[55,42],
           physical_checks="Both directions must preserve source support height within 8 mm and directed settled XY within 8 mm and all other free objects within 6 mm of sham; subject attitude within 15 degrees and reset goal flags unchanged. Pick first passing pair in fixed order (55 mm first, then 42), required at both held-aside source calibration starts. If no pair passes, exclude that instruction before test. At fresh initialization 29 use its locked direction and retain every physical result regardless of feasibility; show a secondary feasible-only denominator. All comparisons use 14 additional identical zero controls on all arms including sham to allow settling; world commands act within the same starting scene. No policy sees layout/direction, hidden object pose, masks, predicates or feasibility.",
           estimate="Compare RGB-shifted vs zero-shift and pure reference replay, on chamber-matched physical starts; ordinary ACT control also included. Pre-register both signs to prevent selecting one direction post hoc. Report sham and shifted solve/lift totals and report separately for four held-out reference-conditioned instructions vs five familiar.")
    r=base/"continuity_shift";r.mkdir(exist_ok=True);(r/"protocol.json").write_text(json.dumps(d,indent=2)+"\n")

if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("archive",type=Path);register(p.parse_args().archive)
