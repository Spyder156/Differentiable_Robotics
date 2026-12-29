"""Register a mask-free, action-conditioned visual registration study."""
import hashlib
import json
import sys
from pathlib import Path

def main(parent,dest):
    spec=json.loads(parent.read_text())
    examples={r["task_name"]:r for r in spec["rows"] if r["mode"]=="nominal"}
    sets={"train":(0,4,7,10,13,15,18,19,20,23),"test":(26,43)}
    result={}
    for part,layouts in sets.items():
        rows=[]
        for name,template in sorted(examples.items()):
            if part=="train" and template["heldout"]:continue
            for layout in layouts:
                seed=int(hashlib.sha256(f"learned-registration/{name}/{layout}".encode()).hexdigest()[:8],16)
                modes=("nominal","offset_near","offset_far") if part=="train" else ("nominal","offset_near","offset_far","slip","slick")
                for mode in modes:
                    rows.append(dict(template,id=f"{name}_i{layout:02d}_{mode}",init=layout,mode=mode,seed=seed,cohort=part))
        result[part]=rows
    assert len(result["train"])==180 and len(result["test"])==90
    result.update(source_tasks=sorted({r["task_name"] for r in result["train"]}),
        arms=["zero","gaussian","imitation","return_weighted","annotated"],
        design="The supplied skill has a known, successful same-instruction source demonstration, source grasp phase and calibrated camera. Replace its annotated source object mask by spatial attention conditioned on the hand pose of the source action at grasp. The three unmasked visual rules read only the source photograph, source hand pose at that phase, calibration and the current exterior photograph eight commands into recovery. Source demonstration acquisition and motor phases remain supplied for every rule. The hand path is still continuously tracked in real physics. No current object pose, current or source segmentation, current grip success or task identifier reaches the learned targeting calculation.",
        labels="Six source instructions, ten layouts per instruction and three conditions. Record two terminal futures from each state: pose tracking with zero displacement, or the source-annotated visual teacher. Imitation regresses to the physical correction taken by the teacher. Return-weighted learning uses its correction when the teacher uniquely succeeded, zero displacement when the uncorrected skill uniquely succeeded, and both targets when both completed. Source double failures do not train the return-weighted reader. All other neural inputs and sampling/restarts are shared. The taper and magnitude limit on the physical correction match the existing skill.",
        geometry="Cost volume over candidate image translations. Source tokens span a 7-by-7 grid centered on the projected demonstrated hand at the supplied source grasp tick. Source appearance and relative location determine attention to token-wise RGB/edge patch costs. Pixel shifts are mapped onto the horizontal calibrated grasp-height plane; the emitted value is a physical XYZ displacement. This test uses planar corrections because the source skill's translation degree of freedom is planar.",
        split="Study designed after all results of the aligned-vs-unaligned diagnostic were known. All evaluation layouts are new to this fit and that diagnostic. Three task identities were excluded from fitting but still provide the example demonstration when queried. Single registered architecture, three seeds pooled in each learned rule. Fixed Gaussian attention uses the identical unmasked cost volume.")
    dest.mkdir(parents=True,exist_ok=True)
    (dest/"protocol.json").write_text(json.dumps(result,indent=2)+"\n")

if __name__=="__main__":main(Path(sys.argv[1]),Path(sys.argv[2]))
