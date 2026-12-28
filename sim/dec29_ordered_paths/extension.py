from pathlib import Path
import json,sys
from protocol import save,sha
EXTRA=['geometry_swapped_area','geometry_zero_area','geometry_impulse','direct_impulse']
def register(root):
    out=dict(parent=sha(root/'protocol.json'),arms=EXTRA,
        interventions='Opposite goal replaces only the 2 × 2016 signed-area coordinates, preserving the original reference for every local glimpse and actual live measured input; zero-area retains identical original glimpses and replaces both areas by their source mean. The learned 64D visual manifold uses all 2016 distinct channel pairs. Ordinary camera-native goal prompts never contain target poses. Both arms under the separate motor perturbation receive +0.48 world X normalized command for ticks 17,18,19 plus −0.22 Y; the post-clipping applied commands are fed back as last command. The environment continues without resets. The donor comparison reruns the physical opposite-cue policy under exact own-start replay; cue-swap consistency must equal its native opposite reference. Continuous paths, no two-coordinate curvature gate.',
        physical_pair='Same task/start, equal 64 ticks and sensor queries for both clean and perturbed policies; assess induced error at tick20 and recovery toward the reference by ticks 28,36,48,64, including whether whole-route success survives. Disturbance is predeclared on all 32 reserved starts for both direct and geometry controllers.',
        control_capacity='Three 64-dimensional source PCA actor interfaces share the same 4032D global-route descriptor size (ordered direct sequence values vs all upper-triangle area features for two intervals) and local visual/proprio/action context. Fixed waypoint reader uses the same direct architecture with the pictured path interpolated from the four common temporal quarters. Full source sensor was 1260D regional camera change. An auxiliary source-trained estimate of accumulated executed translations can aid all readers identically. Overall action losses use every tick. Select regularization/update strength on source validation, never on the reserved native test.')
    path=root/'interventions.json'
    if path.exists():assert json.loads(path.read_text())==out
    else:save(path,out)
if __name__=='__main__':register(Path(sys.argv[1]))
