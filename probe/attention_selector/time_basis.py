"""Place every measurement in the same final query position; inspect static position artifacts."""
import numpy as np
import torch
from features import path_change


@torch.inference_mode()
def aligned(refiner, rgb5):
    """One episode/one instruction; reuse the exact goal-conditional visual encoder."""
    device=refiner.rm.device
    images=torch.as_tensor(rgb5,device=device)
    if tuple(images.shape)!=(5,2,64,64,3):raise ValueError("Expected five chronological stereo pairs")
    windows=torch.stack([images[j:j+3] for j in (0,1,2)])
    raw=refiner.observe(windows)[1].cpu().numpy()
    return raw[:,-1],raw


@torch.inference_mode()
def artifacts(refiner, rgb5, expected=None):
    common,windows=aligned(refiner,rgb5)
    repeated=np.broadcast_to(rgb5[-1],(5,*rgb5.shape[1:])).copy()
    null_common,stationary=aligned(refiner,repeated)
    null=stationary[-1]
    if expected is not None:
        error=np.max(np.abs(windows[-1]-expected));assert error<3e-4, error
    else:error=0.
    assert np.allclose(null_common,null_common[0],rtol=2e-5,atol=2e-5)
    # The actual adjacent pair at times 1,2 appears at slots 1,2 in window0 and
    # slots 0,1 in window1. Earlier context as well as positional coordinates change.
    earlier=windows[0,2]-windows[0,1];later=windows[1,1]-windows[1,0]
    norm=np.linalg.norm(earlier)*np.linalg.norm(later)
    cosine=float(np.dot(earlier,later)/norm) if norm>1e-12 else float('nan')
    return dict(common=common,static=null,relative=windows[-1],
                latest_parity=float(error),common_static_max=float(np.max(abs(null_common-null_common[0]))),
                same_chord_shift_cos=cosine,common_static_bend=float(np.linalg.norm(path_change(null_common))))


def summary(info):
    def describe(v):
        values=np.asarray(v,float);values=values[np.isfinite(values)]
        if not len(values):return {"n":0}
        return dict(n=len(values),min=float(values.min()),q25=float(np.quantile(values,.25)),
                    median=float(np.median(values)),q75=float(np.quantile(values,.75)),max=float(values.max()))
    actual=path_change(info["relative"]);null=path_change(info["static"]);common=path_change(info["common"])
    def cos(a,b):
        n=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
        return np.divide(np.sum(a*b,axis=1),n,out=np.full(len(a),np.nan),where=n>1e-10)
    return dict(relative_bend=describe(np.linalg.norm(actual,axis=1)),
        common_bend=describe(np.linalg.norm(common,axis=1)),
        repeated_same_image_relative_bend=describe(np.linalg.norm(null,axis=1)),
        repeated_same_image_common_bend=describe(info["common_static_bend"]),
        actual_vs_repeated_relative_turn_cosine=describe(cos(actual,null)),
        slot_relative_vs_common_turn_cosine=describe(cos(actual,common)),
        identical_pair_shifted_slot_chord_cosine=describe(info["same_chord_shift_cos"]),
        latest_original_parity=describe(info["latest_parity"]),repeated_common_max_difference=describe(info["common_static_max"]))
