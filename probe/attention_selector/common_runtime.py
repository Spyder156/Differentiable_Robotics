"""Charge the same three causal view windows to both live shared-coordinate controls."""
import numpy as np
from runtime import Selector,unpack
from time_basis import aligned

class RollingSelector:
    def __init__(self,normal_weights,common_weights,kind):
        if kind not in ("common_turn","paid_latest"):raise ValueError(kind)
        self.kind=kind
        if kind=="paid_latest":
            self.direct=Selector(normal_weights,"latest")
            self.prices=self.direct.prices
        else:
            opts=("extra_pass","refresh")
            with np.load(common_weights,allow_pickle=False) as w:
                self.heads={o:unpack(w,"common_turn",o) for o in opts}
                self.prices={o:float(w["common_turn__"+o+"__price25"]) for o in opts}
            for model in self.heads.values():model.method="turn"

    def score5(self,refiner,rgb5,z_obs,h,robot,held,tick,age):
        points,_=aligned(refiner,rgb5)
        if np.max(abs(points[-1]-z_obs[-1]))>3e-4:raise ValueError("Mismatched latest native camera vector")
        if self.kind=="paid_latest":return self.direct.score(z_obs,h,robot,held,tick,age)
        x={k:np.asarray(v)[None] for k,v in dict(z_obs=points,h=h,robot=robot,plan=held,tick=tick,age=age).items()}
        return {option:float(model.predict(x)[0]) for option,model in self.heads.items()}
