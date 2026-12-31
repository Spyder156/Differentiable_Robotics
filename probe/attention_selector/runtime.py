"""Small NumPy runtime for a frozen native-return selector. No target outcomes are needed."""
from pathlib import Path
import numpy as np

if __package__:
    from .features import ReturnModel
else:
    from features import ReturnModel

OPTIONS = ("extra_pass", "refresh")
ALIASES = {"direct": "latest", "geometry": "turn"}


def pack(model):
    payload = {"dual": model.dual, "mean": model.ymean, "blocks": len(model.bank)}
    for i, (center, scale, bank) in enumerate(zip(model.centers, model.scales, model.bank)):
        payload.update({f"center{i}": center, f"scale{i}": scale, f"bank{i}": bank})
    return payload


def unpack(weights, method, option):
    p = method + "__" + option + "__"
    n = int(weights[p+"blocks"])
    fitted = ReturnModel(method, 0)
    fitted.bank = [weights[p+f"bank{i}"] for i in range(n)]
    fitted.centers = [weights[p+f"center{i}"] for i in range(n)]
    fitted.scales = [weights[p+f"scale{i}"] for i in range(n)]
    fitted.dual = weights[p+"dual"]; fitted.ymean = float(weights[p+"mean"])
    return fitted


class Selector:
    def __init__(self, weights, method):
        self.method = ALIASES.get(method, method)
        with np.load(Path(weights), allow_pickle=False) as z:
            self.heads = {arm: unpack(z, self.method, arm) for arm in OPTIONS}
            self.prices = {arm: float(z[self.method+"__"+arm+"__price25"]) for arm in OPTIONS}

    def batch(self, observed):
        return {arm: model.predict(observed) for arm, model in self.heads.items()}

    def score(self, z_obs, h, robot, held, tick, age):
        observed = dict(z_obs=z_obs, h=h, robot=robot, plan=held, tick=tick, age=age)
        output = self.batch({k: np.asarray(v)[None] for k, v in observed.items()})
        return {arm: float(scores[0]) for arm, scores in output.items()}
