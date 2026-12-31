"""Causal features for selecting an additional computation on a frozen actor."""
import hashlib
import numpy as np

METHODS = ("schedule", "robot_plan", "latest", "history", "turn", "bend", "planned_turn")
BUDGETS = (.25, .5, .75)
PENALTIES = (.01, .1, 1., 10.)


def path_change(path):
    """Full signed change of unit tangent. Repeated points contribute zero."""
    path = np.asarray(path, dtype=np.float64)
    incoming, outgoing = np.moveaxis(np.diff(path, axis=-2), -2, 0)
    ni = np.linalg.norm(incoming, axis=-1, keepdims=True)
    no = np.linalg.norm(outgoing, axis=-1, keepdims=True)
    valid = (ni > 1e-6) & (no > 1e-6)
    return np.where(valid, outgoing / np.maximum(no, 1e-6) - incoming / np.maximum(ni, 1e-6), 0.)


def blocks(x, method):
    # Input is a batch. Only fields produced by the baseline computation are accepted.
    tick = np.asarray(x["tick"], float).reshape(-1)
    age = np.asarray(x["age"], float).reshape(-1)
    schedule = np.column_stack([np.log1p(tick), age, age ** 2, np.sin(2 * np.pi * tick / 10), np.cos(2 * np.pi * tick / 10)])
    if method == "schedule":
        return (schedule,)
    current = np.asarray(x["robot"], float).reshape(len(tick), -1)
    plan = np.asarray(x["plan"], float).reshape(len(tick), -1)
    context = (schedule, current, plan)
    if method == "robot_plan":
        return context
    z = np.asarray(x["z_obs"], float)
    if z.ndim != 3 or z.shape[1] != 3:
        raise ValueError("Expected three chronological baseline camera features")
    if method == "latest":
        signal = z[:, -1]
    elif method == "history":
        signal = z.reshape(len(z), -1)
    elif method == "planned_turn":
        h = np.asarray(x["h"], float)
        if h.ndim != 3 or h.shape[1] != 10:
            raise ValueError("Expected ten ordered baseline plan tokens")
        signal = path_change(h[:, [0, 4, 8]])
    elif method in ("turn", "bend"):
        signal = path_change(z)
        if method == "bend":
            signal = np.linalg.norm(signal, axis=-1, keepdims=True)
    else:
        raise KeyError(method)
    return (*context, signal)


class ReturnModel:
    """Kernel ridge for paired terminal advantage, with a shared context-dependent readout."""
    def __init__(self, method, penalty):
        self.method = method
        self.penalty = float(penalty)

    def fit(self, x, advantage):
        y = np.asarray(advantage, float)
        inputs = blocks(x, self.method)
        self.centers = [a.mean(0) for a in inputs]
        self.scales = [np.maximum(a.std(0), 1e-4) for a in inputs]
        self.bank = self.normalize(inputs)
        self.ymean = y.mean()
        k = self.kernel(self.bank)
        self.dual = np.linalg.solve(k + self.penalty * np.eye(len(y)), y - self.ymean)
        return self

    def normalize(self, inputs):
        return [np.clip((v - m) / s, -8., 8.) for v, m, s in zip(inputs, self.centers, self.scales)]

    def kernel(self, rows):
        kernels = []
        for a, b in zip(rows, self.bank):
            ab = a @ b.T / a.shape[1]
            distances = np.maximum((a*a).mean(1)[:, None] + (b*b).mean(1)[None] - 2. * ab, 0.)
            kernels.append(.5 * ab + .5 * np.exp(-.5 * distances))
        if len(kernels) < 4:
            return np.mean(kernels, axis=0)
        context = np.mean(kernels[:-1], axis=0)
        sensory = kernels[-1]
        return (context + sensory + context * sensory) / 3.

    def predict(self, x):
        return self.ymean + self.kernel(self.normalize(blocks(x, self.method))) @ self.dual


def hashes(ids, salt):
    return np.asarray([int.from_bytes(hashlib.sha256((salt + "/" + str(i)).encode()).digest()[:8], "big") for i in ids], dtype=np.uint64)


def top(scores, ids, proportion, salt="precision-1"):
    """Offline matched-count allocation, with the same fixed hash tie break across methods."""
    score = np.asarray(scores, float); ids = np.asarray(ids)
    if len(score) != len(ids) or not np.isfinite(score).all():
        raise ValueError("Non-finite or unaligned predictions")
    count = int(np.floor(len(ids) * proportion + .5))
    selected = np.zeros(len(ids), dtype=bool)
    selected[np.lexsort((hashes(ids, salt), -score))[:count]] = True
    return selected


def sample(x, take):
    return {key: v[take] for key, v in x.items()}


def online_budget(scores, ids, proportion, threshold, available=None):
    """Fixed two/four-case blocks; each call knows the enrollment and only its own score.
    
    Unreachable histories are skipped when encountered. Reserved compute is forfeited if
    too few future opportunities materialize; the budget can never be exceeded.
    """
    if proportion not in BUDGETS:
        raise ValueError("Supported ledger budgets are quarters, halves and three quarters")
    ids = np.asarray(ids)
    allowed = np.ones(len(ids), bool) if available is None else np.asarray(available, bool)
    sequence = np.argsort(hashes(ids, "physical-enrollment-order-1"), kind="stable")
    chosen = np.zeros(len(ids), bool)
    for offset in range(0, len(ids), 4):
        indices = sequence[offset:offset+4]
        total_before = int(np.floor(offset * proportion + .5))
        total_after = int(np.floor((offset+len(indices)) * proportion + .5))
        credit = total_after - total_before
        for step, ix in enumerate(indices):
            if allowed[ix] and credit > 0 and (scores[ix] > threshold or credit >= len(indices) - step):
                chosen[ix] = True
                credit -= 1
    return chosen
