"""Differentiate the cost of two equal-budget ordered ACT schedules on demonstrations."""
import hashlib
import math
import time
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import torch
from torch.nn import functional as F

from engine import load, read
from fit import R, Bank, dump, optim, sha, weights
from model import D, K, SIZE, feasible


STUDY = R / "action_credit"
ARMS = ("fixed_return", "geometry_detached", "geometry_joint")
UPDATES = 2000
CALIBRATION = 16
BATCH = 8


def base_arm(arm):
    return "native_return" if arm == "fixed_return" else "geometry_return"


def decode(job):
    data, lo, hi = job
    image = cv2.imdecode(data[lo:hi], cv2.IMREAD_COLOR)
    assert image.shape == (SIZE, SIZE, 3)
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


class PairedWindows:
    def __init__(self, bank, expected_episodes=800):
        self.bank = bank
        self.episodes = sorted(bank.parts["train"])
        assert len(self.episodes) == expected_episodes
        self.eligible = [e for e in self.episodes if len(bank.rows[e][2]) >= 20]
        assert self.eligible

    def sample(self, step):
        rng = np.random.default_rng(923072 + step)
        images, robot, goals, targets, pads, positions, ids = [], [], [], [], [], [], []
        for _ in range(BATCH):
            eid = int(rng.choice(self.eligible))
            task, q, actions, index, data = self.bank.rows[eid]
            start = int(rng.integers(len(actions) - 20 + 1))
            alternative = int(rng.choice(np.r_[1:10, 11:20]))
            early, late = sorted((10, alternative))
            phase = int(rng.integers(5)) * 10
            # At 'start' the previous conventional openings occurred every ten ticks.
            left = 5 - phase // 10
            yes, no = feasible(phase + early, early, left)
            assert yes > 0 and no > 0
            hist = np.maximum(start + np.array([0, early, late])[:, None] + np.arange(-4, 1), 0)
            for tick in hist.flat:
                for camera in (0, 1):
                    i = 2 * int(tick) + camera
                    images.append((data, index[i], index[i + 1]))
            future = start + np.arange(K)
            robot.append(q[hist])
            goals.append(task)
            targets.append(actions[np.minimum(future, len(actions) - 1)])
            pads.append(future >= len(actions))
            positions.append((early, late, left, math.log(yes / no)))
            ids.append((eid, start, early, late, phase))
        rgb = np.stack(list(self.bank.pool.map(decode, images))).reshape(BATCH, 3, 5, 2, SIZE, SIZE, 3)
        x = [torch.from_numpy(np.asarray(v)).cuda() for v in (rgb, robot, goals, targets, pads, positions)]
        x[2] = F.one_hot(x[2], D).float()
        return x, np.array(ids, dtype="<i4")


def executed_path(old, refreshed, opening):
    size = len(opening)
    tick = torch.arange(20, device=old.device).expand(size, 20)
    lookup = (tick - opening[:, None]).clamp(min=0)
    suffix = refreshed.gather(1, lookup[..., None].expand(-1, -1, 7))
    return torch.where((tick >= opening[:, None])[..., None], suffix, old[:, :20])


def policy_paths(m, rgb, proprio, goal):
    batch = len(goal)
    frames = 5 if m.geometric else 1
    selected = rgb[:, :, -frames:].reshape(batch * 3, frames, 2, SIZE, SIZE, 3)
    q = ((proprio[:, :, -frames:] - m.qm) / m.qs).reshape(batch * 3, frames, 8)
    g = goal[:, None].expand(-1, 3, -1).reshape(batch * 3, D)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        features = m.encode(selected)
        body = m.body(features, q, g)
    route = m.states(body, route=True) if m.geometric else None
    motor = m.states(body, route=False) if m.geometric else None
    z = m.mean(body, route)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        predictions = m.plan(features[:, -1], q[:, -1], g, motor, z).clamp(-1, 1)
    return predictions.reshape(batch, 3, K, 7), route.reshape(batch, 3, 3, D) if route is not None else None


def update(m, optimizer, arm, data, step):
    rgb, q, g, target, pad, pos = data
    frames = 5 if m.geometric else 1
    torch.manual_seed(575011 + step)
    optimizer.zero_grad(set_to_none=True)
    m.train()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        native, _ = m.imitate(rgb[:, 0, -frames:], q[:, 0, -frames:], g, target, pad)
    native.backward()
    m.eval()
    predictions, route = policy_paths(m, rgb, q, g)
    old, refresh_early, refresh_late = predictions.unbind(1)
    early, late = pos[:, 0].long(), pos[:, 1].long()
    ea = ((executed_path(old, refresh_early, early) - target[:, :20]) / m.astd).abs().mean((1, 2))
    eb = ((executed_path(old, refresh_late, late) - target[:, :20]) / m.astd).abs().mean((1, 2))
    if m.geometric:
        due = old[torch.arange(len(early), device=early.device), early].detach().clone()
        due[:, -1] = torch.where(due[:, -1] > 0, 1., -1.)
        logit = m.clock(route[:, 1], due, early.float(), pos[:, 2].float()) + pos[:, 3].float()
        prob = logit.sigmoid()
    else:
        prob = (early == 10).float()
    used = prob.detach() if arm == "geometry_detached" else prob
    dense = (used * ea + (1 - used) * eb).mean()
    dense.backward()
    ref_grad = m.ref[-1].weight.grad
    ref_norm = 0. if ref_grad is None else float(ref_grad.norm())
    if arm != "geometry_joint":
        assert ref_norm == 0.
    elif step == 1:
        assert ref_norm > 0.
    first = None
    if step == 1:
        digest = hashlib.sha256()
        for tensor in (predictions, ea, eb, prob, native.reshape(1), dense.reshape(1)):
            digest.update(tensor.detach().cpu().float().contiguous().numpy().tobytes())
        first = digest.hexdigest()
    norm = torch.nn.utils.clip_grad_norm_(m.parameters(), 10.)
    assert torch.isfinite(norm)
    optimizer.step()
    return dict(native=float(native.detach()), ordered=float(dense.detach()), p=float(prob.detach().mean()),
                candidate_error_gap=float((ea - eb).abs().detach().mean()), clock_grad=ref_norm,
                first_forward=first)


def fit(bank, arm, end):
    family = base_arm(arm)
    folder = STUDY / "fit" / arm
    folder.mkdir(parents=True, exist_ok=True)
    cursor = R / "cursors/action_credit" / (arm + ".pt")
    cursor.parent.mkdir(parents=True, exist_ok=True)
    parent = R / "models" / f"{family}_40000.pt"
    sealed = read(parent.with_suffix(".json"))
    if sha(parent) != sealed["sha256"]:
        raise ValueError("Training parent failed its original receipt")
    model = load(parent)
    optimizer = optim(model)
    if cursor.exists():
        ck = torch.load(cursor, map_location="cpu", weights_only=False)
        model.load_state_dict(ck["state"])
        optimizer.load_state_dict(ck["optimizer"])
        step0, device, elapsed, chain, first = (ck[k] for k in ("step", "device", "elapsed", "chain", "first"))
        if not (folder / f"step_{step0}.json").exists():
            dump(folder / f"step_{step0}.json", ck["receipt"])
    else:
        ck = torch.load(R / "cursors" / (family + ".pt"), map_location="cpu", weights_only=False)
        assert ck["step"] == 40000 and ck["h"].hex() == sealed["source_draw_sha"]
        optimizer.load_state_dict(ck["opt"])
        step0, device, elapsed, chain, first = 0, 0., 0., bytes(32), None
    del ck
    if step0 >= end:
        if end != UPDATES or (STUDY / "models" / (arm + "_bc.json")).exists():
            return read(folder / f"step_{end}.json")
        # Repair a final snapshot if interruption occurred just after its cursor commit.
        receipt = read(folder / f"step_{end}.json")
    sampler = PairedWindows(bank)
    recent = []
    clock = time.monotonic()
    with ThreadPoolExecutor(1) as loader:
        pending = loader.submit(sampler.sample, step0 + 1) if step0 < end else None
        for step in range(step0 + 1, end + 1):
            if (R / "drain").exists():
                raise SystemExit("Scoped worker drain")
            x, indices = pending.result()
            if step < end:
                pending = loader.submit(sampler.sample, step + 1)
            chain = hashlib.sha256(chain + indices.tobytes()).digest()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record()
            rec = update(model, optimizer, arm, x, step)
            b.record()
            b.synchronize()
            device += a.elapsed_time(b) / 1000
            if step == 1:
                first = rec
            recent = (recent + [rec])[-16:]
            if step % 200 == 0 or step == end:
                duration = time.monotonic() - clock
                elapsed += duration
                receipt = dict(arm=arm, parent=sealed["sha256"], step=step, source_draw_sha=chain.hex(),
                               data_episodes=len(sampler.eligible), wall_seconds=elapsed, device_seconds=device,
                               first=first, recent={k:float(np.mean([r[k] for r in recent]))
                                                   for k in ("native","ordered","p","candidate_error_gap","clock_grad")})
                weights(cursor, dict(state=model.state_dict(), optimizer=optimizer.state_dict(), step=step,
                                     device=device, elapsed=elapsed, chain=chain, first=first, receipt=receipt))
                dump(folder / f"step_{step}.json", receipt)
                print(arm, step, receipt["recent"], "wall seconds", round(elapsed, 1), flush=True)
                clock = time.monotonic()
    if end == UPDATES:
        path = STUDY / "models" / (arm + "_bc.pt")
        path.parent.mkdir(parents=True, exist_ok=True)
        weights(path, dict(arm=family, state={k:v.cpu() for k,v in model.state_dict().items()}, step=42000, seed=11))
        dump(path.with_suffix(".json"), dict(sha256=sha(path), **receipt))
    return receipt
