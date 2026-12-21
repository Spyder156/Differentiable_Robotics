"""Chunking a smooth motion surface at its interesting turns (v2).

Idea (Raghav): a motion is a stretch where the surface keeps flowing the same way; a boundary is where the flow changes,
e.g. "reaching the mug finished, gripping its handle started". No corners are needed, no fixed length, no fixed count.

velocity-change profile at scale w (frames):
    D-(t) = h_t - h_{t-w}      net displacement over the w frames BEFORE t
    D+(t) = h_{t+w} - h_t      net displacement over the w frames AFTER t
    r_w(t) = |D+ - D-| / (|D+| + |D-| + eps)
    r = 0: the motion continues unchanged (same direction, same pace); 0.71: a 90-degree turn at equal pace;
    1: a stop, a start or a reversal.  Scale-free (any units of h), measured over w frames so per-frame jitter averages out.
    Several scales are averaged (W): a real turn shows at every scale, jitter only at the smallest.
interesting turn = a local maximum of r that stands out from its surroundings by at least `prominence`
    (the surface may curl gently everywhere; a boundary is where the change is CONCENTRATED in time), at least `distance`
    frames from the next one. A uniformly curving arc has a flat profile and gives no cut.
chunk boundaries = those peaks. Returns cut positions in frames [0, c1, ..., T].
"""
import numpy as np
from scipy.signal import find_peaks

def velocity_change(h, W=(3, 5, 8), eps_rel=0.1):
    h = np.asarray(h, dtype=np.float64); T = len(h); step = np.median(np.linalg.norm(np.diff(h, axis=0), axis=1)) + 1e-12; R = []
    for w in W:
        w = int(min(w, max(1, (T - 1) // 2))); r = np.zeros(T); t = np.arange(w, T - w)
        if len(t) == 0: R.append(r); continue
        Dm = h[t] - h[t - w]; Dp = h[t + w] - h[t]
        r[t] = np.linalg.norm(Dp - Dm, axis=1) / (np.linalg.norm(Dp, axis=1) + np.linalg.norm(Dm, axis=1) + eps_rel * w * step)
        r[:w] = r[w]; r[T - w:] = r[T - w - 1]; R.append(r)
    return np.mean(R, axis=0)

def chunk_turns(h, prominence=0.2, distance=5, W=(3, 5, 8), return_profile=False):
    r = velocity_change(h, W); T = len(h)
    peaks, props = find_peaks(r, prominence=prominence, distance=distance)
    cuts = [0] + [int(p) for p in peaks if 0 < p < T] + [T]
    return (cuts, r, props) if return_profile else cuts

chunk = chunk_turns

if __name__ == "__main__":   # known-answer tests
    rng = np.random.default_rng(0)
    def synth(bend=3, noise=0.0, dims=5, lens=(18, 10, 19)):
        dirs = [np.eye(dims)[k] for k in range(3)]; steps = []
        for k in range(3):
            for _ in range(lens[k]): steps.append(dirs[k].copy())
        J = [lens[0], lens[0] + lens[1]]
        for k, j in enumerate(J):
            for i in range(bend):
                s = j - bend // 2 + i; t = (i + 1) / (bend + 1); ang = t * np.pi / 2; steps[s] = np.cos(ang) * dirs[k] + np.sin(ang) * dirs[k + 1]
        h = np.zeros((len(steps) + 1, dims))
        for s, d in enumerate(steps): h[s + 1] = h[s] + 0.2 * d
        return h + noise * rng.standard_normal(h.shape)
    ok = True
    print("A. three straight motions (18/10/19 steps) with gradual bends, noisy positions: expect cuts near 18 and 28")
    for noise in [0.0, 0.02, 0.05, 0.1]:
        for bend in [0, 3, 6]:
            cuts = chunk_turns(synth(bend, noise)); inner = cuts[1:-1]
            good = len(inner) == 2 and abs(inner[0] - 18) <= 3 and abs(inner[1] - 28) <= 3; ok &= good
            print(f"  noise {noise:.2f} bend {bend}: cuts {cuts}  {'OK' if good else '--'}")
    print("B. uniform 90-degree arc over 40 steps (no concentrated turn): expect NO cut")
    ang = np.linspace(0, np.pi / 2, 41); arc = np.stack([np.cos(ang), np.sin(ang)], 1) * 2.0
    cuts = chunk_turns(arc); good = len(cuts) == 2; ok &= good; print(f"  cuts {cuts}  {'OK' if good else '--'}")
    cuts = chunk_turns(arc + 0.02 * rng.standard_normal(arc.shape)); good = len(cuts) == 2; ok &= good; print(f"  noisy arc cuts {cuts}  {'OK' if good else '--'}")
    print("C. stop and go: 20 steps, 8-frame pause, 20 steps same direction: expect cuts at the pause (20 and ~28)")
    sg = np.r_[np.arange(21) * 0.2, np.full(8, 4.0), 4.0 + np.arange(1, 21) * 0.2][:, None] * np.ones((1, 3))
    cuts = chunk_turns(sg + 0.01 * rng.standard_normal(sg.shape)); inner = cuts[1:-1]
    good = 1 <= len(inner) <= 2 and min(abs(c - 20) for c in inner) <= 3; ok &= good; print(f"  cuts {cuts}  {'OK' if good else '--'}")
    print("D. speed change without turn: 20 steps at pace 0.2 then 20 steps at pace 0.6, same direction")
    sc = np.r_[np.arange(21) * 0.2, 4.0 + np.arange(1, 21) * 0.6][:, None] * np.ones((1, 3)); cuts = chunk_turns(sc); print(f"  cuts {cuts}  (r at the change = 0.5: a pace change counts as a mild boundary; cut only if prominent)")
    print("ALL PASS" if ok else "CHECK")
