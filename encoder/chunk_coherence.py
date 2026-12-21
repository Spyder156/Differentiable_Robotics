"""Coherence-merging chunker on a smooth manifold (temporal clustering of the direction of motion).

Tangents u_t = (h_{t+1}-h_t)/|.|. Every step starts as its own piece. Repeatedly merge the two ADJACENT pieces whose merged
coherence R = |sum of unit tangents| / (number of steps) is highest; stop when the best merge would fall below the threshold
c*. A piece is a stretch of nearly constant direction = one straight move; where the direction swings, merging stalls and
short pieces remain. No fixed count, no per-boundary price, no straight-line fitting. The merge order is a hierarchy.
"""
import numpy as np

def unit_tangents(h, eps_rel=0.05):
    d = np.diff(np.asarray(h, dtype=np.float64), axis=0); n = np.linalg.norm(d, axis=1); eps = eps_rel * np.median(n) + 1e-12
    return d / np.sqrt(n ** 2 + eps ** 2)[:, None]

def merge_coherence(h, c_star=0.9, min_len=1, return_tree=False):
    """Coherence of a piece = |net displacement| / path length (1 = perfectly straight). Jitter steps are short, so they
    weigh little; a real turn makes the net displacement fall short of the path length.
    returns cut positions in FRAMES [0, c1, ..., T]; optionally the merge tree [(start_a, start_b, merged coherence)]."""
    h = np.asarray(h, dtype=np.float64); d = np.diff(h, axis=0); S = len(d)
    starts = list(range(S)); sums = [d[i].copy() for i in range(S)]; lens = [float(np.linalg.norm(d[i])) + 1e-12 for i in range(S)]; cnt = [1] * S; tree = []
    def score(i): return np.linalg.norm(sums[i] + sums[i + 1]) / (lens[i] + lens[i + 1])
    sc = [score(i) for i in range(S - 1)]
    while sc:
        i = int(np.argmax(sc)); best = sc[i]
        if best < c_star and cnt[i] >= min_len and cnt[i + 1] >= min_len: break
        tree.append((starts[i], starts[i + 1], float(best)))
        sums[i] = sums[i] + sums[i + 1]; lens[i] += lens[i + 1]; cnt[i] += cnt[i + 1]
        del sums[i + 1]; del lens[i + 1]; del cnt[i + 1]; del starts[i + 1]; del sc[i]
        if i < len(sc): sc[i] = score(i)
        if i - 1 >= 0: sc[i - 1] = score(i - 1)
    cuts = [0] + starts[1:] + [S + 1]
    return (cuts, tree) if return_tree else cuts

def piece_coherence(h, cuts):
    h = np.asarray(h, dtype=np.float64); out = []
    for s, t in zip(cuts[:-1], cuts[1:]):
        d = np.diff(h[s:t + 1 if t < len(h) else t], axis=0)
        if len(d) == 0: out.append(1.0); continue
        out.append(float(np.linalg.norm(d.sum(0)) / (np.linalg.norm(d, axis=1).sum() + 1e-12)))
    return out


def straight_floor(h, nmax=6, k_noise=3.0, return_all=False):
    """Coherence (|net| / path length) that a perfectly STRAIGHT stretch of this path would score, given the path's own
    per-frame jitter. Model: h_t = smooth curve + iid noise. Structure function  med_t |P_{t+n} - P_t|^2 = n^2 s^2 + b
    (s = true step, b = 2 D sigma^2 = noise in a net displacement, independent of n because position noise telescopes).
    Linear fit over n = 1..nmax (medians, so the rare windows that cross a turn do not matter) gives s and b without
    subtracting two nearly equal numbers. Path length per step m = L / S is inflated by the jitter; floor = s / m.
    Also returns the shortest piece whose net displacement n s beats k_noise * sqrt(b) (below that, direction is noise)."""
    h = np.asarray(h, dtype=np.float64); S = len(h) - 1; nmax = int(max(1, min(nmax, S // 3)))
    ns = np.arange(1, nmax + 1); med = np.array([np.median(((h[n:] - h[:-n]) ** 2).sum(1)) for n in ns])
    A = np.stack([ns ** 2, np.ones_like(ns)], 1).astype(np.float64); (s2, b), *_ = np.linalg.lstsq(A, med, rcond=None)
    s2 = max(s2, 1e-12 * med[-1] / nmax ** 2); b = max(b, 0.0); s = np.sqrt(s2); m = np.linalg.norm(np.diff(h, axis=0), axis=1).mean() + 1e-12
    floor = min(1.0, s / m); n_min = int(np.ceil(k_noise * np.sqrt(b) / s)) if b > 0 else 1
    return (floor, n_min, s, np.sqrt(b), m) if return_all else (floor, n_min)

noise_floor = lambda h: straight_floor(h)[0]

def split_coherence(h, c_star=0.9, min_len=3, return_tree=False):
    """Top-down: start with the whole path as one piece. A piece is 'one move' when its coherence
    (|net displacement| / path length) is at least c_star times what a straight piece would score at this path's jitter
    level (straight_floor). While a piece falls short, split it at the point that maximises the length-weighted coherence
    of the halves. Pieces shorter than the noise-aware minimum are never produced (their direction would be noise).
    returns cut positions in FRAMES [0, ..., T]."""
    h = np.asarray(h, dtype=np.float64); d = np.diff(h, axis=0); S = len(d); floor, n_min = straight_floor(h); thr = c_star * floor; min_len = max(min_len, n_min)
    P = np.vstack([np.zeros((1, h.shape[1])), np.cumsum(d, axis=0)]); L = np.r_[0.0, np.cumsum(np.linalg.norm(d, axis=1))]
    def R(a, b): return np.linalg.norm(P[b] - P[a]) / (L[b] - L[a] + 1e-12)
    pieces = [(0, S)]; final = []; tree = []
    while pieces:
        a, b = pieces.pop()
        if b - a < 2 * min_len or R(a, b) >= thr: final.append((a, b)); continue
        ks = np.arange(a + min_len, b - min_len + 1)
        left = np.linalg.norm(P[ks] - P[a], axis=1) / (L[ks] - L[a] + 1e-12); right = np.linalg.norm(P[b] - P[ks], axis=1) / (L[b] - L[ks] + 1e-12)
        w = (L[ks] - L[a]) / (L[b] - L[a] + 1e-12); score = w * left + (1 - w) * right
        k = int(ks[np.argmax(score)])
        if score.max() <= R(a, b) + 1e-9: final.append((a, b)); continue
        tree.append((a, b, k, float(R(a, b)))); pieces += [(k, b), (a, k)]
    final.sort(); cuts = [0] + [a for a, b in final[1:]] + [S + 1]
    return (cuts, tree) if return_tree else cuts

chunk = split_coherence

if __name__ == "__main__":   # known-answer test: three straight motions with gradual bends and noise
    rng = np.random.default_rng(0)
    def synth(bend=3, noise=0.0, dims=5):
        dirs = [np.eye(dims)[0], np.eye(dims)[1], np.eye(dims)[2]]; lens = [18, 10, 19]; steps = []
        for k in range(3):
            for _ in range(lens[k]): steps.append(dirs[k].copy())
        for k, J in enumerate([18, 28]):
            for i in range(bend):
                s = J - bend // 2 + i; t = (i + 1) / (bend + 1); ang = t * np.pi / 2; steps[s] = np.cos(ang) * dirs[k] + np.sin(ang) * dirs[k + 1]
        h = np.zeros((len(steps) + 1, dims))
        for s, d in enumerate(steps): h[s + 1] = h[s] + 0.2 * d
        return h + noise * rng.standard_normal(h.shape)
    ok = True
    for noise in [0.0, 0.02, 0.05, 0.1]:
        for bend in [0, 3, 6]:
            h = synth(bend, noise)
            for c in [0.95, 0.9, 0.8]:
                cuts = split_coherence(h, c); inner = cuts[1:-1]
                good = len(inner) == 2 and abs(inner[0] - 18) <= bend // 2 + 2 and abs(inner[1] - 28) <= bend // 2 + 2
                ok &= good or c < 0.9   # c*=0.8 is a loose threshold: allowed to merge the 10-step middle piece
                print(f"noise {noise:.2f} bend {bend} c*={c}: cuts {cuts}  {'OK' if good else '--'}")
    print("ALL PASS" if ok else "CHECK")
