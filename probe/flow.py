"""Latent Flow Tokeniser: steps 3-8 of METHOD_v0 as plain numpy, plus known-answer tests.

Conventions (all arrays float64 unless noted):
  h      : (T, D)   per-frame latent, frames t = 0..T-1 (paper: 1..T)
  delta  : (T-1, D) delta[s] = h[s+1] - h[s]            step s between frame s and s+1
  P      : (d, D)   metric; w[s] = P @ delta[s]          (None -> identity)
  theta  : (T-1,)   turning angle in radians at the boundary into step s: angle(u[s-1], u[s]), s>=1; theta[0]=0 unused
  c      : (T-1,)   clock in [0,1]: fraction of total turning before step s begins; c[0]=0, c[S-1]=1
  B      : (M, T-1) soft ordered partition of steps; columns sum to 1
  Bf     : (M, T)   frame-level membership (average of adjacent steps)
  ell    : (M,)     durations in steps;   sum = T-1
  z      : (M, D)   displacements;        sum over j = h[T-1] - h[0]
  a      : (M, D)   anchors (membership-weighted mean of frames)
"""
import numpy as np


def soft_directions(w, eps0=0.05, eps_floor=1e-9):
    """u_s = w_s / sqrt(|w_s|^2 + eps^2), eps = eps0 * mean_s |w_s| (stop-gradient in training).
    |u_s| -> 1 for a real step, -> 0 at a pause. eps is in the units of w, so 'pause' is relative to a typical step."""
    w = np.asarray(w, dtype=np.float64)
    n = np.linalg.norm(w, axis=1)
    eps = max(eps0 * n.mean(), eps_floor)
    u = w / np.sqrt(n ** 2 + eps ** 2)[:, None]
    return u, eps


def turning_angles(u, eps_theta=1e-3):
    """theta[s] = atan2(eta, gamma), gamma = <u_{s-1}, u_s>, eta = sqrt(|u_{s-1}|^2 |u_s|^2 - gamma^2 + eps_theta^2), s >= 1.
    eps_theta is dimensionless and only bounds the gradient at exactly parallel directions; a straight run reads
    atan(eps_theta) ~ 0.06 deg. theta[s] is the turn at the boundary BETWEEN step s-1 and step s. theta[0] = 0 and is
    never used by the clock: there is no boundary before the first step."""
    u = np.asarray(u, dtype=np.float64)
    nu = np.linalg.norm(u, axis=1)
    a, b = u[:-1], u[1:]
    gamma = np.einsum("sd,sd->s", a, b)
    eta = np.sqrt(np.maximum(nu[:-1] ** 2 * nu[1:] ** 2 - gamma ** 2, 0.0) + eps_theta ** 2)
    theta = np.zeros(len(u))
    theta[1:] = np.arctan2(eta, gamma)
    return theta


def clock(theta, lam=0.0):
    """r_s = theta_s + lam for the boundaries s = 1..S-1; C_s = sum_{k<=s} r_k with C_0 = 0; c_s = C_s / C_{S-1}.
    c_s is the fraction of the clip's total turning (plus time floor) that happened before step s begins.
    Constant turning gives exactly c_s = s/(S-1). Uniform fallback if nothing turned at all."""
    th = np.asarray(theta, dtype=np.float64)
    S = len(th)
    r = np.zeros(S)
    r[1:] = th[1:] + lam
    C = np.cumsum(r)
    R = C[-1]
    if R <= 1e-12:
        return np.arange(S) / max(S - 1, 1), r, R
    return C / R, r, R


def partition(c, M, sigma):
    """B[j,s] = softmax_j( -(c_s - m_j)^2 / (2 sigma^2) ), m_j = (j+0.5)/M."""
    m = (np.arange(M) + 0.5) / M
    logits = -((c[None, :] - m[:, None]) ** 2) / (2 * sigma ** 2)
    logits -= logits.max(axis=0, keepdims=True)
    e = np.exp(logits)
    return e / e.sum(axis=0, keepdims=True), m


def frame_membership(B):
    M, S = B.shape
    Bf = np.zeros((M, S + 1))
    Bf[:, 0] = B[:, 0]
    Bf[:, -1] = B[:, -1]
    Bf[:, 1:-1] = 0.5 * (B[:, :-1] + B[:, 1:])
    return Bf


def tokens(h, delta, B):
    Bf = frame_membership(B)
    ell = B.sum(axis=1)
    z = B @ delta
    a = (Bf @ h) / Bf.sum(axis=1, keepdims=True)
    return ell, z, a, Bf


def run(h, P=None, M=3, sigma=0.08, lam=0.0, eps0=0.05):
    """Full forward pass. Returns a dict with every intermediate."""
    h = np.asarray(h, dtype=np.float64)
    delta = h[1:] - h[:-1]
    w = delta if P is None else delta @ np.asarray(P, dtype=np.float64).T
    u, eps = soft_directions(w, eps0=eps0)
    theta = turning_angles(u)
    c, r, R = clock(theta, lam)
    B, m = partition(c, M, sigma)
    ell, z, a, Bf = tokens(h, delta, B)
    return dict(h=h, delta=delta, w=w, u=u, eps=eps, theta=theta, r=r, R=R, c=c, m=m, B=B, Bf=Bf, ell=ell, z=z, a=a,
                argmax=B.argmax(axis=0))


# ----------------------------------------------------------------------------- known-answer tests
def _synthetic(bend=0, speed=(1.0, 1.0, 1.0), offset=None, pause=0, seed=0, noise_dims=0, noise=0.0):
    """reach along e1 (18 steps), grasp along e2 (10), lift along e3 (19); optional planar bends, pause, offset."""
    dirs = [np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), np.array([0, 0, 1.0])]
    lens = [18, 10, 19]
    steps = []
    for k in range(3):
        for _ in range(lens[k]):
            steps.append([dirs[k].copy(), 0.2 * speed[k]])
    if bend > 0:
        for k, J in enumerate([lens[0], lens[0] + lens[1]]):
            lo = J - bend // 2
            for i in range(bend):
                s = lo + i
                t = (i + 1) / (bend + 1)
                ang = t * np.pi / 2
                d = np.cos(ang) * dirs[k] + np.sin(ang) * dirs[k + 1]  # exact planar arc between orthogonal dirs
                steps[s] = [d, 0.2 * ((1 - t) * speed[k] + t * speed[k + 1])]
    if pause > 0:
        at = lens[0] + (bend + 1) // 2
        for _ in range(pause):
            steps.insert(at, [np.zeros(3), 0.0])
    rng = np.random.default_rng(seed)
    D = 3 + noise_dims
    h = np.zeros((len(steps) + 1, D))
    for s, (d, sp) in enumerate(steps):
        h[s + 1, :3] = h[s, :3] + sp * d
    if noise_dims:
        h[:, 3:] = noise * rng.uniform(-1, 1, size=(len(h), noise_dims))
    if offset is not None:
        h = h + np.asarray(offset)[None, :D]
    return h


def self_test(verbose=True):
    ok = True
    def check(name, cond, detail=""):
        nonlocal ok
        ok &= bool(cond)
        if verbose:
            print(f"  [{'PASS' if cond else 'FAIL'}] {name} {detail}")

    h = _synthetic()
    o = run(h, M=3, sigma=0.08)
    # 1. straight runs give ~0 turning, the two corners give pi/2
    corners = [18, 28]
    check("corner angles = 90 deg", np.allclose(o["theta"][corners], np.pi / 2, atol=1e-6),
          f"{np.degrees(o['theta'][corners])}")
    straight = np.delete(o["theta"][1:], [c - 1 for c in corners])
    check("straight angles ~ 0 (< 0.1 deg)", np.degrees(straight.max()) < 0.1,
          f"max {np.degrees(straight.max()):.3f} deg (= atan eps_theta)")
    # 2. clock plateaus: steps 0..17 near 0, 18..27 near .5, 28.. near 1
    check("clock plateaus", o["c"][:18].max() < 0.02 and abs(o["c"][20] - 0.5) < 0.02 and o["c"][30:].min() > 0.98,
          f"c[17]={o['c'][17]:.3f} c[20]={o['c'][20]:.3f} c[30]={o['c'][30]:.3f}")
    # 3. partition: argmax slots = segments
    am = o["argmax"]
    check("slot 1 owns reach, slot 2 grasp, slot 3 lift",
          (am[:18] == 0).all() and (am[18:28] == 1).all() and (am[28:] == 2).all(), f"{am}")
    # 4. conservation
    check("sum ell = T-1", abs(o["ell"].sum() - (len(h) - 1)) < 1e-9, f"{o['ell'].sum():.6f} vs {len(h)-1}")
    check("sum z = h_T - h_1", np.allclose(o["z"].sum(0), h[-1] - h[0], atol=1e-9))
    # 5. P1 context invariance
    o2 = run(_synthetic(offset=[2.0, -1.0, 1.5]), M=3, sigma=0.08)
    check("P1: offset leaves B unchanged", np.abs(o2["B"] - o["B"]).max() < 1e-12,
          f"max|dB| = {np.abs(o2['B']-o['B']).max():.1e}")
    check("P1: offset shifts anchors by the offset", np.allclose(o2["a"] - o["a"], [2.0, -1.0, 1.5]))
    # 6. P2 speed invariance of the cut (up to eps)
    o3 = run(_synthetic(speed=(1.0, 2.5, 1.0)), M=3, sigma=0.08)
    check("P2: grasp speed x2.5 leaves B unchanged (tol 1e-3)", np.abs(o3["B"] - o["B"]).max() < 1e-3,
          f"max|dB| = {np.abs(o3['B']-o['B']).max():.1e}")
    # 7. P3 additivity: total turning across junction 1 for bends 0..8 all = 90 deg
    tot = []
    for b in [0, 2, 4, 6, 8]:
        ob = run(_synthetic(bend=b), M=3)
        lo, hi = 18 - b // 2 - 1, 18 + (b + 1) // 2 + 1
        tot.append(np.degrees(ob["theta"][lo:hi + 1].sum()))
    check("P3: turning across a bend = 90 deg for bend 0..8", np.allclose(tot, 90, atol=0.5), f"{np.round(tot,2)}")
    # 8. P6 baseline containment: P=0 -> uniform clock -> equal-length chunking
    o6 = run(h, P=np.zeros((3, 3)), M=3, sigma=0.08)
    uni = np.arange(len(h) - 1) / (len(h) - 2)
    check("P6: collapsed P gives uniform clock", np.abs(o6["c"] - uni).max() < 1e-9, f"max|c-uniform| = {np.abs(o6['c']-uni).max():.1e}")
    check("P6: durations equal", np.allclose(o6["ell"], (len(h) - 1) / 3, atol=0.6), f"{np.round(o6['ell'],2)}")
    # 9. pause reads 90 deg
    o9 = run(_synthetic(pause=3), M=3)
    check("pause steps read ~90 deg", np.allclose(np.degrees(o9["theta"][19:22]), 90, atol=1.0), f"{np.round(np.degrees(o9['theta'][18:23]),1)}")
    # 10. nuisance noise without P contaminates; ideal P removes it
    hn = _synthetic(noise_dims=5, noise=0.1, seed=1)
    on = run(hn, M=3)
    Pi = np.zeros((3, 8)); Pi[0, 0] = Pi[1, 1] = Pi[2, 2] = 1
    oi = run(hn, P=Pi, M=3)
    check("noise: identity metric sees large spurious turning", np.degrees(on["theta"][1:18]).mean() > 20,
          f"mean reach-turning {np.degrees(on['theta'][1:18]).mean():.1f} deg")
    check("noise: ideal P removes it", np.degrees(oi["theta"][1:18]).mean() < 0.1,
          f"mean reach-turning {np.degrees(oi['theta'][1:18]).mean():.2f} deg")
    # 11. clock monotone, B columns sum to 1, ordering of argmax
    check("clock non-decreasing", np.all(np.diff(o["c"]) >= -1e-12))
    check("B columns sum to 1", np.allclose(o["B"].sum(0), 1))
    check("argmax non-decreasing", np.all(np.diff(o["argmax"]) >= 0))
    print("ALL PASS" if ok else "SOME FAILED")
    return ok


if __name__ == "__main__":
    self_test()
