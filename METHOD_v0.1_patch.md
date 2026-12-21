# METHOD v0.1 patch (2026-12-19) — replaces §4, §5, §6 of METHOD_v0.md

Found by the known-answer tests in probe/flow.py. METHOD_v0.md is left untouched; apply this patch when you
have read it. Everything else in v0 stands.

## Why

1. v0 §5 wrote η = sqrt(‖w_{s−1}‖²‖w_s‖² − γ² + ε²) with ε in the units of w. The term under the root has units
   ‖w‖², so the stabiliser was not scale-free: a perfectly straight run read atan(ε/‖w‖²) ≈ 14° per step in the
   synthetic test, which made the clock mostly time-like and broke P2, P3, P6 and the noise test.
2. v0 §6 used a midpoint rule, c_s = (Σ_{k≤s} r_k − r_s/2)/R, and θ_1 := 0. The turn θ_s is a boundary event
   between step s−1 and step s, so half-counting it put a corner step in the previous movement, and θ_1 := 0
   broke exact baseline containment by one step.

## 4. Learned metric and soft direction

    w_s = P Δ_s ,          P ∈ R^{d×D},  d ≪ D
    ε   = ε_0 · stopgrad( mean_s ‖w_s‖ )                      ε_0 = 0.05
    u_s = w_s / sqrt( ‖w_s‖² + ε² )                 soft unit direction: ‖u_s‖ → 1 for a real step, → 0 at a pause

P is the only learned component of the cut. ε is in the units of w, so "pause" means small relative to a
typical step. With K heads, P_k and σ_k are per head (K PENDING).

## 5. Turning angle

For s = 2..T−1, with a = u_{s−1}, b = u_s:

    γ_s = ⟨a, b⟩
    η_s = sqrt( max(‖a‖² ‖b‖² − γ_s², 0) + ε_θ² )          ε_θ = 10⁻³, dimensionless
    θ_s = atan2( η_s , γ_s )  ∈ (0, π)

θ_s is the turn at the boundary between step s−1 and step s. θ_1 does not exist: there is no boundary before
the first step.

Properties.
(i) Scale invariance: θ_s unchanged by w_{s−1} → α w_{s−1}, w_s → β w_s (α, β > 0) whenever ‖w‖ ≫ ε.
(ii) Pause: ‖w_{s−1}‖ or ‖w_s‖ → 0 gives ‖a‖ or ‖b‖ → 0, γ → 0, η → ε_θ, θ → π/2.
(iii) Straight run: γ → ‖a‖‖b‖, η → ε_θ, θ → atan(ε_θ) ≈ 0.06°. ε_θ is not a pause threshold.
(iv) Bounded gradients everywhere because η ≥ ε_θ > 0.
(v) Additivity: for directions turning in a plane, Σθ over a bend equals its total turning angle, however many
steps it spans.

## 6. Progress clock

    r_s = θ_s + λ ,  s = 2..T−1                     λ ≥ 0 (PENDING; 0 = pure turning)
    C_s = Σ_{k=2}^{s} r_k ,   C_1 = 0
    c_s = C_s / C_{T−1}  ∈ [0, 1]

c_s is the fraction of the clip's total turning (plus time floor) that happened before step s begins. A corner
step therefore already belongs to the new movement. c is non-decreasing because every r_s ≥ 0. With constant
turning (P6, P → 0) it is exactly uniform: c_s = (s−1)/(T−2). If C_{T−1} = 0 the clock falls back to uniform.

## Test record (probe/flow.py, 2026-12-19)

corner angles 90.00°; straight run 0.057°; clock plateaus 0.000 / 0.500 / 1.000; slots = movements; Σℓ = T−1;
Σz = h_T − h_1; P1 max|ΔB| = 0; P2 (grasp speed ×2.5) max|ΔB| = 4.8e-6; P3 turning across a bend spread over
0/2/4/6/8 steps = 90.1° each; P6 collapsed P → max|c − uniform| ≈ 1e-15, durations 15.67 each of 47 steps;
pause → 90.0°; identity metric with 5 jitter dims → 66° spurious turning on a straight run, ideal P → 0.06°.
