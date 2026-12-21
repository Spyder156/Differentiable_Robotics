# Learned Motion Tokenisation by Turning of the Latent Flow — method, v0 (2026-12-18)

All design decisions are Raghav's. Items marked PENDING are open and must be decided by him.

## 0. Notation

| symbol | meaning | shape |
|---|---|---|
| T | frames in a clip | |
| x_t | frame t (image(s), optionally proprioception q_t) | |
| e_t | per-frame vector before mixing | D |
| h_t | per-frame vector after mixing | D |
| Δ_s | difference between frames s+1 and s, s = 1..T−1 | D |
| P | learned metric (projection) used only for cutting | d × D |
| w_s | projected difference | d |
| θ_s | turning angle at step s | scalar |
| r_s, c_s | rate, clock | scalar |
| M | number of tokens (slots) per clip | |
| B | soft ordered partition of steps into slots | M × (T−1) |
| ℓ_j, z_j, a_j | duration, displacement, anchor of token j | 1, D, D |
| x_j, X | token embedding, token matrix | D, M × D |
| σ, ε, λ | slot softness, angle stabiliser, time floor | scalars |

## 1. Frame encoding

    e_t = W_c · CLS(x_t) + W_p · vec( Pool_{4×4}( Patches(x_t) ) )  [ + W_q q_t ]      ∈ R^D

CLS and Patches from a frozen DINO with LoRA on its attention weights. No positional
encoding is added to e_t. Proprioception term PENDING.

## 2. Mixing

    h = e + MHSA_RoPE(e)          (one or more pre-norm blocks, full bidirectional attention over T frames)
    g = Attn(Q_g, h)              (optional global summary, Q_g ∈ R^{q×D} learned queries)

Positions enter only through RoPE inside the attention, so h_t carries no additive positional
term. The residual stream keeps each frame's identity; frames share context without collapsing.

## 3. Differences

    Δ_s = h_{s+1} − h_s ,   s = 1..T−1

If h_t = ḡ + ĥ_t with ḡ shared by all frames (task context), then Δ_s = ĥ_{s+1} − ĥ_s:
the shared part cancels and only the frame-to-frame movement remains. h is not discarded;
it re-enters in §8 (anchor) and §9 (residual).

## 4. Learned metric and scale

    w_s = P Δ_s ,          P ∈ R^{d×D},  d ≪ D
    ε   = ε_0 · stopgrad( mean_s ‖w_s‖ )

P selects the subspace of change in which movements are compared. It is the only learned
component of the cut. With K heads, P_k and σ_k are per head (K PENDING).

## 5. Turning angle

For s = 2..T−1, with a = w_{s−1}, b = w_s:

    γ_s = ⟨a, b⟩
    η_s = sqrt( ‖a‖² ‖b‖² − γ_s² + ε² )
    θ_s = atan2( η_s , γ_s )  ∈ (0, π)
    θ_1 := 0

Properties.
(i) Scale invariance: θ_s is unchanged by a → αa, b → βb for α, β > 0 (exactly as ε → 0).
(ii) Pause: if ‖a‖ or ‖b‖ → 0 then γ → 0, η → ε, θ → π/2.
(iii) Bounded gradients everywhere because η ≥ ε > 0.
(iv) Additivity: for directions turning in a plane, the sum of θ over a bend equals the total
turning angle, independent of how many steps the bend is spread over. A gradual bend and a
sharp corner of the same total angle contribute equally.

## 6. Progress clock

    r_s = θ_s + λ ,                      λ ≥ 0
    R   = Σ_{s=1}^{T−1} r_s
    c_s = ( Σ_{k=1}^{s} r_k − r_s/2 ) / R      ∈ (0, 1)        (midpoint of step s on the progress axis)

c is non-decreasing in s. λ = 0 is pure turning: progress is accumulated turning only, no
time term. λ > 0 adds a uniform time clock so a clip with no turning falls back to equal
cuts. λ PENDING.

## 7. Ordered soft partition

    m_j   = (j − ½)/M ,   j = 1..M
    B_js  = exp( −(c_s − m_j)² / 2σ² )  /  Σ_{j'} exp( −(c_s − m_{j'})² / 2σ² )

B_js is the share of step s owned by slot j; Σ_j B_js = 1 for every s. Because c_s is
non-decreasing and the slot centres are ordered, argmax_j B_js is non-decreasing in s and
each row B_j· is unimodal in s: every slot owns one contiguous soft run of steps.
Frame-level membership, for broadcast:

    B^f_j,t = ½ ( B_j,t−1 + B_j,t )  for 1 < t < T ;   B^f_j,1 = B_j,1 ;   B^f_j,T = B_j,T−1

## 8. Tokens

    ℓ_j = Σ_s B_js                                  duration, in steps
    z_j = Σ_s B_js Δ_s                              displacement, in R^D (full space, not metric space)
    a_j = Σ_t B^f_jt h_t  /  Σ_t B^f_jt             anchor: mean state of the owned frames

Conservation: Σ_j ℓ_j = T − 1 and Σ_j z_j = h_T − h_1. The tokens partition the clip's
total duration and total displacement exactly.

Token embedding:

    x_j = W_a a_j + W_z z_j + W_ℓ φ(ℓ_j) ,     φ = sinusoidal features of log ℓ_j

Anchor choice (mean state vs first owned frame) PENDING.

## 9. Token computation and broadcast

    X   = [x_1 … x_M] ∈ R^{M×D}
    X'  = X  + MHSA( LN(X) ;  keys/values from [X ; g ; external context] )
    X'' = X' + MLP( LN(X') )
    h'_t = h_t + W_o Σ_j B^f_jt X''_j

The layer outputs h' ∈ R^{T×D} (same shape as its input) and the tokens X'' ∈ R^{M×D}.
External context is, in a VLA, the vision-language prefix.

## 10. Hierarchy and heads

Hierarchy (collapse): level ℓ+1 takes the tokens of level ℓ as its frames,
h^{(ℓ+1)} := X''^{(ℓ)}, T_{ℓ+1} = M_ℓ, and applies §2–§9 with M_{ℓ+1} < M_ℓ. The clock at
level ℓ+1 measures turning of the token sequence in the re-learned space, so groups of
movements that form one higher-level movement collapse without any new mechanism.
Optional top-down path: level-(ℓ+1) tokens broadcast to level-ℓ frames through the
composition of memberships B^{(ℓ)f ᵀ} B^{(ℓ+1)f ᵀ}.

Heads: K metrics P_k and softness σ_k give K partitions B^{(k)} and K·M tokens; §9 runs over
all K·M tokens and the broadcast sums over k. K PENDING.

## 11. Training

Trainable: LoRA(DINO), mixer, {P_k, σ_k}, W_a, W_z, W_ℓ, token block, W_o.
Fixed: T, M, d, ε_0, λ (if used).

    L = L_task

No boundary supervision, no compression/ratio loss, no warm-start, no entropy term.
For a policy, L_task is the flow-matching loss on action chunks conditioned on the tokens:

    L = E_{τ, ε} ‖ v_θ( A^τ, τ, X'' , context ) − (A − ε) ‖² ,     A^τ = τ A + (1−τ) ε

Gradient path into the cut: L → X'' → B → c → θ → w → (P, Δ) → h → (mixer, e, LoRA).
The encoder is therefore trained so that the latent flow is straight within a movement and
turns between movements, because that is what makes M tokens lossless for the task.

Diagnostics (not losses): per-head mean turning Σθ/(T−1); entropy of B; alignment of clock
jumps with gripper open/close events; linear probes on x_j.

## 12. Propositions

P1 Context invariance. Adding one vector to every h_t leaves Δ, θ, c, B, ℓ, z unchanged;
   only a_j shifts by that vector.
P2 Speed invariance of the cut. Replacing Δ_s by α_s Δ_s with α_s > 0 leaves θ and B
   unchanged (up to ε); z_j rescales accordingly. Speed lives in the content, not the cut.
P3 Reparametrisation. A planar bend of total angle Θ spread over any number of steps
   advances the clock by Θ, the same as a one-step corner of angle Θ.
P4 Ordering. B is an ordered soft partition: each slot owns one contiguous soft run.
P5 Conservation. Σ_j ℓ_j = T−1, Σ_j z_j = h_T − h_1.
P6 Baseline containment. If θ_s is constant in s (including P → 0, where θ_s → π/2 for all s),
   c is uniform and B is equal-length chunking with soft edges. Fixed chunking is a point in
   parameter space; the model leaves it only if that lowers L.
P7 Differentiability. Every map is C¹ (atan2 with ε > 0, softmax, Gaussian kernel).
   No straight-through estimators, no thresholds.

## 13. Failure modes

F1 A clip that is one straight flow: R ≈ (T−1)λ + jitter. With λ = 0 the clock is
   jitter-driven. This is the case λ decides.
F2 σ → 0 gives a hard partition and kills the gradient into c; σ → ∞ makes all tokens the
   clip average. σ is learned per head with a floor.
F3 Frame-rate jitter in Δ accumulates as spurious turning. P must suppress it; no temporal
   smoothing is included by design. If P cannot, that is a result, and smoothing is the
   first thing to add.

## 14. Cost

Mixer O(T²D); metric O(TDd); angles O(Td); partition O(TM); tokens O(TMD); token block
O(M²D); broadcast O(TMD). With T ≤ 200, M ≤ 16, d ≤ 64 this is negligible next to encoding
the frames.

## 15. Instantiations

(a) Observation stream. x_t = images (+ q_t); tokens condition the policy head.
(b) Action chunk, inside a VLA action expert. Frames are the H steps of the chunk,
    e_t = W_act a_t^τ (noisy action at flow time τ), context = VLM prefix, broadcast output
    feeds the velocity head. At large noise the chunk carries no flow; computing B from the
    previous denoising step's clean estimate is the candidate fix. PENDING.

## 16. Pending decisions

1. λ: 0 (pure turning) or small floor.
2. Proprioception in e_t.
3. K heads.
4. Anchor: mean owned state or first owned frame.
5. Output-side B from the clean estimate.
