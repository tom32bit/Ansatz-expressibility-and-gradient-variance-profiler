# Theory notes

Definitions, closed forms and estimator choices behind the three studies. Numbered
citations match the reference list in the [README](../README.md) and the entries in
[references.bib](references.bib).

---

## 1. The object being measured

A parameterised quantum circuit (PQC) with parameters `θ ∈ [0, 2π)^P` acting on `n`
qubits defines an **ensemble of states**

```
S_ansatz = { |ψ(θ)⟩ = U(θ)|0⟩^{⊗n} : θ ~ Uniform([0, 2π)^P) }.
```

Everything below is a statistic of that ensemble. Two questions matter for design:

- **Coverage.** How much of the state space can the ansatz reach, and how evenly?
- **Trainability.** How large are the derivatives of a cost `C(θ) = ⟨ψ(θ)|O|ψ(θ)⟩`?

The central and slightly uncomfortable fact is that these pull in opposite
directions [9, 12].

---

## 2. Expressibility

### 2.1 The Haar fidelity law

Two independent Haar-random pure states in dimension `N = 2^n` have overlap
`F = |⟨ψ|φ⟩|²` distributed as a Beta(1, N−1) law [10]:

```
P_Haar(F) = (N − 1)(1 − F)^{N−2},        CDF: 1 − (1 − F)^{N−1}.
```

Its moments are the **frame potentials** of the state ensemble,

```
𝓕^(t)_Haar = E[F^t] = t! (N−1)! / (N+t−1)!,     𝓕^(2)_Haar = 2 / (N(N+1)).
```

Both appear in [`measures.py`](../src/ansatz_profiler/measures.py) as
`haar_pdf`, `haar_cdf` and `haar_frame_potential`, and are checked against numerical
quadrature in `tests/test_measures.py`.

### 2.2 The descriptor

Following Sim et al. [5], expressibility is the Kullback-Leibler divergence of the
sampled fidelity histogram from the Haar law:

```
Expr = D_KL( P_ansatz(F) ‖ P_Haar(F) ).
```

**Smaller means more expressive.** It is a divergence from the maximally spread
ensemble, so it is really a measure of *deficiency*; the name is conventional.

### 2.3 Two estimator details that matter

**Underflow.** With 75 uniform bins on `[0, 1]` and `n ≥ 4`, evaluating the reference
bin mass as `CDF(b) − CDF(a)` cancels to exactly zero in the upper bins: for `n = 6`
the top bin carries probability `(1/75)^63 ≈ 10^{-118}`, and the difference of two
CDF values that both round to 1.0 is 0. Any sample landing there then contributes
`log(p/0) = ∞`. The fix is to compute the bin mass in log space,

```
log q_i = (N−1) log(1 − a_i) + log1p( −exp[ (N−1)( log(1 − b_i) − log(1 − a_i) ) ] ),
```

which is finite for every bin at every `n` (`measures.haar_log_bin_mass`).

**Bias.** `D_KL` estimated from a histogram is positively biased at finite sample
size, and the bias grows with `N`. The profiler therefore always runs a **Haar
control**: an ensemble of exactly Haar-random states, sampled at the same width and
sample count, whose measured `Expr` is the floor of the estimator rather than zero.
At `n = 4` with 4000 fidelity pairs that floor is about `4.6 × 10^{-3}`. An ansatz
scoring within the control band is indistinguishable from Haar-random *at this sample
size*, and no stronger claim should be read into it.

### 2.4 The probability-integral transform

Pushing fidelities through their own Haar CDF, `u = F_Haar(F)`, makes the reference
exactly `Uniform[0, 1]`. Two things follow:

- The picture becomes readable: a flat density is Haar, and every bump is a surplus
  the ansatz produces somewhere the Haar measure does not (Figure 1).
- The divergence estimated on equal-mass bins is `log B − H(p)`, which has no
  underflow at any `n`. This is reported as `kl_pit` next to the conventional `kl`.

---

## 3. Distance to a 2-design

An ensemble is a state **t-design** if its first `t` moments match Haar. The `t = 2`
residual

```
ε₂ = | 𝓕^(2)_ansatz − 𝓕^(2)_Haar |
```

is estimated from the *same* fidelity samples, at no extra cost, since
`𝓕^(2) = E[F²]`.

This is the quantity Holmes et al. [9] use. Their result extends the barren-plateau
theorem of McClean et al. [4] from exact 2-designs to arbitrary ansätze, bounding the
cost-gradient variance in terms of `ε₂`: the closer an ansatz sits to a 2-design, the
tighter the bound clamps its gradients toward zero. Expressibility and trainability
are therefore not independent design knobs.

---

## 4. Entangling capability

The Meyer-Wallach measure [6], in Brennen's single-qubit-purity form [7]:

```
Q(|ψ⟩) = 2 ( 1 − (1/n) Σ_k Tr[ρ_k²] ),      ρ_k = Tr_{≠k} |ψ⟩⟨ψ|.
```

`Q = 0` for product states, `Q = 1` when every single-qubit marginal is maximally
mixed. A Haar-random `n`-qubit state has

```
E[Q] = (2^n − 2) / (2^n + 1),
```

which is 0.8235 at `n = 4` and 0.9538 at `n = 6`. This exact value is the reference
line in Figure 2 and a unit test.

---

## 5. Gradient variance and barren plateaus

### 5.1 The phenomenon

For an ansatz forming a 2-design, `E[∂_k C] = 0` and

```
Var_θ[ ∂C/∂θ_k ] ∈ O(2^{-bn})
```

with `b > 0` [4]. Since the mean vanishes, the variance *is* the typical gradient
magnitude squared: resolving it on hardware costs `O(1/Var)` shots, so an exponentially
small variance is an exponentially expensive optimisation step. For a traceless Pauli
observable with `Tr[O²] = 2^n` the leading behaviour is `Var ~ 2^{-n}`, i.e. `b ≈ 1`,
and that is what this project measures.

### 5.2 Locality of the cost

Cerezo et al. [8] separate two regimes:

| cost | observable here | behaviour |
|---|---|---|
| global | `Z_0 Z_1 … Z_{n−1}` | exponentially vanishing gradients at **any** depth |
| local | `Z_0 Z_1` | at worst polynomially vanishing while depth is `O(log n)` |

The local cost only helps if the circuit is genuinely shallow. That caveat has teeth:
see the staircase-entangler finding in [ansatz_zoo.md](ansatz_zoo.md).

### 5.3 Which statistic to report

The literature convention is `Var_θ[∂_k C]` for one hand-picked `k`. Two artefacts
make that fragile in an automated sweep:

- **Structural zeros.** An `RZ` that commutes with a Pauli-`Z` cost, or the leading
  `RZ` of a `Rot = RZ·RY·RZ` gate acting on `|0⟩`, has a derivative that is exactly
  zero everywhere. In this sweep 43% of the strongly-entangling ansatz's parameters
  are inert under a global cost. Picking such an index yields `Var ≈ 10^{-32}` and a
  meaningless fitted exponent.
- **Dilution.** Averaging over all `P` parameters mixes true gradient concentration
  with the trivial `1/n` shrinkage of a cost that only touches two qubits. The
  entangler-free product ansatz shows a spurious `b ≈ 0.22` under this statistic,
  which is exactly `log₂ n` over the fitted range and nothing to do with a plateau.

The headline statistic is therefore

```
var_max = max_k Var_θ[ ∂C/∂θ_k ],
```

the steepest available parameter direction. If even the best direction decays
exponentially, the landscape is a barren plateau in the strict sense, and the
statement is immune to both artefacts. `var_mean`, `var_live` (restricted to
non-inert parameters), `var_first` and `frac_null` are kept in the CSV as robustness
checks; all four give the same exponents wherever they are well defined.

### 5.4 Flat is not the same as plateaued

A cost can be constant for symmetry reasons. Sim-9 prepares a Clifford graph state
before every `RX` layer; no pure-`Z` correlator on two neighbouring qubits is
reachable, so `⟨Z_0 Z_1⟩` and all its derivatives are identically zero to machine
precision at `n ≥ 6`. That is a flat landscape but not a barren plateau, and it is
excluded from log-scale plots and decay fits rather than being fitted as if it were
an exponential (`studies.flat_mask`).

### 5.5 Computing the gradients

Batch elements are independent, so one reverse-mode pass over `Σ_b C(θ_b)` returns
`∂C_b/∂θ_{b,k}` for every sample `b` and parameter `k` at once. This is what makes a
540-configuration sweep up to 10 qubits finish in minutes on a laptop. On hardware
the same derivatives would come from the parameter-shift rule [16, 17]; simulation
uses backpropagation because it is exact and far cheaper.

---

## 6. Noise-induced flatness

Sections 2 to 5 are noiseless, and everything they measure scales with **width**.
Hardware adds a second, independent mechanism that scales with **depth**.

Model a depolarising channel of strength `p` after every gate,

```text
ρ → (1 − p) ρ + p I / 2   on each wire the gate touches,
```

which is what `circuits.cost_fn(..., noise=p)` inserts. Wang et al. [14] show that
under such unital noise the cost concentrates at its fixed point exponentially in the
circuit depth:

```text
| C(θ) − C_fixed |  ≲  (1 − p)^{#gates},
```

and the gradient inherits the same suppression. Two consequences matter for design:

- The decay is in the **gate count**, not the qubit count, so it is not helped by a
  local observable, by a shallow-depth argument, or by a clever initialisation. It is
  the one flatness mechanism that no ansatz choice avoids.
- It pushes against everything section 2 concluded. Expressibility wants depth; noise
  punishes it. A usable ansatz has to sit in the window between the depth at which it
  becomes expressive and the depth at which noise flattens it. That window is the
  actual deliverable of the profiler, and it closes as `p` rises.

The profiler also records the global purity `Tr[ρ²]`, which falls from 1 towards the
maximally mixed value `2^{-n}`. It is the mechanism made directly visible: purity is
the fraction of the state that has survived decoherence, and the gradient tracks it.

**Cost.** Density-matrix simulation is `4^n` rather than `2^n`, and PennyLane's
`default.mixed` does not broadcast parameters through diagonal gates, so the batching
trick of §5.5 does not apply and samples run one at a time. That is why the noise
sweep is restricted to 4 qubits with a 6-qubit spot check, and why depth rather than
width is the axis swept. Depth is the right axis on the physics anyway.

---

## 7. Fitting the exponent

For each `(ansatz, depth, cost)` the profiler fits

```
log₂ Var = c − b · n,        n = 4 … 10,
```

by least squares and records `b`, the intercept, the point count and `R²`. The fit
starts at `n = 4` so it reflects asymptotic behaviour rather than small-system
boundary effects, and figures quote `b` only where `R² ≥ 0.9` over at least four
points.

---

## 8. From an exponent to a shot budget

An exponent is not yet a decision. Estimating an expectation value from `N` shots
resolves it to about `1/√N`, so a gradient component of typical size `√Var` is lost in
the sampling noise once `Var < 1/N`. Setting `log₂Var = c − bn = −log₂N` gives the
width at which that happens:

```text
n* = ( c + log₂ N ) / b.
```

Inverting instead for a target width gives the shots needed to see a gradient there,
`N = 2^{bn − c}`. Both live in `studies.shot_ceiling` and `studies.shots_required`.

Four assumptions travel with these numbers and should travel with any quotation of
them:

1. The fitted exponential continues beyond the 4 to 10 qubit range it was measured on.
2. The whole shot budget goes to a single gradient component; a real optimiser needs
   many components and many iterations, so this is optimistic by orders of magnitude.
3. Resolving the gradient to `1/√N` absolute precision is enough, which ignores the
   relative precision an optimiser actually needs.
4. The device is noiseless, which §6 shows is the wrong limit for anything deep.

Every one of these makes the quoted width an **upper** bound. They are a scale, not a
guarantee, and the profiler only fits them where `R² ≥ 0.9` and `b > 0`.
