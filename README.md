# Ansatz expressibility and gradient-variance profiler

A reusable diagnostic for variational quantum algorithm design. Given a library of
parameterised quantum circuits, it measures two things and then asks whether the
first predicts the second:

1. **Expressibility.** How far the ensemble of states a circuit produces is from
   Haar random, measured as a divergence of the pairwise-fidelity distribution, plus
   the residual distance to a state 2-design and the Meyer-Wallach entangling
   capability.
2. **Trainability.** How the variance of the cost gradient scales with circuit width
   and depth, for a global and a local cost observable, fitted to `Var ~ 2^{-bn}`,
   noiselessly and under a depolarising channel after every gate.

It then converts those exponents into two things a designer can act on: the width at
which a gradient disappears into shot noise, and the depth window in which a circuit
is simultaneously expressive enough and noise-tolerant enough to be worth running.

Built on PennyLane [26], six circuit families, state-vector simulation to 10 qubits
and density-matrix simulation for the noise sweep, everything seeded and reproducible
from one command.

```bash
pip install -r requirements.txt
python scripts/run_all.py --force        # ~10 minutes on a laptop CPU
```

---

## Why these two numbers

A variational algorithm is a parameterised circuit `U(θ)` plus a cost
`C(θ) = ⟨0|U(θ)† O U(θ)|0⟩` that a classical optimiser minimises [1, 2, 11]. The
circuit is the *ansatz*, and choosing it is the central design decision. Two failure
modes bracket the choice.

**Too rigid.** If the ansatz cannot reach the solution, no optimiser will find it.
The standard way to quantify reach is to ask how uniformly the circuit covers state
space, compared against the Haar measure, which is the "most spread out" distribution
there is. Sim, Johnson and Aspuru-Guzik [5] made this concrete: sample two random
parameter settings, compute the fidelity `F = |⟨ψ(θ)|ψ(φ)⟩|²`, and compare the
resulting histogram against the exact Haar law

```text
P_Haar(F) = (N − 1)(1 − F)^{N−2},        N = 2^n.
```

The KL divergence between the two is **expressibility**. Smaller is more expressive.

**Too flexible.** If the ansatz is *too* good at covering state space, the cost
landscape flattens. McClean et al. [4] showed that for a circuit forming a 2-design
the gradient variance vanishes exponentially in the qubit count, so the optimiser
random-walks on an exponentially flat plateau and needs exponentially many shots to
see any slope at all. This is the **barren plateau**, and six years of follow-up work
have found it lurking in the ansatz, the observable, the initial state and the noise
model alike [12].

Holmes, Sharma, Cerezo and Coles [9] closed the loop between the two: they bound the
gradient variance in terms of how far the ansatz is from a 2-design, which means
expressibility and trainability are not independent knobs. **Making an ansatz more
expressive makes it harder to train.** This project measures both sides of that
statement on the same circuits, and then checks whether the cheap measurement
forecasts the expensive one.

### The third variable: what you measure

Cerezo et al. [8] added a twist that turns out to matter more than the ansatz choice
in several cases here. Splitting the cost observable into

| cost | observable used here | prediction |
|---|---|---|
| global | `Z₀Z₁ … Z_{n−1}` | gradients vanish exponentially at **any** depth |
| local | `Z₀Z₁` | at worst polynomial decay while depth is `O(log n)` |

turns trainability into a property of the *pair* (ansatz, observable). Both are swept
here.

### The fourth variable: the hardware

All of the above is noiseless, and all of it scales with **width**. Real devices add
a second mechanism that scales with **depth**. Under a depolarising channel of
strength `p` after every gate, the cost concentrates at its fixed point exponentially
in the gate count [14], and no choice of ansatz, observable or initialisation avoids
it. That matters here because it points the opposite way to everything else in the
project: expressibility wants depth, noise punishes it. The profiler sweeps both so
the two can be read against each other rather than one at a time.

---

## The circuit library

Six families, chosen to span the design space rather than to be exhaustive, plus a
Haar control that is not a circuit. Full descriptions and per-family findings are in
[docs/ansatz_zoo.md](docs/ansatz_zoo.md).

| key | structure per layer | params | source |
|---|---|---|---|
| `product` | `RY RZ` on every qubit, no entanglers | `2nL` | [5], circuit 1 |
| `sim9` | `H`, `CZ` chain, `RX` | `nL` | [5], circuit 9 |
| `sim19` | `RX RZ`, `CRX` ring | `3nL` | [5], circuit 19 |
| `hardware_efficient` | `RY RZ`, `CNOT` ring | `2nL` | Kandala et al. [3] |
| `strongly_entangling` | `RZ RY RZ`, `CNOT` at range `1 + (l mod n−1)` | `3nL` | Schuld et al. [15] |
| `two_design` | initial `RY`, then `CZ + RY` brickwork | `n + 2(n−1)L` | Cerezo et al. [8] |
| `haar` | *not a circuit*: exact Haar-random states | – | [10] |

The Haar entry earns its place. A KL divergence estimated from a histogram is
positively biased at finite sample size, so an ansatz that has genuinely converged
does not score zero. Sampling true Haar states at the same width and sample count
gives the floor of the estimator, which at 4 qubits and 4000 fidelity pairs is
`0.0046 ± 0.0009`. Everything below that is noise, and the figures draw it as a band.

---

## Results

All figures are generated from the CSVs in `results/data/` by
`scripts/make_figures.py`, and every number quoted below is in
[results/summary.md](results/summary.md).

### 1. Where each ansatz puts its probability

![Fidelity spectrum](results/figures/fig1_fidelity_spectrum.png)

Fidelities are pushed through their own Haar CDF, so a perfectly Haar-random ensemble
becomes flat and every departure from neutral is a departure from Haar. Red at the
left edge is a surplus of near-orthogonal state pairs, red at the right edge a surplus
of near-identical ones. The `product` and `two_design` panels keep both, at every
depth, while `hardware_efficient` and `strongly_entangling` are indistinguishable from
the Haar control panel after two layers. This transform is also what makes the
estimator numerically well behaved: see [docs/theory.md](docs/theory.md) §2.3.

### 2. Convergence towards Haar

![Convergence to Haar](results/figures/fig2_haar_convergence.png)

Three descriptors against depth, with the Haar control band in grey.

- Three of the six families reach the Haar band by `L = 3`, `sim9` by `L = 5`.
- `product` and `two_design` **never** do. For `two_design` the reason is instructive:
  `RY` and `CZ` are real matrices, so the ansatz can only reach states with real
  amplitudes, a measure-zero subset of Hilbert space. Depth cannot fix a restricted
  gate alphabet.
- Entangling capability converges to the exact Haar value `(2ⁿ−2)/(2ⁿ+1) = 0.8235`
  for every family that becomes expressible, from above for `sim9` and from below for
  the rest.

### 3. Gradient variance versus width

![Gradient scaling](results/figures/fig3_gradient_scaling.png)

The barren plateau, measured. With a **global** cost every entangling family sits at
`b ≈ 1` once `L ≥ 4`, matching the 2-design prediction of [4] for a traceless Pauli
observable. With a **local** cost the families separate sharply, and the separation
is not the one a reader might expect.

### 4. The trainability frontier

![Plateau frontier](results/figures/fig4_plateau_frontier.png)

The same data across the whole `(width, depth)` grid. A dot marks configurations
where `Var < 10⁻³`, roughly where resolving a gradient costs more than `10⁶` shots.
Grey cells in the `sim9` local panel are constant by symmetry rather than
concentrated, which is a different failure and is treated as one.

### 5. Does the cheap measurement predict the expensive one?

![Expressibility predicts trainability](results/figures/fig5_expressibility_trainability.png)

This is the payoff. Descriptors measured on a 4-qubit simulation, against the decay
exponent `b` fitted over 4 to 10 qubits:

| cost | descriptor | Spearman ρ | p |
|---|---|---:|---:|
| local | distance to 2-design `ε₂` | −0.62 | 6.3 × 10⁻⁴ |
| local | expressibility KL | −0.54 | 3.6 × 10⁻³ |
| local | Meyer-Wallach `Q` | **+0.91** | 6.9 × 10⁻¹¹ |
| global | `ε₂` | −0.23 | 0.22 |
| global | KL | −0.18 | 0.34 |
| global | `Q` | −0.01 | 0.95 |

Under a local cost, an ansatz that is already close to a 2-design at four qubits is
the one whose gradients will vanish fastest as the register grows, exactly the
direction [9] predicts. Under a global cost the same descriptors carry no signal at
all, because there the observable rather than the ansatz sets the plateau [8]. The
third panel is that negative control, and it is the reason to trust the first two.

Within the 4-qubit slice alone the direct relation also holds: gradient variance
against `ε₂` gives ρ = +0.72 (p = 1.6 × 10⁻⁵).

### 6. The same thing, without statistics

![Landscape flattening](results/figures/fig6_landscape_flattening.png)

Two-parameter slices of the raw cost, all four panels on one colour scale. Going from
4 to 10 qubits at fixed depth drops the landscape range from 0.68 to 0.11 (global) and
0.89 to 0.10 (local). The insets rescale each panel to its own range to show that the
structure is still there, just 8 times shallower.

### 7. Report cards

![Ansatz report cards](results/figures/fig7_report_cards.png)

Five design axes per family, each rescaled so the outer ring is the best value
observed. No family fills the field, which is the whole point.

### 8. Depth pays until noise takes it back

![Noise depth budget](results/figures/fig8_noise_depth_budget.png)

Density-matrix simulation with a depolarising channel after every gate. Noiselessly
the gradient is essentially flat in depth, so the expressibility argument of Figure 2
is free to demand more layers. Switch the noise on and the same curve turns over: the
decay is exponential in the gate count, so it is untouched by cost locality, and the
purity row below shows the mechanism, with `Tr[ρ²]` collapsing towards the maximally
mixed `2^{-n}`. The dashed line marks the depth at which the noiseless gradient is
largest, which is where a noiseless analysis would tell you to sit.

### 9. From exponents to a design budget

![Practical reach](results/figures/fig9_practical_reach.png)

The left panel inverts the fitted decay laws: `Var = 1/N` gives the width at which one
gradient component drops below the shot-noise floor of an `N`-shot budget. The right
panel intersects the two opposing pressures, giving the layer count that is large
enough to be expressive and small enough to survive noise.

These extrapolate a fit made over 4 to 10 qubits, hand the entire shot budget to a
single gradient component, and ignore the optimiser's need for many components over
many iterations. Every one of those assumptions makes the quoted width an upper bound.
They set a scale, not a guarantee, and they are only fitted where `R² ≥ 0.9`.

---

## What the sweep found

**The textbook results reproduce.** Global-cost gradient variance decays as `2^{-n}`
for every entangling family at depth, with `R² ≥ 0.99`. Meyer-Wallach and frame
potentials land on their closed-form Haar values. Expressibility rankings agree with
Sim et al. [5]: their circuit 19 is among the most expressive per parameter.

**Nominal layer count is not circuit depth.** The `hardware_efficient` ansatz shows
`b ≈ 0.93` under a *local* cost at `L = 1`, where the locality argument of [8] should
protect it. The cause is that a CNOT ring written as `(0,1), (1,2), …, (n−1,0)`
applied in sequence is a staircase of depth `O(n)`. One nominal layer already spreads
the light cone of `Z₀Z₁` across the register. The genuinely shallow brickwork families
(`two_design`, `sim19`) keep `b ≈ 0` at `L = 1` and degrade gracefully with depth.
This is a real trap in a widely used template.

**A flat cost is not always a barren plateau.** `sim9` prepares a Clifford graph state
before each `RX` layer. No pure-`Z` correlator on two neighbouring qubits is
reachable, so `⟨Z₀Z₁⟩` and every derivative of it are identically zero for `n ≥ 6`.
The landscape is flat, but by symmetry rather than concentration, and fitting an
exponential to it would be meaningless. The profiler detects and excludes these
cases rather than reporting a spurious exponent.

**A barren plateau does not require entanglement.** The entangler-free `product`
ansatz has the *worst* global-cost exponent of the six, `b ≈ 1.5`. The global cost
factorises into `∏ᵢ⟨Zᵢ⟩`, so each added qubit multiplies in another independent
factor. Flatness comes from the cost concentrating, and there is more than one route
to that.

**Noise inverts the depth advice, and cost locality is no defence.** Noiselessly the
gradient is flat in depth, so nothing argues against more layers. Switch on a
depolarising channel at `p = 0.01` and `log₂Var` falls by 0.37 to 0.63 per layer; at
`p = 0.03`, by 0.83 to 1.69. The decay rate is the same for the global and the local
cost to within noise (for the hardware-efficient ansatz at `p = 0.03`, −1.416 against
−1.404), which is the expected result: cost locality is a defence against the
width-driven plateau of [8] and does nothing about the depth-driven one of [14].

**Under noise the ranking is by gate count, and it reverses the noiseless one.**
The per-layer decay tracks the number of noise channels a layer contains, which is
the gate count, not the expressibility or the entangling power:

| family | channels per layer | slope, `p = 0.01` | deepest usable `L`, `p = 0.03` |
|---|---:|---:|---:|
| Simplified 2-design | 12 | −0.37 | 8 |
| Hardware-efficient | 16 | −0.50 | 4 |
| Sim-19 | 16 | −0.53 | 4 |
| Strongly-entangling | 20 | −0.63 | 2 |

The simplified 2-design, the *least* expressible family in the noiseless study, is the
one that survives deepest. The strongly-entangling ansatz, the *most* expressible, dies
first, and at `p = 0.03` it has **no usable depth window at all**: it needs three layers
to reach the Haar band and is already below the gradient floor by two.

**Parameter counts overstate capacity.** Between 0% and 43% of each family's
parameters have derivatives that are exactly zero everywhere, depending on family and
observable: `RZ` gates that commute with a Pauli-`Z` cost, or the leading `RZ` of a
`Rot` gate acting on `|0⟩`. This is reported as `frac_null` and is why the headline
gradient statistic is the steepest available direction rather than a hand-picked
parameter (see [docs/theory.md](docs/theory.md) §5.3).

**The exponents, in qubits and shots.** Inverting the fits at `L = 8`: with `10⁶`
shots per gradient component, the families here run out at 19 to 22 qubits; `10⁹`
buys about 30, and `10¹²` about 41. Going the other way, resolving a single gradient
component at 100 qubits needs between `10²⁷` and `10⁴⁵` shots depending on the family,
against roughly `10¹⁴` to `10²²` at 50. The best of the six on this measure is the
simplified 2-design, which is also the one that never becomes expressible, so the
number is not a recommendation. All of this is extrapolation, with the assumptions
listed above and in [docs/theory.md](docs/theory.md) §8.

---

## Reproducing

```bash
pip install -r requirements.txt

python scripts/run_all.py                    # reuse cached CSVs
python scripts/run_all.py --force            # recompute everything, ~32 min

python scripts/run_experiments.py --only gradients --force   # one study
python scripts/make_figures.py                               # figures only
python scripts/make_report.py                                # summary tables only

pytest                                       # 106 tests, ~13 s
```

The sweep grid lives in [configs/default.yaml](configs/default.yaml); pass
`--config path/to/other.yaml` to any script. Every configuration draws from a
generator seeded by a CRC of its own `(ansatz, width, depth, cost)` tuple mixed with
the global seed, so a single row can be recomputed on its own and partial reruns give
bit-identical results.

Committed numbers were produced with the pinned versions in `requirements.txt`
(PennyLane 0.41.1, NumPy 1.26.4, Python 3.12) on `default.qubit`, seed `20260726`.

**Cost.** 8000 states per expressibility configuration (4000 fidelity pairs), 400
parameter draws per gradient configuration. The noiseless gradient sweep is 540
configurations up to 10 qubits and takes about nine minutes; the trick that makes that
feasible is that batch elements are independent, so one reverse-mode pass over
`Σ_b C(θ_b)` returns the full Jacobian for the whole batch at once.

The noise sweep is the slow one at roughly 20 minutes, because density-matrix
simulation costs `4^n` and PennyLane's `default.mixed` cannot broadcast parameters
through diagonal gates, so samples run one at a time. That is why it is scoped to 4
qubits with a 6-qubit spot check and sweeps depth rather than width, which is the
axis the effect lives on anyway.

---

## Layout

```text
src/ansatz_profiler/
    ansatze.py      circuit library and registry, one flat-vector interface
    measures.py     Haar closed forms, expressibility, frame potentials, Meyer-Wallach
    circuits.py     batched state/gradient sampling, plus the noisy density-matrix path
    studies.py      the four sweeps, seeding, decay fits, shot-budget extrapolation
    figures.py      all nine figures, drawn only from the CSVs
    config.py       paths and YAML loading
scripts/            run_experiments, make_figures, make_report, run_all
configs/            sweep grids
results/data/       tidy CSVs, one row per configuration (incl. noise, shot_ceiling)
results/figures/    PNG and PDF
results/summary.md  generated tables
docs/               theory notes, ansatz zoo, references.bib
tests/              106 tests, mostly against closed-form Haar values
```

Adding a circuit family takes about six lines; see the end of
[docs/ansatz_zoo.md](docs/ansatz_zoo.md).

## Scope

The noise model is a single depolarising rate applied uniformly after every gate.
That is the standard model for noise-induced barren plateaus [14] and it captures the
depth scaling, but it is not a device: no coherent errors, no crosstalk, no
measurement error, no `T1`/`T2` asymmetry, no per-gate calibration differences.

Simulated widths reach 10 qubits noiselessly and 6 with noise. That is enough to fit a
clean exponent, and the extrapolations in Figure 9 are how those exponents are turned
into statements about widths nobody can simulate, with the four assumptions behind
them listed in [docs/theory.md](docs/theory.md) §8. They are a scale, not a
prediction.

Expressibility is estimated from a histogram, so every comparison is bounded below by
the Haar control band rather than by zero. Mitigation strategies are measured nowhere
here: identity-block initialisation [21], classical-shadow warm starts [22] and
correlated parameter structures all change these numbers. The reviews [11, 12] and the
Lie-algebraic theory [13] are the right entry points to the rest.

---

## References

1. A. Peruzzo, J. McClean, P. Shadbolt, M.-H. Yung, X.-Q. Zhou, P. J. Love,
   A. Aspuru-Guzik, J. L. O'Brien. *A variational eigenvalue solver on a photonic
   quantum processor.* Nature Communications **5**, 4213 (2014).
2. J. R. McClean, J. Romero, R. Babbush, A. Aspuru-Guzik. *The theory of variational
   hybrid quantum-classical algorithms.* New Journal of Physics **18**, 023023 (2016).
3. A. Kandala, A. Mezzacapo, K. Temme, M. Takita, M. Brink, J. M. Chow, J. M. Gambetta.
   *Hardware-efficient variational quantum eigensolver for small molecules and quantum
   magnets.* Nature **549**, 242 (2017).
4. J. R. McClean, S. Boixo, V. N. Smelyanskiy, R. Babbush, H. Neven. *Barren plateaus
   in quantum neural network training landscapes.* Nature Communications **9**, 4812
   (2018).
5. S. Sim, P. D. Johnson, A. Aspuru-Guzik. *Expressibility and entangling capability of
   parameterized quantum circuits for hybrid quantum-classical algorithms.* Advanced
   Quantum Technologies **2**, 1900070 (2019).
6. D. A. Meyer, N. R. Wallach. *Global entanglement in multiparticle systems.* Journal
   of Mathematical Physics **43**, 4273 (2002).
7. G. K. Brennen. *An observable measure of entanglement for pure states of multi-qubit
   systems.* Quantum Information and Computation **3**, 619 (2003).
8. M. Cerezo, A. Sone, T. Volkoff, L. Cincio, P. J. Coles. *Cost function dependent
   barren plateaus in shallow parametrized quantum circuits.* Nature Communications
   **12**, 1791 (2021).
9. Z. Holmes, K. Sharma, M. Cerezo, P. J. Coles. *Connecting ansatz expressibility to
   gradient magnitudes and barren plateaus.* PRX Quantum **3**, 010313 (2022).
10. K. Życzkowski, H.-J. Sommers. *Average fidelity between random quantum states.*
    Physical Review A **71**, 032313 (2005).
11. M. Cerezo, A. Arrasmith, R. Babbush, S. C. Benjamin, S. Endo, K. Fujii,
    J. R. McClean, K. Mitarai, X. Yuan, L. Cincio, P. J. Coles. *Variational quantum
    algorithms.* Nature Reviews Physics **3**, 625 (2021).
12. M. Larocca, S. Thanasilp, S. Wang, K. Sharma, J. Biamonte, P. J. Coles, L. Cincio,
    J. R. McClean, Z. Holmes, M. Cerezo. *Barren plateaus in variational quantum
    computing.* Nature Reviews Physics **7**, 174 (2025).
13. M. Ragone, B. N. Bakalov, F. Sauvage, A. F. Kemper, C. Ortiz Marrero, M. Larocca,
    M. Cerezo. *A Lie algebraic theory of barren plateaus for deep parameterized
    quantum circuits.* Nature Communications **15**, 7172 (2024).
14. S. Wang, E. Fontana, M. Cerezo, K. Sharma, A. Sone, L. Cincio, P. J. Coles.
    *Noise-induced barren plateaus in variational quantum algorithms.* Nature
    Communications **12**, 6961 (2021).
15. M. Schuld, A. Bocharov, K. M. Svore, N. Wiebe. *Circuit-centric quantum
    classifiers.* Physical Review A **101**, 032308 (2020).
16. M. Schuld, V. Bergholm, C. Gogolin, J. Izaac, N. Killoran. *Evaluating analytic
    gradients on quantum hardware.* Physical Review A **99**, 032331 (2019).
17. K. Mitarai, M. Negoro, M. Kitagawa, K. Fujii. *Quantum circuit learning.* Physical
    Review A **98**, 032309 (2018).
18. T. Hubregtsen, J. Pichlmeier, P. Stecher, K. Bertels. *Evaluation of parameterized
    quantum circuits: on the relation between classification accuracy, expressibility,
    and entangling capability.* Quantum Machine Intelligence **3**, 9 (2021).
19. K. Nakaji, N. Yamamoto. *Expressibility of the alternating layered ansatz for
    quantum computation.* Quantum **5**, 434 (2021).
20. A. V. Uvarov, J. D. Biamonte. *On barren plateaus and cost function locality in
    variational quantum algorithms.* Journal of Physics A **54**, 245301 (2021).
21. E. Grant, L. Wossnig, M. Ostaszewski, M. Benedetti. *An initialization strategy for
    addressing barren plateaus in parametrized quantum circuits.* Quantum **3**, 214
    (2019).
22. S. H. Sack, R. A. Medina, A. A. Michailidis, R. Kueng, M. Serbyn. *Avoiding barren
    plateaus using classical shadows.* PRX Quantum **3**, 020365 (2022).
23. A. Abbas, D. Sutter, C. Zoufal, A. Lucchi, A. Figalli, S. Woerner. *The power of
    quantum neural networks.* Nature Computational Science **1**, 403 (2021).
24. T. Haug, K. Bharti, M. S. Kim. *Capacity and quantum geometry of parametrized
    quantum circuits.* PRX Quantum **2**, 040309 (2021).
25. M. Cerezo, M. Larocca, D. García-Martín, et al. *Does provable absence of barren
    plateaus imply classical simulability?* arXiv:2312.09121 (2023).
26. V. Bergholm, J. Izaac, M. Schuld, C. Gogolin, S. Ahmed, et al. *PennyLane:
    Automatic differentiation of hybrid quantum-classical computations.*
    arXiv:1811.04968 (2018).

BibTeX entries for all of the above are in
[docs/references.bib](docs/references.bib).

## License

MIT, see [LICENSE](LICENSE).
