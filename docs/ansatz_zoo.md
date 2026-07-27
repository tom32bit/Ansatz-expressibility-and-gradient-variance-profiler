# The ansatz zoo

Six circuit families plus one statistical control. Each entry gives the layer
structure, the parameter budget, and what the sweep actually found. Numbers are from
[`results/data/`](../results/data) at `n = 4` unless stated; numbered citations match
the reference list in the [README](../README.md).

All six share one interface: a flat parameter vector of length `n_params(n, L)`,
drawn uniformly from `[0, 2π)`. Definitions live in
[`ansatze.py`](../src/ansatz_profiler/ansatze.py).

---

## Product — `product`

```
per layer:  RY(θ) RZ(θ) on every qubit          P = 2nL
```

No entangling gates at all. Included as the floor of the scale, not as a serious
candidate: it is the ansatz an expressibility measure has to be able to reject.

- Never enters the Haar band at any depth (KL bottoms out at 0.19).
- `Q = 0` exactly, at every width and depth.
- Under a **global** cost it is the *worst* of the six, `b ≈ 1.5`. The cost factorises
  into `∏_i ⟨Z_i⟩`, so each added qubit multiplies in another independent factor of
  typical size `1/√2`. This is a barren plateau with no entanglement anywhere in the
  circuit, which is a useful corrective to the intuition that entanglement causes them.
- Under a **local** cost `b ≈ 0`: the two qubits the observable touches are the only
  ones that matter, at any width.

## Sim-9 — `sim9`

```
per layer:  H on every qubit; CZ along the chain; RX(θ) on every qubit     P = nL
```

Circuit 9 of Sim et al. [5]. The cheapest family here at one parameter per qubit
per layer.

- `Q = 1.000` exactly for `L ≤ 3`: the CZ chain fixes the entanglement and the
  subsequent local `RX` rotations cannot change any single-qubit purity. Deeper
  circuits break the pattern and settle at the Haar value.
- Reaches the Haar expressibility band by `L = 5`, later than the general-rotation
  families but with a third of their parameters.
- **The 2-local cost is identically zero.** Every layer starts from a Clifford graph
  state, whose stabiliser group contains no pure-`Z` element supported on two
  neighbouring qubits, so `⟨Z_0 Z_1⟩` and all its derivatives vanish to machine
  precision for `n ≥ 6`. Flat, but by symmetry rather than concentration; the profiler
  flags it (`studies.flat_mask`) instead of fitting an exponent to numerical noise.
  The practical lesson is that a cost observable has to be checked against the
  circuit's reachable correlations before its gradients mean anything.

## Sim-19 — `sim19`

```
per layer:  RX(θ) RZ(θ) on every qubit; CRX(θ) around a ring     P = 3nL
```

Circuit 19 of Sim et al. [5], one of their most expressive designs per parameter.

- Enters the Haar band at `L = 3`, the joint-fastest here.
- The most useful **local-cost** profile in the set: `b` grows from 0.02 at `L = 1`
  to 0.35 at `L = 8`. Because a controlled rotation at a random angle is only weakly
  entangling, correlations spread slowly with depth and shallow circuits stay
  trainable, exactly the `O(log n)` window Cerezo et al. [8] describe.
- Also has the lowest structural-zero fraction under a global cost (`frac_null` 0.03),
  so nearly its whole parameter budget is live.

## Hardware-efficient — `hardware_efficient`

```
per layer:  RY(θ) RZ(θ) on every qubit; CNOT around a ring     P = 2nL
```

The Kandala et al. [3] template, and the default choice in much of the VQE
literature.

- Enters the Haar band at `L = 3`.
- `b ≈ 1` under a global cost from `L = 4` onward, textbook McClean et al. [4].
- **The local cost does not rescue it**, `b ≈ 0.93` even at `L = 1`. The reason is
  worth stating plainly: a CNOT *ring* written as `(0,1), (1,2), …, (n−1,0)` applied
  in sequence is a staircase of circuit depth `O(n)`, not `O(1)`. One nominal "layer"
  already spreads the backward light cone of `Z_0 Z_1` across the whole register, so
  the locality argument never applies. Nominal layer count is not circuit depth.
- 33% of its parameters are inert under a global cost (the final-layer `RZ` gates).

## Strongly-entangling layers — `strongly_entangling`

```
per layer:  RZ(θ) RY(θ) RZ(θ) on every qubit; CNOT at range r = 1 + (l mod (n−1))
                                                              P = 3nL
```

The circuit-centric classifier ansatz of Schuld et al. [15], with a layer-dependent
CNOT range so that correlations reach across the register quickly.

- Best raw expressibility in the set (minimum KL 0.0027) and the smallest `ε₂`
  (3.6 × 10⁻⁵ at `L = 4`, below the Haar control's own sampling floor).
- Pays for it exactly as [9] predicts: `b ≈ 1` under **both** cost localities from
  `L = 4`. Nothing is left to trade.
- The highest structural-zero fraction, 43% under a global cost. The first layer's
  leading `RZ` acts on `|0⟩` and contributes only a global phase, and the final
  layer's `RZ` gates commute with the observable. Useful to know before quoting a
  parameter count as a capacity.

## Simplified 2-design — `two_design`

```
initial:    RY(θ) on every qubit
per layer:  CZ + RY(θ) RY(θ) on even rungs, then on odd rungs
                                                P = n + 2(n−1)L
```

The brickwork ansatz used in the barren-plateau analyses of Cerezo et al. [8].

- **Expressibility saturates well above the Haar floor** at KL ≈ 0.12 and never
  improves with depth. This is not slow convergence, it is a hard ceiling: `RY` and
  `CZ` are real matrices, so the reachable states all have real amplitudes and occupy
  a measure-zero subset of Hilbert space. The gap narrows with width (0.19 at `n = 2`,
  0.077 at `n = 6`) simply because the real subspace is a relatively larger target in
  the fidelity distribution at small `N`, not because the circuit becomes complete.
  A useful reminder that expressibility is limited by the gate *alphabet* before it
  is limited by depth.
- Genuinely shallow: two CZ rungs per layer, no staircase. Its local-cost exponent
  is the second-best profile here, `b` rising from ≈ 0 at `L = 1` to 0.20 at `L = 8`.
- Zero structural nulls under a global cost, so every parameter earns its keep.

## Haar control — `haar`

Not a circuit. Exact Haar-random state vectors drawn by normalising a complex
Ginibre vector [10]. It never appears in the gradient study; its only job is to
calibrate the expressibility estimator, which is positively biased at finite sample
size. At `n = 4` with 4000 fidelity pairs the control reads KL = 0.0046 ± 0.0009
rather than 0, and that band is the honest resolution limit of every other number in
the column.

---

## Summary at 4 qubits

| family | `P(4,4)` | first `L` in the Haar band | `Q` at `L=8` | `b`, global, `L=8` | `b`, local, `L=8` |
|---|---:|---:|---:|---:|---:|
| Product | 32 | never (KL ≥ 0.19) | 0.00 | 1.51 | −0.00 |
| Sim-9 | 16 | 5 | 0.84 | 0.97 | 0.97 |
| Sim-19 | 48 | 3 | 0.82 | 1.00 | 0.35 |
| Hardware-efficient | 32 | 3 | 0.82 | 0.96 | 1.00 |
| Strongly-entangling | 48 | 3 | 0.82 | 1.00 | 0.98 |
| Simplified 2-design | 28 | never (KL ≥ 0.12) | 0.75 | 0.92 | 0.20 |
| *Haar reference* | – | – | *0.82* | – | – |

The two families that keep a usable local-cost gradient at depth, Sim-19 and the
simplified 2-design, are precisely the two whose entangling capability is still below
the Haar value at `L = 8`. That is the trade-off of [9] visible in a single table.

## Under noise

Four of the six families are also swept with a depolarising channel after every gate
(`sim19`, `hardware_efficient`, `strongly_entangling`, `two_design`). The ranking
there is unrelated to everything above. It is set by the number of noise channels a
layer contains, which is the gate count, not by expressibility or entangling power:

| family | channels per layer (`n = 4`) | decay per layer, `p = 0.01` | `p = 0.03` |
|---|---:|---:|---:|
| `two_design` | 12 | −0.37 | −0.83 |
| `hardware_efficient` | 16 | −0.50 | −1.40 |
| `sim19` | 16 | −0.53 | −1.25 |
| `strongly_entangling` | 20 | −0.63 | −1.69 |

(slope of `log₂ Var_max` against depth, local cost)

The order at `p = 0.01` follows the channel count exactly. `two_design`, the least
expressive family in the noiseless study, is the one that survives deepest under
noise: at `p = 0.03` it still clears `Var = 10⁻³` at `L = 8`, where
`strongly_entangling`, the *most* expressible family, is already gone by `L = 2`.
Cheap layers are what noise rewards. See [theory.md](theory.md) §6 and Figure 8.

## Adding a family

Write a builder taking `(p, n, L)` where `p` may carry a leading batch axis, and
register it:

```python
def _my_ansatz(p, n, L):
    for l in range(L):
        w = _view(p, l, 2 * n, 0)          # this layer's slice of the flat vector
        _rot(w, (qml.RY, qml.RZ), range(n))
        for a, b in _brick(n, l % 2):
            qml.CZ(wires=[a, b])

REGISTRY["my_ansatz"] = Ansatz(
    "my_ansatz", "My ansatz", "Author et al. 20XX",
    lambda n, L: 2 * n * L, _my_ansatz, color="#...")
```

Add the key to `configs/default.yaml` and rerun. `tests/test_circuits.py` will check
that the state stays normalised, that the declared parameter count matches what the
circuit actually consumes, and that batched gradients agree with one-at-a-time
autodifferentiation.
