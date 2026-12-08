# ExplosiveSync.jl

Simulation code for the follow-up of Gabriel Araújo Souto's TCC (*Transições Explosivas de
Sincronização em Redes Complexas*, UFC 2026), aimed at a short paper in IJMPC: Kuramoto
oscillators on networks with natural frequency equal to the degree, ωᵢ = kᵢ
(Gómez-Gardeñes et al., PRL 106, 128701, 2011).

The package depends only on the Julia standard library (Random, Statistics, Printf).

## Installation

```julia
using Pkg
Pkg.add(url = "https://github.com/humbertocarmona/ExplosiveSync.jl")
```

## Contents

| file | what |
|---|---|
| `src/network.jl` | CSR graphs; `growth_network(N, m, α)` (Gómez-Gardeñes & Moreno family: α = 0 BA, α = 1 random), `star_graph`, `rewire` (degree-preserving double-edge swaps), `knn_by_degree`, `logbinned_pk` |
| `src/frequencies.jl` | ω = k, full and partial shuffles, ω = k on the hubs only, Pearson C |
| `src/dynamics.jl` | RK4 in the frame rotating with ⟨ω⟩, order parameters R (unweighted) and r (degree-weighted), effective frequencies, `adiabatic_sweep` |
| `src/analysis.jl` | `hysteresis`: λ_I, λ_D, width Δλ, loop area, largest jump |
| `src/theory.jl` | `annealed_branch`: annealed mean-field self-consistency for **all r** with the network's own (kᵢ, ωᵢ), both stable and unstable parts of the branch, collective frequency Ω solved for (not fixed at ⟨k⟩) |
| `src/experiments.jl` | `SweepSpec`, `run_realization`, threaded `run_ensemble`, CSV output; `run_missing` (restartable batches: runs only the seeds not yet in the summary CSV); `read_table`, `select_rows` to read the CSVs back |
| `test/runtests.jl` | 104 tests (see below) |

## Tests

```
julia --project=. -e 'using Pkg; Pkg.test()'
```

What is checked against independent results:

- the network family: edge count, simple and connected graphs, ⟨k⟩ = 2m, σ² ≈ m at α = 1,
  BA fraction P(2m) → 1/[2(2m+1)];
- rewiring keeps every degree and replaces > 90 % of the edges;
- the integrator: exact free rotation, the two-oscillator locked phase
  sin Δφ = Δω/(2λ), fourth-order convergence of RK4;
- the star graph (TCC Sec. 4.3): the locked state exists above λ_c = (k_h − 1)/(k_h + 1)
  with the predicted R, and is lost below it;
- the theory: the drift average ⟨sin⟩ = x − sgn x √(x² − 1) against quadrature; the classic
  uniform-g Kuramoto result (vertical branch at K_c = 4/π up to r = π/4); Ω = ⟨ω⟩ when all
  oscillators are locked;
- k_nn(k) on the star and ring graphs; the log-binned P(k): exact below the first bin, constant
  for uniform degrees, normalized;
- the hysteresis measures on synthetic loops; reproducibility of a seeded realization; CSV output;
  `run_missing` skips what is already written; `read_table` and `select_rows` read it back.

## License

MIT, see [LICENSE](LICENSE).
