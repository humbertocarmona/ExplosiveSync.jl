"""
    ExplosiveSync

Kuramoto oscillators on complex networks with natural frequencies correlated with the
degrees (ωᵢ = kᵢ), following Gómez-Gardeñes et al., PRL 106, 128701 (2011).

Contents:
- `Network`, `growth_network` (the α-family of Gómez-Gardeñes & Moreno, interpolating
  random graph (α = 1) and Barabási–Albert (α = 0)), `star_graph`, `rewire`
  (degree-preserving double-edge swaps, the topological null model), `knn_by_degree`,
  `logbinned_pk`;
- frequency assignments: `degree_frequencies`, `shuffle_frequencies`, `partial_shuffle`,
  `hub_frequencies`, `pearson`;
- dynamics: RK4 in the frame rotating with ⟨ω⟩, `adiabatic_sweep`;
- analysis: `hysteresis` (forward/backward thresholds, loop width and area, jump);
- theory: `annealed_branch`, the annealed mean-field self-consistency for all r, which
  gives both stationary branches for the actual degree sequence;
- experiments: `SweepSpec`, `run_realization`, `run_ensemble`, CSV output,
  `run_missing` (restartable batches) and `read_table`/`select_rows` to read the CSVs back.
"""
module ExplosiveSync

using Random
using Statistics
using Printf

export Network, nv, ne, degrees, neighbors, edge_list, is_simple, is_connected,
       knn_by_degree, logbinned_pk,
       growth_network, ba_network, star_graph, rewire,
       degree_frequencies, shuffle_frequencies, partial_shuffle, powerlaw_frequencies,
       hub_frequencies, pearson,
       KuramotoSystem, Workspace, rhs!, rk4_step!, order_parameters, relax!, measure!,
       suggest_dt, SweepResult, adiabatic_sweep,
       hysteresis,
       drift_sin_average, annealed_branch, AnnealedBranch, peron_rodrigues_lambda_c,
       theory_thresholds,
       SweepSpec, respec, build_system, run_realization, run_ensemble, write_summary_csv,
       write_curves_csv, done_keys, run_missing, read_table, select_rows

include("network.jl")
include("frequencies.jl")
include("dynamics.jl")
include("analysis.jl")
include("theory.jl")
include("experiments.jl")

end
