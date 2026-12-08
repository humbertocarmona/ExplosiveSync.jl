# Ensembles of sweeps for finite-size scaling (item 1) and the null models (item 3).

"""
    SweepSpec(; N = 1000, m = 3, α = 0.0, topology = :original, freqs = :degree, q = 0.0,
              λs = 0:0.02:2.2, dt = NaN, dt_c = 1.4, t_relax = 10.0, t_measure = 10.0,
              swaps_per_edge = 10)

One experimental condition.

- `topology`: `:original` (growth network with this α) or `:rewired` (same degree
  sequence, edges randomized by `rewire`).
- `freqs`: `:degree` (ωᵢ = kᵢ), `:shuffled` (degrees permuted among nodes),
  `:partial` (fraction `q` of the nodes permuted), `:hubs` (ωᵢ = kᵢ for the fraction
  `q` of largest-degree nodes, power-law frequencies for the others).
- `dt = NaN` means `suggest_dt(sys, maximum(λs); c = dt_c)`, which shrinks with kmax.

The defaults are the protocol of Fig. 4.3 of the TCC.
"""
Base.@kwdef struct SweepSpec
    N::Int = 1000
    m::Int = 3
    α::Float64 = 0.0
    topology::Symbol = :original
    freqs::Symbol = :degree
    q::Float64 = 0.0
    λs::Vector{Float64} = collect(0.0:0.02:2.2)
    dt::Float64 = NaN
    dt_c::Float64 = 1.4
    t_relax::Float64 = 10.0
    t_measure::Float64 = 10.0
    swaps_per_edge::Float64 = 10.0
end

"""
    respec(spec; kw...)

Copy of `spec` with the fields in `kw` replaced, e.g. `respec(spec; N = 3000)`.
"""
function respec(spec::SweepSpec; kw...)
    names = fieldnames(SweepSpec)
    old = NamedTuple{names}(Tuple(getfield(spec, f) for f in names))
    return SweepSpec(; merge(old, values(kw))...)
end

"""
    build_system(spec, rng) -> (sys, g)

Network and frequencies of one realization of `spec`. Rewired networks that came out
disconnected are redrawn.
"""
function build_system(spec::SweepSpec, rng::AbstractRNG)
    g = growth_network(spec.N, spec.m, spec.α; rng)
    if spec.topology === :rewired
        g0 = g
        for _ in 1:100
            g = rewire(g0; swaps_per_edge = spec.swaps_per_edge, rng)
            is_connected(g) && break
        end
    elseif spec.topology !== :original
        throw(ArgumentError("unknown topology $(spec.topology)"))
    end
    k = degree_frequencies(g)
    ω = spec.freqs === :degree   ? k :
        spec.freqs === :shuffled ? shuffle_frequencies(k; rng) :
        spec.freqs === :partial  ? partial_shuffle(k, spec.q; rng) :
        spec.freqs === :hubs     ? hub_frequencies(g, spec.q; rng) :
        throw(ArgumentError("unknown freqs $(spec.freqs)"))
    return KuramotoSystem(g, ω), g
end

"""
    run_realization(spec, seed; effective_frequencies = false, threshold = 0.5)

Build one realization (network, frequencies and initial phases from `Xoshiro(seed)`),
sweep it, and return a NamedTuple with the spec, the seed, network statistics, the
Pearson correlation C, the time step, the `SweepResult` and the hysteresis measures
for R and r.
"""
function run_realization(spec::SweepSpec, seed::Integer; effective_frequencies::Bool = false,
                         threshold::Real = 0.5)
    rng = Xoshiro(seed)
    sys, g = build_system(spec, rng)
    dt = isnan(spec.dt) ? suggest_dt(sys, maximum(spec.λs); c = spec.dt_c) : spec.dt
    sw = adiabatic_sweep(sys, spec.λs; dt, t_relax = spec.t_relax, t_measure = spec.t_measure,
                         rng, effective_frequencies)
    k = degrees(g)
    return (spec = spec, seed = seed, kmean = mean(k), k2mean = mean(abs2, k), kmax = maximum(k),
            C = pearson(k, sys.ω), dt = dt, sweep = sw,
            hR = hysteresis(sw; threshold, which = :R), hr = hysteresis(sw; threshold, which = :r))
end

"""
    run_ensemble(spec, seeds; threaded = true, kwargs...)

`run_realization` for every seed, in parallel over Julia threads (start Julia with
`-t auto`). Results are returned in the order of `seeds`.
"""
function run_ensemble(spec::SweepSpec, seeds::AbstractVector{<:Integer}; threaded::Bool = true, kwargs...)
    out = Vector{Any}(undef, length(seeds))
    if threaded
        Threads.@threads :dynamic for i in eachindex(seeds)
            out[i] = run_realization(spec, seeds[i]; kwargs...)
        end
    else
        for i in eachindex(seeds)
            out[i] = run_realization(spec, seeds[i]; kwargs...)
        end
    end
    return [o for o in out]
end

const SUMMARY_HEADER = ["N", "m", "alpha", "topology", "freqs", "q", "seed", "kmean", "k2mean",
    "kmax", "C", "dt", "dlambda", "t_relax", "t_measure",
    "lambda_I_R", "lambda_D_R", "width_R", "area_R", "jump_R", "lambda_jump_R",
    "lambda_I_r", "lambda_D_r", "width_r", "area_r", "jump_r", "lambda_jump_r"]

_row(res) = (s = res.spec; [s.N, s.m, s.α, s.topology, s.freqs, s.q, res.seed, res.kmean,
    res.k2mean, res.kmax, res.C, res.dt, length(s.λs) > 1 ? s.λs[2] - s.λs[1] : 0.0,
    s.t_relax, s.t_measure,
    res.hR.λ_I, res.hR.λ_D, res.hR.Δλ, res.hR.area, res.hR.jump, res.hR.λ_jump,
    res.hr.λ_I, res.hr.λ_D, res.hr.Δλ, res.hr.area, res.hr.jump, res.hr.λ_jump])

function _write_rows(path, header, rows; append::Bool)
    newfile = !append || !isfile(path) || filesize(path) == 0
    open(path, append ? "a" : "w") do io
        newfile && println(io, join(header, ","))
        for row in rows
            println(io, join(row, ","))
        end
    end
    return path
end

"""
    write_summary_csv(path, results; append = true)

One row per realization with the spec, network statistics and hysteresis measures
(`width_*` is Δλ = λ_I − λ_D). Appends, writing the header only to a new file.
"""
write_summary_csv(path::AbstractString, results; append::Bool = true) =
    _write_rows(path, SUMMARY_HEADER, (_row(r) for r in results); append)

"""
    write_curves_csv(path, results; append = true)

Long format: one row per realization and coupling, with R and r on both branches.
"""
function write_curves_csv(path::AbstractString, results; append::Bool = true)
    header = ["N", "alpha", "topology", "freqs", "q", "seed", "lambda", "R_up", "R_down", "r_up", "r_down"]
    rows = (begin
                s = res.spec; sw = res.sweep
                [s.N, s.α, s.topology, s.freqs, s.q, res.seed, sw.λ[i], sw.R_up[i], sw.R_down[i],
                 sw.r_up[i], sw.r_down[i]]
            end for res in results for i in eachindex(res.sweep.λ))
    return _write_rows(path, header, rows; append)
end

# ------------------------------------------------------------------ restartable runs

# Columns of SUMMARY_HEADER that identify a realization, and their values for (spec, seed),
# written exactly as `_write_rows` writes them (`string` of each field).
const KEY_COLUMNS = ["N", "alpha", "topology", "freqs", "q", "seed"]
_key(spec::SweepSpec, seed) = string.([spec.N, spec.α, spec.topology, spec.freqs, spec.q, seed])

"""
    done_keys(path, cols = KEY_COLUMNS) -> Set{Vector{String}}

Values of the columns `cols` (by header name) of the rows already in a summary CSV. Empty if
the file does not exist.
"""
function done_keys(path::AbstractString, cols::Vector{String} = KEY_COLUMNS)
    s = Set{Vector{String}}()
    isfile(path) || return s
    lines = readlines(path)
    isempty(lines) && return s
    header = split(lines[1], ",")
    idx = [something(findfirst(==(c), header), 0) for c in cols]
    any(iszero, idx) && error("$path has no column(s) $(cols[iszero.(idx)])")
    for l in lines[2:end]
        isempty(l) && continue
        push!(s, String.(split(l, ",")[idx]))
    end
    return s
end

"""
    run_missing(spec, seeds, summary, curves; chunk = Threads.nthreads(), verbose = true)

Run the seeds of `spec` that are not yet in the summary CSV `summary`, `chunk` at a time
with `run_ensemble`, appending each chunk to `summary` and to the curve CSV `curves` as soon
as it finishes. A long batch can therefore be stopped and restarted without losing or
repeating realizations. Returns the number of realizations run.
"""
function run_missing(spec::SweepSpec, seeds, summary::AbstractString, curves::AbstractString;
                     chunk::Integer = Threads.nthreads(), verbose::Bool = true)
    done = done_keys(summary)
    todo = [s for s in seeds if !(_key(spec, s) in done)]
    for part in Iterators.partition(todo, max(1, chunk))
        t = @elapsed res = run_ensemble(spec, collect(part))
        write_summary_csv(summary, res); write_curves_csv(curves, res)
        if verbose
            Δ = [r.hR.Δλ for r in res]
            @printf("N = %6d α = %.2f %-8s %-8s q = %.2f seeds %s: %.0f s, Δλ(R) = %s\n", spec.N,
                    spec.α, spec.topology, spec.freqs, spec.q, string(extrema(part)), t,
                    join((@sprintf("%.2f", d) for d in Δ), " "))
            flush(stdout)
        end
    end
    return length(todo)
end

# ------------------------------------------------------------------ reading the CSV output

"""
    read_table(paths...) -> Dict{String, Vector{String}}

Read CSV files written by this package (or the scripts) into a table of string columns,
keyed by header name. Several files with the same header are concatenated; paths that do
not exist are skipped, and it is an error if none exists. Parse numeric columns with e.g.
`parse.(Float64, t["lambda"])`.
"""
function read_table(paths::AbstractString...)
    t = nothing
    for p in paths
        isfile(p) || continue
        lines = filter(!isempty, readlines(p))
        header = split(lines[1], ",")
        u = Dict(String(h) => String[] for h in header)
        for l in lines[2:end], (h, v) in zip(header, split(l, ","))
            push!(u[h], v)
        end
        if t === nothing
            t = u
        else
            keys(u) == keys(t) || error("$p: header differs from the previous files")
            for (h, v) in u
                append!(t[h], v)
            end
        end
    end
    t === nothing && error("none of the files exists: $(join(paths, ", "))")
    return t
end

"""
    select_rows(t, col => value, ...)

Rows of the table `t` (from `read_table`) whose columns equal the given values, compared as
written in the file: `select_rows(t, "alpha" => 0.0, "freqs" => :degree, "seed" => 1)`.
"""
function select_rows(t::AbstractDict, crit::Pair...)
    n = length(first(values(t)))
    idx = [i for i in 1:n if all(t[c][i] == string(v) for (c, v) in crit)]
    return Dict(k => v[idx] for (k, v) in t)
end
