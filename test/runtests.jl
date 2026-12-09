using ExplosiveSync
using Random
using Statistics
using Test

@testset "ExplosiveSync" begin

@testset "Network container" begin
    g = Network(4, [1, 2, 3], [2, 3, 1])          # triangle + isolated node
    @test nv(g) == 4 && ne(g) == 3
    @test degrees(g) == [2, 2, 2, 0]
    @test collect(neighbors(g, 1)) == [2, 3]
    @test is_simple(g)
    @test !is_connected(g)
    src, dst = edge_list(g)
    @test all(src .< dst) && length(src) == 3
    @test !is_simple(Network(2, [1, 1], [2, 2]))   # double edge
    @test !is_simple(Network(1, [1], [1]))          # self-loop
end

@testset "growth_network" begin
    rng = Xoshiro(1)
    N, m = 2000, 3
    for α in (0.0, 0.5, 1.0)
        g = growth_network(N, m, α; rng)
        k = degrees(g)
        @test nv(g) == N
        @test ne(g) == m * (m + 1) ÷ 2 + (N - m - 1) * m
        @test sum(k) == 2ne(g)
        @test minimum(k) ≥ m
        @test is_simple(g)
        @test ExplosiveSync.largest_component_fraction(g) > 0.99
        @test isapprox(mean(k), 2m; atol = 0.01)
    end
    # heterogeneity increases as α decreases (TCC Fig. 4.1: σ² ≈ 3 at α = 1, ≈ 51 at α = 0)
    v(α) = mean(var(degrees(growth_network(1000, 3, α; rng = Xoshiro(s)))) for s in 1:20)
    v1, v0 = v(1.0), v(0.0)
    @test 2.3 < v1 < 3.5
    @test v0 > 30
    # BA fraction of nodes with k = 2m tends to 1/[2(2m+1)] (TCC Eq. 2.20 → 0.071 for m = 3)
    fk = mean(count(==(6), degrees(ba_network(5000, 3; rng = Xoshiro(s)))) / 5000 for s in 1:10)
    @test isapprox(fk, 1 / 14; atol = 0.01)
    @test_throws ArgumentError growth_network(3, 3, 0.0)
end

@testset "rewire preserves degrees" begin
    g = ba_network(1000, 3; rng = Xoshiro(2))
    h = rewire(g; swaps_per_edge = 10, rng = Xoshiro(3))
    @test degrees(h) == degrees(g)
    @test ne(h) == ne(g)
    @test is_simple(h)
    E0 = Set(zip(edge_list(g)...)); E1 = Set(zip(edge_list(h)...))
    @test length(intersect(E0, E1)) / length(E0) < 0.1     # almost all edges replaced
end

@testset "frequencies" begin
    rng = Xoshiro(4)
    g = ba_network(1000, 3; rng)
    k = degree_frequencies(g)
    @test pearson(k, k) ≈ 1
    s = shuffle_frequencies(k; rng)
    @test sort(s) == sort(k)
    @test abs(pearson(k, s)) < 0.15
    @test partial_shuffle(k, 0.0; rng) == k
    p = partial_shuffle(k, 1.0; rng)
    @test sort(p) == sort(k)
    Cs = [pearson(k, partial_shuffle(k, q; rng = Xoshiro(5))) for q in (0.25, 0.5, 0.75)]
    @test issorted(Cs; rev = true) && all(0 .< Cs .< 1)
    ωp = powerlaw_frequencies(200_000, 3; rng)
    @test minimum(ωp) ≥ 3
    @test isapprox(median(ωp), 3 * sqrt(2); rtol = 0.02)     # CDF 1 − (m/ω)²
    h = hub_frequencies(g, 0.1; rng)
    top = sortperm(degrees(g); rev = true)[1:100]
    @test h[top] == k[top]
    @test 0.4 < pearson(k, h) < 1
end

@testset "integrator" begin
    # free rotation is exact
    g = Network(3, Int[], Int[])
    sys = KuramotoSystem(g, [1.0, 2.0, 4.0])
    φ = [0.1, 0.2, 0.3]
    relax!(φ, sys, 0.0, 1.0, 0.01, Workspace(3))
    @test φ ≈ [0.1, 0.2, 0.3] .+ ([1.0, 2.0, 4.0] .- 7 / 3)
    # two coupled oscillators lock with sin(φ₂ − φ₁) = (ω₂ − ω₁)/(2λ)
    g2 = Network(2, [1], [2])
    sys2 = KuramotoSystem(g2, [1.0, 1.5])
    φ2 = [0.0, 2.0]
    relax!(φ2, sys2, 0.5, 60.0, 0.01, Workspace(2))
    @test sin(φ2[2] - φ2[1]) ≈ 0.5 atol = 1e-8
    # RK4 is fourth order: error ratio ≈ 16 when dt is halved
    function endstate(dt)
        ψ = [0.0, 2.0]; relax!(ψ, sys2, 0.3, 2.0, dt, Workspace(2)); ψ
    end
    ref = endstate(1e-4)
    e1 = maximum(abs, endstate(0.1) .- ref); e2 = maximum(abs, endstate(0.05) .- ref)
    @test 12 < e1 / e2 < 20
    # order parameters
    @test all(order_parameters(fill(0.7, 10), ones(10)) .≈ 1)
    R, r = order_parameters(2π .* (0:9) ./ 10, ones(10))
    @test R < 1e-12 && r < 1e-12
end

@testset "star graph (TCC Sec. 4.3)" begin
    kh = 10
    g = star_graph(kh)
    sys = KuramotoSystem(g, degree_frequencies(g))
    Ω = 2kh / (kh + 1)
    λc = (kh - 1) / (kh + 1)                              # Eq. (4.10)
    @test sys.Ω0 ≈ Ω
    ws = Workspace(kh + 1)
    # above λc, the locked state is stable: started from it, everything rotates at Ω
    # with sin(φc − φj) = (Ω − 1)/λ
    λ = 1.0
    φ = zeros(kh + 1)
    relax!(φ, sys, λ, 200.0, 0.01, ws)
    ωe = zeros(kh + 1)
    measure!(φ, sys, λ, 50.0, 0.01, ws; ωeff = ωe)
    @test all(isapprox.(ωe, Ω; atol = 1e-6))
    δ = asin((Ω - 1) / λ)
    Rpred = abs(1 + kh * exp(-im * δ)) / (kh + 1)
    @test order_parameters(φ, sys.k)[1] ≈ Rpred atol = 1e-6
    # below λc the locked state does not exist: started from it, the leaves unlock
    φ = zeros(kh + 1)
    relax!(φ, sys, 0.9λc, 200.0, 0.01, ws)
    measure!(φ, sys, 0.9λc, 100.0, 0.01, ws; ωeff = ωe)
    @test maximum(ωe) - minimum(ωe) > 0.1
end

@testset "hysteresis measures" begin
    λ = collect(0.0:0.1:1.0)
    up = [0, 0, 0, 0, 0, 0, 0.8, 0.85, 0.9, 0.92, 0.95]
    dn = [0, 0, 0, 0.7, 0.75, 0.78, 0.8, 0.85, 0.9, 0.92, 0.95]
    sw = SweepResult(λ, up, dn, up, dn, nothing, nothing)
    h = hysteresis(sw; threshold = 0.5)
    @test h.λ_I ≈ 0.6 && h.λ_D ≈ 0.3 && h.Δλ ≈ 0.3
    @test h.jump ≈ 0.8 && h.λ_jump ≈ 0.6
    @test h.area ≈ 0.1 * (0.35 + 0.725 + 0.765 + 0.39)
    sw2 = SweepResult(λ, up, up, up, up, nothing, nothing)
    @test hysteresis(sw2).Δλ == 0 && hysteresis(sw2).area == 0
    sw3 = SweepResult(λ, zeros(11), zeros(11), zeros(11), zeros(11), nothing, nothing)
    @test isnan(hysteresis(sw3).λ_I) && isnan(hysteresis(sw3).λ_D)
    # forward never synchronizes inside the window; the backward sweep starts incoherent at
    # λmax and jumps one step later: λ_I is censored (NaN), λ_D is still the lower end
    dn4 = [0, 0, 0, 0.7, 0.75, 0.78, 0.8, 0.85, 0.9, 0.92, 0.05]
    sw4 = SweepResult(λ, zeros(11), dn4, zeros(11), dn4, nothing, nothing)
    h4 = hysteresis(sw4)
    @test isnan(h4.λ_I) && h4.λ_D ≈ 0.3 && isnan(h4.Δλ)
    # synchronized over the whole backward sweep
    sw5 = SweepResult(λ, up, fill(0.9, 11), up, fill(0.9, 11), nothing, nothing)
    @test hysteresis(sw5).λ_D == 0.0
end

@testset "annealed theory" begin
    # drift average against direct quadrature over the stationary density ∝ 1/|θ̇|
    for x in (-3.0, -1.2, 1.05, 2.0, 5.0)
        θ = range(0, 2π; length = 200_001)[1:end-1]
        w = 1 ./ abs.(x .- sin.(θ))
        @test drift_sin_average(x) ≈ sum(sin.(θ) .* w) / sum(w) rtol = 1e-4
    end
    @test drift_sin_average(0.3) == 0.3
    # classic Kuramoto with uniform g on [−1, 1]: vertical branch at Kc = 4/π up to r = π/4
    ω = collect(range(-1, 1; length = 20_001))
    b = annealed_branch(ones(length(ω)), ω; umin_rel = 1e-2)
    t = theory_thresholds(b)
    @test t.λ_D ≈ 4 / π rtol = 2e-3
    @test all(abs.(b.Ω) .< 1e-8)
    i = findfirst(<(π / 4 - 0.01), b.r)
    @test b.λ[i] ≈ 4 / π rtol = 2e-3
    # all-locked end of the branch: Ω = ⟨ω⟩ and λ large
    g = ba_network(1000, 3; rng = Xoshiro(8))
    k = degree_frequencies(g)
    bb = annealed_branch(k, k)
    @test bb.Ω[1] ≈ mean(k) rtol = 1e-6
    @test bb.f_locked[1] == 1
    @test bb.λ[1] > 10 && bb.r[1] > 0.95
    @test all(0 .< bb.r .≤ 1) && all(0 .< bb.R .≤ 1)
    # ω = k on BA: the branch bends back (λ_D below the end of the branch at small r)
    tt = theory_thresholds(bb)
    @test tt.r_D > 0.5 && tt.λ_D < bb.λ[1]                 # turning point of the upper branch
    @test 1.3 < tt.λ_D < 1.5 && tt.λ_min ≤ tt.λ_D
    # identical frequencies: fully synchronized at any coupling
    @test annealed_branch([3, 3, 3], [1.0, 1.0, 1.0]).r == [1.0]
    @test peron_rodrigues_lambda_c(vcat(fill(6, 20), fill(3, 60), fill(15, 20))) ≈ 2 / (π * 6 * 0.2)
end

@testset "network measures" begin
    ks, kn, n = knn_by_degree(star_graph(7))       # leaves see the hub, the hub sees leaves
    @test ks == [1, 7] && kn ≈ [7, 1] && n == [7, 1]
    g = Network(6, collect(1:6), [2:6; 1])          # ring: k = 2 everywhere
    ks, kn, n = knn_by_degree(g)
    @test ks == [2] && kn ≈ [2] && n == [6]
    k = [1, 1, 2, 3, 3, 3]                          # below kmin_bin: exact P(k)
    x, P = logbinned_pk(k)
    @test x == [1, 2, 3] && P ≈ [2, 1, 3] ./ 6
    k = collect(10:99)                              # uniform: density 1/90 in every full bin
    x, P = logbinned_pk(k)                          # (the last bin runs past k = 99)
    @test all(P[1:end-1] .≈ 1 / 90) && P[end] < 1 / 90 && issorted(x) && x[1] ≈ sqrt(10 * 12)
    k = degrees(ba_network(2000, 3; rng = Xoshiro(3)))
    x, P = logbinned_pk(k; factor = 1.5)            # normalization, reconstructing bin widths
    w = Float64[]; lo = 10
    while lo ≤ maximum(k)
        hi = max(lo + 1, ceil(Int, 1.5lo)); any(lo .≤ k .< hi) && push!(w, hi - lo); lo = hi
    end
    @test sum(P[x .< 10]) + sum(P[x .≥ 10] .* w) ≈ 1
end

@testset "experiments" begin
    spec = SweepSpec(N = 200, m = 3, α = 0.0, λs = collect(0.0:0.25:1.0), t_relax = 1.0,
                     t_measure = 1.0)
    s3 = respec(spec; N = 300, α = 0.5)
    @test s3.N == 300 && s3.α == 0.5 && s3.λs == spec.λs && spec.N == 200
    a = run_realization(spec, 11)
    b = run_realization(spec, 11)
    @test a.sweep.R_up == b.sweep.R_up && a.sweep.R_down == b.sweep.R_down
    @test a.C ≈ 1
    s2 = SweepSpec(N = 200, topology = :rewired, freqs = :shuffled, λs = [0.0, 0.5],
                   t_relax = 0.5, t_measure = 0.5)
    c = run_realization(s2, 12)
    @test abs(c.C) < 0.3
    res = run_ensemble(spec, [1, 2]; threaded = true)
    @test length(res) == 2
    dir = mktempdir()
    p = write_summary_csv(joinpath(dir, "s.csv"), res)
    write_summary_csv(p, res)                           # append without a second header
    lines = readlines(p)
    @test length(lines) == 5 && startswith(lines[1], "N,m,alpha")
    q = write_curves_csv(joinpath(dir, "c.csv"), res)
    @test length(readlines(q)) == 1 + 2 * length(spec.λs)
    # restartable runs: what is in the summary is not run again
    sp, cp = joinpath(dir, "rs.csv"), joinpath(dir, "rc.csv")
    @test run_missing(spec, [1, 2], sp, cp; verbose = false) == 2
    @test run_missing(spec, [1, 2, 3], sp, cp; verbose = false) == 1
    @test run_missing(spec, [1, 2, 3], sp, cp; verbose = false) == 0
    @test run_missing(respec(spec; q = 0.5), [1], sp, cp; verbose = false) == 1
    @test length(done_keys(sp)) == 4
    @test_throws ErrorException done_keys(sp, ["nope"])
    # reading back
    t = read_table(sp)
    @test length(t["seed"]) == 4 && t["seed"][1:3] == ["1", "2", "3"]
    @test t["width_R"][1:2] == string.([r.hR.Δλ for r in res])     # seeded: same as run_ensemble
    u = read_table(sp, joinpath(dir, "missing.csv"), p)  # skips missing, concatenates
    @test length(u["seed"]) == 4 + 4
    @test_throws ErrorException read_table(joinpath(dir, "missing.csv"))
    @test_throws ErrorException read_table(sp, q)       # different header
    c = read_table(cp)
    s1 = select_rows(c, "seed" => 1, "q" => 0.0, "freqs" => :degree)
    @test parse.(Float64, s1["lambda"]) == spec.λs
    @test parse.(Float64, s1["R_up"]) ≈ res[1].sweep.R_up
    @test isempty(select_rows(c, "seed" => 99)["lambda"])
end

end
