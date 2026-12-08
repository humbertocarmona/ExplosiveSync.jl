# Kuramoto dynamics on a network, integrated by fourth-order Runge–Kutta in the frame
# rotating with Ω₀ (default ⟨ω⟩):  φ̇ᵢ = (ωᵢ − Ω₀) + λ Σⱼ aᵢⱼ sin(φⱼ − φᵢ),  Eq. (4.3).

"""
    KuramotoSystem(g, ω; Ω0 = mean(ω))

Network, natural frequencies and the frequency Ω₀ of the rotating frame. Phases are
integrated as φᵢ = θᵢ − Ω₀t, which leaves |order parameter| unchanged.
"""
struct KuramotoSystem
    g::Network
    ω::Vector{Float64}
    ν::Vector{Float64}       # ω − Ω₀
    k::Vector{Float64}       # degrees, as weights of r
    Ω0::Float64
end

function KuramotoSystem(g::Network, ω::AbstractVector{<:Real}; Ω0::Real = mean(ω))
    length(ω) == nv(g) || throw(ArgumentError("length(ω) ≠ N"))
    ωf = Float64.(ω)
    return KuramotoSystem(g, ωf, ωf .- Ω0, Float64.(degrees(g)), Float64(Ω0))
end

"Preallocated buffers for `rk4_step!`."
struct Workspace
    s::Vector{Float64}
    c::Vector{Float64}
    k1::Vector{Float64}
    k2::Vector{Float64}
    k3::Vector{Float64}
    k4::Vector{Float64}
    tmp::Vector{Float64}
end
Workspace(N::Integer) = Workspace((zeros(N) for _ in 1:7)...)

"""
    rhs!(dφ, φ, sys, λ, ws)

Right-hand side. Uses sin(φⱼ − φᵢ) = sin φⱼ cos φᵢ − cos φⱼ sin φᵢ, so each evaluation
costs N `sincos` calls and 2E additions.
"""
function rhs!(dφ::Vector{Float64}, φ::Vector{Float64}, sys::KuramotoSystem, λ::Float64, ws::Workspace)
    s, c = ws.s, ws.c
    off, nb, ν = sys.g.offsets, sys.g.neighbors, sys.ν
    @inbounds for i in eachindex(φ)
        s[i], c[i] = sincos(φ[i])
    end
    @inbounds for i in eachindex(φ)
        S = 0.0; C = 0.0
        for p in off[i]:off[i+1]-1
            j = nb[p]
            S += s[j]; C += c[j]
        end
        dφ[i] = ν[i] + λ * (c[i] * S - s[i] * C)
    end
    return dφ
end

"One RK4 step of size `dt`, in place."
function rk4_step!(φ::Vector{Float64}, sys::KuramotoSystem, λ::Float64, dt::Float64, ws::Workspace)
    k1, k2, k3, k4, tmp = ws.k1, ws.k2, ws.k3, ws.k4, ws.tmp
    h2 = dt / 2
    rhs!(k1, φ, sys, λ, ws)
    @inbounds @simd for i in eachindex(φ); tmp[i] = φ[i] + h2 * k1[i]; end
    rhs!(k2, tmp, sys, λ, ws)
    @inbounds @simd for i in eachindex(φ); tmp[i] = φ[i] + h2 * k2[i]; end
    rhs!(k3, tmp, sys, λ, ws)
    @inbounds @simd for i in eachindex(φ); tmp[i] = φ[i] + dt * k3[i]; end
    rhs!(k4, tmp, sys, λ, ws)
    h6 = dt / 6
    @inbounds @simd for i in eachindex(φ)
        φ[i] += h6 * (k1[i] + 2k2[i] + 2k3[i] + k4[i])
    end
    return φ
end

"""
    order_parameters(φ, k) -> (R, r)

Unweighted R = |Σ e^{iφ}|/N, Eq. (3.10) of the TCC, and degree-weighted
r = |Σ kᵢ e^{iφᵢ}|/Σ kᵢ, Eq. (3.9).
"""
function order_parameters(φ::AbstractVector, k::AbstractVector)
    X = 0.0; Y = 0.0; Xw = 0.0; Yw = 0.0; K = 0.0
    @inbounds for i in eachindex(φ)
        s, c = sincos(φ[i])
        X += c; Y += s
        Xw += k[i] * c; Yw += k[i] * s; K += k[i]
    end
    return hypot(X, Y) / length(φ), hypot(Xw, Yw) / K
end

"Integrate for a time `T` without measuring."
function relax!(φ, sys::KuramotoSystem, λ::Real, T::Real, dt::Real, ws::Workspace)
    for _ in 1:round(Int, T / dt)
        rk4_step!(φ, sys, Float64(λ), Float64(dt), ws)
    end
    return φ
end

"""
    measure!(φ, sys, λ, T, dt, ws; sample_dt = 0.1, ωeff = nothing) -> (R, r)

Integrate for a time `T` and return the time averages of R and r, sampled every
`sample_dt`. If a vector `ωeff` is given, fill it with the effective frequencies
ω̃ᵢ = [θᵢ(t+T) − θᵢ(t)]/T, Eq. (4.4), in the laboratory frame.
"""
function measure!(φ, sys::KuramotoSystem, λ::Real, T::Real, dt::Real, ws::Workspace;
                  sample_dt::Real = 0.1, ωeff::Union{Nothing,AbstractVector} = nothing)
    nsteps = max(1, round(Int, T / dt))
    every = max(1, round(Int, sample_dt / dt))
    ωeff === nothing || (ωeff .= φ)
    Rsum = 0.0; rsum = 0.0; n = 0
    for step in 1:nsteps
        rk4_step!(φ, sys, Float64(λ), Float64(dt), ws)
        if step % every == 0
            R, r = order_parameters(φ, sys.k)
            Rsum += R; rsum += r; n += 1
        end
    end
    if ωeff !== nothing
        Tactual = nsteps * dt
        @. ωeff = (φ - ωeff) / Tactual + sys.Ω0
    end
    return Rsum / n, rsum / n
end

"""
    suggest_dt(sys, λmax; c = 1.4)

Time step c / max(maxᵢ|ωᵢ − Ω₀|, λmax kmax). The fastest time scales are the detuning of
the hubs and the coupling λk of the hubs. With c = 1.4 it gives ≈ 0.008 for the
N = 1000, m = 3 BA networks of the TCC (λmax = 2.2), the step Gabriel used.
"""
function suggest_dt(sys::KuramotoSystem, λmax::Real; c::Real = 1.4)
    scale = max(maximum(abs, sys.ν), λmax * maximum(sys.k))
    return c / scale
end

"""
Result of an adiabatic sweep. `R_down[i]` and `r_down[i]` refer to `λ[i]` (ascending
order) although they were computed with λ decreasing. `ωeff_up`/`ωeff_down` are N × nλ
matrices of effective frequencies, or `nothing`.
"""
struct SweepResult
    λ::Vector{Float64}
    R_up::Vector{Float64}
    R_down::Vector{Float64}
    r_up::Vector{Float64}
    r_down::Vector{Float64}
    ωeff_up::Union{Nothing,Matrix{Float64}}
    ωeff_down::Union{Nothing,Matrix{Float64}}
end

"""
    adiabatic_sweep(sys, λs; dt, t_relax = 10, t_measure = 10, sample_dt = 0.1,
                    rng, φ0 = nothing, effective_frequencies = false)

Forward sweep over the ascending couplings `λs`, then backward over the same values,
each value starting from the final state of the previous one (Sec. 4.2 of the TCC). At
each λ the system relaxes for `t_relax` and R, r are time-averaged over `t_measure`.
The initial phases are uniform in [0, 2π) unless `φ0` is given.
"""
function adiabatic_sweep(sys::KuramotoSystem, λs::AbstractVector{<:Real};
                         dt::Real = suggest_dt(sys, maximum(λs)),
                         t_relax::Real = 10.0, t_measure::Real = 10.0,
                         sample_dt::Real = 0.1,
                         rng::AbstractRNG = Random.default_rng(),
                         φ0::Union{Nothing,AbstractVector} = nothing,
                         effective_frequencies::Bool = false)
    issorted(λs) || throw(ArgumentError("λs must be ascending"))
    N = nv(sys.g)
    nλ = length(λs)
    φ = φ0 === nothing ? 2π .* rand(rng, N) : Float64.(collect(φ0))
    ws = Workspace(N)
    R_up = zeros(nλ); r_up = zeros(nλ); R_dn = zeros(nλ); r_dn = zeros(nλ)
    W_up = effective_frequencies ? zeros(N, nλ) : nothing
    W_dn = effective_frequencies ? zeros(N, nλ) : nothing
    for (i, λ) in enumerate(λs)
        relax!(φ, sys, λ, t_relax, dt, ws)
        R_up[i], r_up[i] = measure!(φ, sys, λ, t_measure, dt, ws; sample_dt,
                                    ωeff = effective_frequencies ? view(W_up, :, i) : nothing)
    end
    for i in nλ:-1:1
        λ = λs[i]
        relax!(φ, sys, λ, t_relax, dt, ws)
        R_dn[i], r_dn[i] = measure!(φ, sys, λ, t_measure, dt, ws; sample_dt,
                                    ωeff = effective_frequencies ? view(W_dn, :, i) : nothing)
    end
    return SweepResult(Float64.(collect(λs)), R_up, R_dn, r_up, r_dn, W_up, W_dn)
end
