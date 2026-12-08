# Annealed mean-field self-consistency for all r (item 5 of the plan).
#
# In the annealed approximation aᵢⱼ → kᵢkⱼ/(N⟨k⟩), each oscillator feels the field of the
# weighted order parameter r e^{iψ} = Σⱼ kⱼ e^{iθⱼ}/Σⱼ kⱼ:
#     θ̇ᵢ = ωᵢ + λ kᵢ r sin(ψ − θᵢ).
# In the frame rotating with the collective frequency Ω, with xᵢ = (ωᵢ − Ω)/(u kᵢ) and
# u = λr, oscillator i is locked if |xᵢ| ≤ 1, with sin(θᵢ − ψ) = xᵢ and
# cos(θᵢ − ψ) = √(1 − xᵢ²); otherwise it drifts, with time averages ⟨cos⟩ = 0 and
# ⟨sin⟩ = xᵢ − sgn(xᵢ)√(xᵢ² − 1). Self-consistency gives two equations:
#     imaginary part:  Σᵢ kᵢ ⟨sin(θᵢ − ψ)⟩ = 0          → Ω(u)
#     real part:       r = Σ_locked kᵢ √(1 − xᵢ²) / Σᵢ kᵢ → r(u)
# and λ = u / r(u). Sweeping u from "all locked" down to zero traces the whole branch
# (λ(u), r(u)), stable and unstable parts included; a branch that bends back to lower
# λ signals a discontinuous transition with hysteresis. Ω is not fixed at ⟨ω⟩: it is
# found from the imaginary part, which matters for asymmetric g(ω) such as ω = k.
# No continuum approximation for P(k) is made: the actual (kᵢ, ωᵢ) of a network are used.

"""
    drift_sin_average(x)

Time average of sin(θ − ψ) for θ̇ = Δω − a sin(θ − ψ), x = Δω/a: x if |x| ≤ 1 (locked),
x − sgn(x)√(x² − 1) otherwise (drifting).
"""
drift_sin_average(x::Real) = abs(x) ≤ 1 ? float(x) : x - sign(x) * sqrt(x^2 - 1)

"""
Stationary branch of the annealed theory, parametrized by u = λr (decreasing).
`r` is the weighted order parameter, `R` the unweighted one (|⟨e^{i(θ−ψ)}⟩| over nodes),
`Ω` the collective frequency and `f_locked` the fraction of locked oscillators.
"""
struct AnnealedBranch
    u::Vector{Float64}
    λ::Vector{Float64}
    r::Vector{Float64}
    R::Vector{Float64}
    Ω::Vector{Float64}
    f_locked::Vector{Float64}
end

# Group identical (k, ω) pairs: with ω = k there are only as many classes as degrees.
function _classes(k, ω)
    d = Dict{Tuple{Float64,Float64},Int}()
    for i in eachindex(k)
        key = (Float64(k[i]), Float64(ω[i]))
        d[key] = get(d, key, 0) + 1
    end
    ks = collect(keys(d))
    return [p[1] for p in ks], [p[2] for p in ks], [Float64(d[p]) for p in ks]
end

function _balance(Ω, u, kk, ww, nn)
    F = 0.0
    @inbounds for c in eachindex(kk)
        F += nn[c] * kk[c] * drift_sin_average((ww[c] - Ω) / (u * kk[c]))
    end
    return F
end

# Root of a continuous f nearest to x0: expand a bracket around x0, then bisect.
function _root_near(f, x0, step, lo, hi)
    f0 = f(x0)
    f0 == 0 && return x0
    δ = step
    while true
        a = max(x0 - δ, lo); b = min(x0 + δ, hi)
        fa = f(a); fb = f(b)
        # prefer the nearer side when both brackets contain a root
        if sign(fb) != sign(f0) || sign(fa) != sign(f0)
            if sign(fb) != sign(f0) && sign(fa) != sign(f0)
                lo_, hi_, flo = abs(fb) < abs(fa) ? (x0, b, f0) : (a, x0, fa)
            elseif sign(fb) != sign(f0)
                lo_, hi_, flo = x0, b, f0
            else
                lo_, hi_, flo = a, x0, fa
            end
            for _ in 1:100
                mid = (lo_ + hi_) / 2
                fm = f(mid)
                if sign(fm) == sign(flo)
                    lo_, flo = mid, fm
                else
                    hi_ = mid
                end
                hi_ - lo_ < 1e-13 * max(1.0, abs(mid)) && break
            end
            return (lo_ + hi_) / 2
        end
        (a == lo && b == hi) && error("no root of the frequency balance in [$lo, $hi]")
        δ *= 2
    end
end

"""
    annealed_branch(k, ω; nu = 800, umin_rel = 1e-4, umax_rel = 20, nlocked = 300)

Stationary synchronized branch of the annealed mean-field theory for the degrees `k` and
natural frequencies `ω` of a network (see the comment at the top of `theory.jl`).
With u_* the smallest u = λr at which all oscillators are locked, u runs over `nlocked`
log-spaced values from `umax_rel` u_* down to u_* (the fully locked part, where λ
first decreases and then may reach its minimum) and over `nu` log-spaced values from
u_* down to `umin_rel` u_* (partial locking). Ω is followed by continuation. Points
with r = 0 are dropped.
"""
function annealed_branch(k::AbstractVector, ω::AbstractVector; nu::Integer = 800,
                         umin_rel::Real = 1e-4, umax_rel::Real = 20, nlocked::Integer = 300)
    length(k) == length(ω) || throw(ArgumentError("k and ω differ in length"))
    kk, ww, nn = _classes(k, ω)
    N = sum(nn); K = sum(nn .* kk)
    Ω = sum(nn .* ww) / N
    spread = maximum(ww) - minimum(ww)
    umax = maximum(abs.(ww .- Ω) ./ kk)
    if spread == 0 || umax == 0              # identical frequencies: r = 1 for all λ
        return AnnealedBranch([Inf], [0.0], [1.0], [1.0], [Ω], [1.0])
    end
    umax *= 1 + 1e-12
    us = vcat(exp.(range(log(umax_rel * umax), log(umax); length = nlocked)),
              exp.(range(log(umax), log(umax * umin_rel); length = nu))[2:end])
    lo = minimum(ww) - spread; hi = maximum(ww) + spread
    out = AnnealedBranch(Float64[], Float64[], Float64[], Float64[], Float64[], Float64[])
    for u in us
        Ω = _root_near(x -> _balance(x, u, kk, ww, nn), Ω, 1e-9 * spread, lo, hi)
        rnum = 0.0; Re = 0.0; Im = 0.0; nl = 0.0
        @inbounds for c in eachindex(kk)
            x = (ww[c] - Ω) / (u * kk[c])
            Im += nn[c] * drift_sin_average(x)
            if abs(x) ≤ 1
                q = sqrt(1 - x^2)
                rnum += nn[c] * kk[c] * q
                Re += nn[c] * q
                nl += nn[c]
            end
        end
        r = rnum / K
        r > 0 || continue
        push!(out.u, u); push!(out.λ, u / r); push!(out.r, r)
        push!(out.R, hypot(Re, Im) / N); push!(out.Ω, Ω); push!(out.f_locked, nl / N)
    end
    return out
end

"""
    theory_thresholds(b::AnnealedBranch; r_min = 0.0)

- `λ_D`, `r_D`, `R_D`: the turning point of the upper (synchronized) branch, i.e. the first
  local minimum of λ met when following the branch from the fully locked end. This is
  where the backward branch of a hysteresis loop ends, to be compared with the simulated
  λ_D. If λ decreases monotonically along the whole branch (no turning point), it is the
  last point.
- `λ_min`, `r_min`: the smallest λ of any point with r ≥ `r_min`. For a finite network
  this can lie on the low-r tail, which is jagged: a whole degree class with ωᵢ close
  to Ω locks for any small u, a discreteness artifact of the annealed theory.
- `λ_0`, `r_0`: the end of the branch at the smallest u, near the incoherent state.
"""
function theory_thresholds(b::AnnealedBranch; r_min::Real = 0.0)
    n = length(b.λ)
    i = something(findfirst(j -> b.λ[j+1] > b.λ[j], 1:n-1), n)
    idx = findall(≥(r_min), b.r)
    jmin = idx[argmin(b.λ[idx])]
    return (λ_D = b.λ[i], r_D = b.r[i], R_D = b.R[i], λ_min = b.λ[jmin], r_min = b.r[jmin],
            λ_0 = b.λ[end], r_0 = b.r[end])
end

"""
    peron_rodrigues_lambda_c(k)

Continuum mean-field onset λ_c = 2/[π⟨k⟩P(⟨k⟩)] for ω = k (Eq. 16 of ref. [40] of the
TCC), with P(⟨k⟩) the fraction of nodes whose degree is the integer nearest to ⟨k⟩.
"""
function peron_rodrigues_lambda_c(k::AbstractVector)
    km = mean(k)
    P = count(==(round(Int, km)), k) / length(k)
    return 2 / (π * km * P)
end
