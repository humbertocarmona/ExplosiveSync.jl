# Hysteresis measures of an adiabatic sweep.

"""
    hysteresis(sw; threshold = 0.5, which = :R)

Measures of the loop of a `SweepResult`, using the order parameter `which` (`:R`,
unweighted, or `:r`, degree-weighted):

- `λ_I`: first λ of the forward branch with order parameter ≥ `threshold`;
- `λ_D`: smallest λ above which the backward branch stays ≥ `threshold`;
- `Δλ = λ_I − λ_D` (≈ 0 within one increment for a reversible transition);
- `area`: ∫ (backward − forward) dλ (trapezoidal), less sensitive to the threshold;
- `jump`, `λ_jump`: largest increase of the forward branch between consecutive
  couplings, and the coupling where it ends.

Thresholds that are never reached are `NaN`.
"""
function hysteresis(sw::SweepResult; threshold::Real = 0.5, which::Symbol = :R)
    up, dn = which === :R ? (sw.R_up, sw.R_down) :
             which === :r ? (sw.r_up, sw.r_down) :
             throw(ArgumentError("which must be :R or :r"))
    λ = sw.λ
    i = findfirst(≥(threshold), up)
    λ_I = i === nothing ? NaN : λ[i]
    j = findlast(<(threshold), dn)
    λ_D = j === nothing ? λ[1] : (j == length(λ) ? NaN : λ[j+1])
    d = dn .- up
    area = length(λ) > 1 ? sum((d[1:end-1] .+ d[2:end]) ./ 2 .* diff(λ)) : 0.0
    jumps = diff(up)
    jump, jidx = isempty(jumps) ? (0.0, 0) : findmax(jumps)
    return (λ_I = λ_I, λ_D = λ_D, Δλ = λ_I - λ_D, area = area, jump = jump,
            λ_jump = jidx == 0 ? NaN : λ[jidx+1])
end
