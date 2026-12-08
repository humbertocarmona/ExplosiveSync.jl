# Natural-frequency assignments and their correlation with the degrees.

"ωᵢ = kᵢ."
degree_frequencies(g::Network) = Float64.(degrees(g))

"""
    shuffle_frequencies(ω; rng)

Random permutation of the frequencies among the nodes: the network and the set of
frequencies are kept, only the frequency–degree association is destroyed (C ≈ 0).
"""
shuffle_frequencies(ω::AbstractVector; rng::AbstractRNG = Random.default_rng()) =
    ω[randperm(rng, length(ω))]

"""
    partial_shuffle(ω, q; rng)

Permute the frequencies of a random fraction `q` of the nodes among themselves; the
others keep theirs. `q = 0` leaves ω unchanged and `q = 1` is `shuffle_frequencies`.
The Pearson correlation with the degrees decreases from 1 to ≈ 0 as `q` grows.
"""
function partial_shuffle(ω::AbstractVector, q::Real; rng::AbstractRNG = Random.default_rng())
    0 ≤ q ≤ 1 || throw(ArgumentError("q must be in [0, 1]"))
    n = round(Int, q * length(ω))
    out = collect(float.(ω))
    idx = randperm(rng, length(ω))[1:n]
    out[idx] = out[idx[randperm(rng, n)]]
    return out
end

"""
    powerlaw_frequencies(n, m; rng)

`n` samples of g(ω) = 2m²/ω³, ω ≥ m: the continuous BA degree distribution, with mean 2m.
"""
powerlaw_frequencies(n::Integer, m::Real; rng::AbstractRNG = Random.default_rng()) =
    m ./ sqrt.(1 .- rand(rng, n))

"""
    hub_frequencies(g, frac; rng)

ωᵢ = kᵢ for the fraction `frac` of nodes with the largest degrees, and frequencies drawn
from `powerlaw_frequencies` (with m the minimum degree) for the others, as in ref. [42]
and Fig. 4.5(b) of the TCC.
"""
function hub_frequencies(g::Network, frac::Real; rng::AbstractRNG = Random.default_rng())
    k = degrees(g)
    N = length(k)
    ω = powerlaw_frequencies(N, minimum(k); rng)
    nh = round(Int, frac * N)
    hubs = sortperm(k; rev = true)[1:nh]
    ω[hubs] .= k[hubs]
    return ω
end

"Pearson correlation coefficient between degrees and frequencies, Eq. (4.12) of the TCC."
pearson(x::AbstractVector, y::AbstractVector) = cor(float.(x), float.(y))
