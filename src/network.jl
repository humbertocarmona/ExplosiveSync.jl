# Undirected simple graphs in compressed sparse row (CSR) form.

"""
    Network(N, src, dst)

Undirected graph with `N` nodes and edges `src[e]–dst[e]`, stored as CSR adjacency:
the neighbors of node `i` are `neighbors[offsets[i]:offsets[i+1]-1]`, sorted.
"""
struct Network
    offsets::Vector{Int}
    neighbors::Vector{Int}
end

function Network(N::Integer, src::AbstractVector{<:Integer}, dst::AbstractVector{<:Integer})
    length(src) == length(dst) || throw(ArgumentError("src and dst differ in length"))
    deg = zeros(Int, N)
    @inbounds for e in eachindex(src)
        deg[src[e]] += 1
        deg[dst[e]] += 1
    end
    offsets = Vector{Int}(undef, N + 1)
    offsets[1] = 1
    for i in 1:N
        offsets[i+1] = offsets[i] + deg[i]
    end
    pos = offsets[1:N]
    nb = Vector{Int}(undef, offsets[end] - 1)
    @inbounds for e in eachindex(src)
        a, b = src[e], dst[e]
        nb[pos[a]] = b; pos[a] += 1
        nb[pos[b]] = a; pos[b] += 1
    end
    for i in 1:N
        sort!(view(nb, offsets[i]:offsets[i+1]-1))
    end
    return Network(offsets, nb)
end

nv(g::Network) = length(g.offsets) - 1
ne(g::Network) = length(g.neighbors) ÷ 2
degrees(g::Network) = diff(g.offsets)
neighbors(g::Network, i::Integer) = view(g.neighbors, g.offsets[i]:g.offsets[i+1]-1)

"Edges as two vectors `(src, dst)` with `src[e] < dst[e]`."
function edge_list(g::Network)
    src = Int[]; dst = Int[]
    sizehint!(src, ne(g)); sizehint!(dst, ne(g))
    for i in 1:nv(g), j in neighbors(g, i)
        if i < j
            push!(src, i); push!(dst, j)
        end
    end
    return src, dst
end

"True if the graph has no self-loops and no multiple edges."
function is_simple(g::Network)
    for i in 1:nv(g)
        nb = neighbors(g, i)
        for (p, j) in enumerate(nb)
            j == i && return false
            p > 1 && nb[p-1] == j && return false
        end
    end
    return true
end

"Size of the largest connected component divided by N."
function largest_component_fraction(g::Network)
    N = nv(g)
    comp = zeros(Int, N)
    best = 0
    stack = Int[]
    c = 0
    for s in 1:N
        comp[s] == 0 || continue
        c += 1
        comp[s] = c
        push!(stack, s)
        size = 0
        while !isempty(stack)
            i = pop!(stack)
            size += 1
            for j in neighbors(g, i)
                if comp[j] == 0
                    comp[j] = c
                    push!(stack, j)
                end
            end
        end
        best = max(best, size)
    end
    return best / N
end

is_connected(g::Network) = largest_component_fraction(g) == 1.0

"""
    growth_network(N, m, α; rng)

Growing network of Gómez-Gardeñes & Moreno [PRE 73, 056124 (2006)], as used by
Gómez-Gardeñes et al. (2011) and in Sec. 4.2 of the TCC. All `N` nodes exist from the
start; nodes `1:m+1` form a complete graph, and nodes `m+2, …, N` are activated one at a
time, each launching `m` edges. Each edge goes, with probability `α`, to a node chosen
uniformly among all other `N - 1` nodes (activated or not) and, with probability `1 - α`,
to a node chosen with probability ∝ its current degree (preferential attachment). Edges
that already exist are redrawn. `α = 0` gives the Barabási–Albert network; for `α = 1`
the degree is `m` plus a Poisson number of received edges of mean `m` (σ² ≈ m);
⟨k⟩ ≈ 2m for every α.
"""
function growth_network(N::Integer, m::Integer, α::Real; rng::AbstractRNG = Random.default_rng())
    m ≥ 1 || throw(ArgumentError("m must be ≥ 1"))
    N > m + 1 || throw(ArgumentError("N must exceed m + 1"))
    0 ≤ α ≤ 1 || throw(ArgumentError("α must be in [0, 1]"))
    E = m * (m + 1) ÷ 2 + (N - m - 1) * m
    src = Vector{Int}(undef, 0); dst = Vector{Int}(undef, 0)
    sizehint!(src, E); sizehint!(dst, E)
    stubs = Vector{Int}(undef, 0)            # node i appears k_i times
    sizehint!(stubs, 2E)
    adj = [Int[] for _ in 1:N]               # to reject multiple edges
    function link!(a, b)
        push!(src, a); push!(dst, b); push!(stubs, a, b)
        push!(adj[a], b); push!(adj[b], a)
    end
    for i in 1:m+1, j in i+1:m+1
        link!(i, j)
    end
    targets = Int[]
    for new in m+2:N
        empty!(targets)
        while length(targets) < m
            if rand(rng) < α
                t = rand(rng, 1:N-1)
                t ≥ new && (t += 1)          # uniform over all nodes except `new`
            else
                t = stubs[rand(rng, 1:length(stubs))]
            end
            (t == new || t in targets || t in adj[new]) || push!(targets, t)
        end
        for t in targets
            link!(new, t)
        end
    end
    return Network(N, src, dst)
end

"Barabási–Albert network: `growth_network(N, m, 0)`."
ba_network(N::Integer, m::Integer; rng::AbstractRNG = Random.default_rng()) =
    growth_network(N, m, 0.0; rng)

"Star graph: node 1 is the hub, linked to `kh` leaves."
star_graph(kh::Integer) = Network(kh + 1, fill(1, kh), collect(2:kh+1))

"""
    rewire(g; swaps_per_edge = 10, rng)

Degree-preserving randomization by double-edge swaps (a–b, c–d → a–d, c–b), rejecting
swaps that create self-loops or multiple edges. Keeps every node's degree and destroys
the degree correlations and the old-node core of the growth model: a configuration-model
null model with the same degree sequence. Returns a new `Network`.
"""
function rewire(g::Network; swaps_per_edge::Real = 10, rng::AbstractRNG = Random.default_rng())
    src, dst = edge_list(g)
    E = length(src)
    E ≥ 2 || return g
    eset = Set{Tuple{Int,Int}}(zip(src, dst))
    target = round(Int, swaps_per_edge * E)
    done = 0
    attempts = 0
    while done < target && attempts < 100 * target
        attempts += 1
        e1 = rand(rng, 1:E); e2 = rand(rng, 1:E)
        e1 == e2 && continue
        a, b = src[e1], dst[e1]
        c, d = src[e2], dst[e2]
        if rand(rng, Bool)
            c, d = d, c
        end
        (a == d || c == b) && continue
        n1 = minmax(a, d); n2 = minmax(c, b)
        (n1 == n2 || n1 in eset || n2 in eset) && continue
        delete!(eset, (src[e1], dst[e1])); delete!(eset, (src[e2], dst[e2]))
        push!(eset, n1); push!(eset, n2)
        src[e1], dst[e1] = n1
        src[e2], dst[e2] = n2
        done += 1
    end
    return Network(nv(g), src, dst)
end

"""
    knn_by_degree(g) -> (ks, knn, counts)

Average nearest-neighbour degree k_nn(k) for each degree class present in `g`: `ks` are the
distinct degrees in increasing order, `knn[i]` is the mean over the nodes of degree `ks[i]`
of the mean degree of their neighbours, and `counts[i]` is the number of such nodes.
Without degree correlations k_nn(k) = ⟨k²⟩/⟨k⟩ for every k.
"""
function knn_by_degree(g::Network)
    k = degrees(g)
    knn = [mean(k[neighbors(g, i)]) for i in 1:nv(g)]
    ks = sort(unique(k))
    return ks, [mean(knn[k .== kk]) for kk in ks], [count(==(kk), k) for kk in ks]
end

"""
    logbinned_pk(k; kmin_bin = 10, factor = 1.3) -> (x, P)

Degree distribution of the degree sequence `k` (e.g. `degrees(g)`, or the degrees of several
networks concatenated): exact P(k) for k < `kmin_bin`, and above it logarithmic bins
[lo, hi) with hi ≈ `factor`·lo, where P is the fraction of nodes in the bin divided by the
number of integers in it and x is the geometric centre √(lo (hi − 1)). Empty bins are
omitted. P is a density per unit k, so Σ P·width = 1.
"""
function logbinned_pk(k::AbstractVector{<:Integer}; kmin_bin::Integer = 10, factor::Real = 1.3)
    N = length(k)
    xs = Float64[]; ys = Float64[]
    for kk in minimum(k):kmin_bin-1
        c = count(==(kk), k); c > 0 && (push!(xs, kk); push!(ys, c / N))
    end
    lo = kmin_bin
    while lo ≤ maximum(k)
        hi = max(lo + 1, ceil(Int, lo * factor))
        c = count(x -> lo ≤ x < hi, k)
        c > 0 && (push!(xs, sqrt(lo * (hi - 1))); push!(ys, c / N / (hi - lo)))
        lo = hi
    end
    return xs, ys
end
