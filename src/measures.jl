# Summaries of states: counts, clusters and spatial autocorrelation, for saving callbacks and
# analysis.

"""
    state_counts(u; mask=nothing) -> Dict

How many cells hold each value in the state `u` (a single-layer array). When
`mask` (a `Bool` array of the same size as `u`) is given, only cells where
`mask[I]` is `true` are counted; a mismatched size throws `DimensionMismatch`.

```jldoctest
julia> state_counts([:S :I; :S :S])[:S]
3

julia> state_counts([:S :I; :S :S]; mask=Bool[1 0; 1 0])[:S]
2
```
"""
function state_counts(u::AbstractArray; mask::Union{Nothing, AbstractArray{Bool}} = nothing)
    d = Dict{eltype(u), Int}()
    if mask === nothing
        for x in u
            d[x] = get(d, x, 0) + 1
        end
    else
        size(mask) == size(u) ||
            throw(DimensionMismatch("mask has size $(size(mask)), expected $(size(u))"))
        for (x, keep) in zip(u, mask)
            if keep
                d[x] = get(d, x, 0) + 1
            end
        end
    end
    return d
end

function _zone_label_map(zones::AbstractArray, zone_labels)
    zids = unique(zones)
    if eltype(zones) <: Union{Real, Symbol, AbstractString}
        sort!(zids)
    end
    K = length(zids)
    labels = if zone_labels === nothing
        zids
    elseif zone_labels isa AbstractDict
        [get(zone_labels, z, z) for z in zids]
    elseif zone_labels isa Union{AbstractVector, Tuple}
        if eltype(zones) <: Integer && all(z -> 1 <= z <= length(zone_labels), zids)
            [zone_labels[z] for z in zids]
        elseif length(zone_labels) == K
            collect(zone_labels)
        else
            throw(ArgumentError("zone_labels length $(length(zone_labels)) does not match $K unique zones"))
        end
    else
        throw(ArgumentError("zone_labels must be nothing, an AbstractDict, or an indexable collection, got $(typeof(zone_labels))"))
    end
    length(unique(labels)) == K ||
        throw(ArgumentError("zone_labels must map distinct zones to unique labels"))

    id_to_idx = Dict(z => k for (k, z) in enumerate(zids))
    zmap = Vector{Int}(undef, length(zones))
    cell_counts = zeros(Int, K)
    c = 0
    for z in zones
        c += 1
        k = id_to_idx[z]
        @inbounds zmap[c] = k
        @inbounds cell_counts[k] += 1
    end
    return labels, zmap, cell_counts
end

function _zone_frame_counts(
        ::Type{T}, u::AbstractArray, zmap::Vector{Int},
        cell_counts::Vector{Int}
    ) where {T}
    K = length(cell_counts)
    counts_vec = [Dict{T, Int}() for _ in 1:K]
    c = 0
    for x in u
        c += 1
        k = @inbounds zmap[c]
        d = @inbounds counts_vec[k]
        xv = convert(T, x)
        d[xv] = get(d, xv, 0) + 1
    end
    fracs_vec = [
        Dict{T, Float64}(v => cnt / cell_counts[k] for (v, cnt) in counts_vec[k])
            for k in 1:K
    ]
    return counts_vec, fracs_vec
end

function _zone_frame_numeric(
        ::Type{T}, u::AbstractArray, zmap::Vector{Int},
        cell_counts::Vector{Int}
    ) where {T <: Real}
    K = length(cell_counts)
    counts_vec = [Dict{T, Int}() for _ in 1:K]
    nz_vec = zeros(Int, K)
    sum_vec = zeros(Float64, K)
    c = 0
    for x in u
        c += 1
        k = @inbounds zmap[c]
        d = @inbounds counts_vec[k]
        xv = convert(T, x)
        d[xv] = get(d, xv, 0) + 1
        @inbounds sum_vec[k] += Float64(xv)
        iszero(xv) || (@inbounds nz_vec[k] += 1)
    end
    fracs_vec = [
        Dict{T, Float64}(v => cnt / cell_counts[k] for (v, cnt) in counts_vec[k])
            for k in 1:K
    ]
    occ_vec = [nz_vec[k] / cell_counts[k] for k in 1:K]
    mean_vec = [sum_vec[k] / cell_counts[k] for k in 1:K]
    return counts_vec, fracs_vec, occ_vec, mean_vec
end

function _zone_summary_trajectory(
        states::AbstractVector{<:AbstractArray},
        zones::AbstractArray, times, zone_labels
    )
    for (i, s) in enumerate(states)
        size(s) == size(zones) ||
            throw(DimensionMismatch("state $i has size $(size(s)), expected $(size(zones)) to match zones"))
    end
    labels, zmap, cell_counts = _zone_label_map(zones, zone_labels)
    K = length(labels)
    nt = length(states)
    T = nt == 0 ? eltype(eltype(states)) : mapreduce(eltype, promote_type, states)
    return if T <: Real
        counts_ts = [Vector{Dict{T, Int}}(undef, nt) for _ in 1:K]
        fracs_ts = [Vector{Dict{T, Float64}}(undef, nt) for _ in 1:K]
        occ_ts = [Vector{Float64}(undef, nt) for _ in 1:K]
        mean_ts = [Vector{Float64}(undef, nt) for _ in 1:K]
        for (ti, s) in enumerate(states)
            cv, fv, ov, mv = _zone_frame_numeric(T, s, zmap, cell_counts)
            for k in 1:K
                counts_ts[k][ti] = cv[k]
                fracs_ts[k][ti] = fv[k]
                occ_ts[k][ti] = ov[k]
                mean_ts[k][ti] = mv[k]
            end
        end
        if times === nothing
            return Dict(
                labels[k] => (;
                    cell_count = cell_counts[k], counts = counts_ts[k],
                    fractions = fracs_ts[k], occupancy = occ_ts[k],
                    mean = mean_ts[k],
                ) for k in 1:K
            )
        else
            return Dict(
                labels[k] => (;
                    t = copy(times), cell_count = cell_counts[k],
                    counts = counts_ts[k], fractions = fracs_ts[k],
                    occupancy = occ_ts[k], mean = mean_ts[k],
                ) for k in 1:K
            )
        end
    else
        counts_ts = [Vector{Dict{T, Int}}(undef, nt) for _ in 1:K]
        fracs_ts = [Vector{Dict{T, Float64}}(undef, nt) for _ in 1:K]
        for (ti, s) in enumerate(states)
            cv, fv = _zone_frame_counts(T, s, zmap, cell_counts)
            for k in 1:K
                counts_ts[k][ti] = cv[k]
                fracs_ts[k][ti] = fv[k]
            end
        end
        if times === nothing
            return Dict(
                labels[k] => (;
                    cell_count = cell_counts[k], counts = counts_ts[k],
                    fractions = fracs_ts[k],
                ) for k in 1:K
            )
        else
            return Dict(
                labels[k] => (;
                    t = copy(times), cell_count = cell_counts[k],
                    counts = counts_ts[k], fractions = fracs_ts[k],
                )
                    for k in 1:K
            )
        end
    end
end

"""
    zone_summary(u, zones; zone_labels=nothing) -> Dict
    zone_summary(states::AbstractVector{<:AbstractArray}, zones; zone_labels=nothing) -> Dict
    zone_summary(sol::CASolution, zones; zone_labels=nothing) -> Dict

Summarise a single lattice state `u` or a trajectory (`CASolution` or vector of state
arrays) stratified by a zone-identifier array `zones` of the same shape as each state.

Returns a `Dict` keyed by each unique zone identifier (or its mapped name from
`zone_labels`, which may be an `AbstractDict` or an indexable collection of labels):

- For a single state `u`, each entry is a `NamedTuple` with `cell_count`, `counts` (matching
  `state_counts(u; mask=(zones .== z))`), and `fractions`, plus `occupancy` (fraction of
  nonzero cells) and `mean` when `eltype(u) <: Real`.
- For a trajectory or [`CASolution`](@ref), `counts`, `fractions` (and `occupancy`, `mean`
  for real-valued states) are vectors indexed by time step; for a `CASolution`, each entry
  also carries `t = copy(sol.t)`.

Summing `counts` across all zones reproduces [`state_counts`](@ref) over the full lattice
exactly. Throws `DimensionMismatch` if `size(zones)` does not match the state size.

```jldoctest
julia> u = [1 0; 1 1]; zones = [:north :north; :south :south];

julia> zs = zone_summary(u, zones);

julia> (zs[:north].cell_count, zs[:north].occupancy, zs[:south].occupancy)
(2, 0.5, 1.0)
```
"""
function zone_summary(u::AbstractArray, zones::AbstractArray; zone_labels = nothing)
    size(zones) == size(u) ||
        throw(DimensionMismatch("zones has size $(size(zones)), expected $(size(u))"))
    labels, zmap, cell_counts = _zone_label_map(zones, zone_labels)
    K = length(labels)
    T = eltype(u)
    if T <: Real
        cv, fv, ov, mv = _zone_frame_numeric(T, u, zmap, cell_counts)
        return Dict(
            labels[k] => (;
                cell_count = cell_counts[k], counts = cv[k],
                fractions = fv[k], occupancy = ov[k], mean = mv[k],
            )
                for k in 1:K
        )
    else
        cv, fv = _zone_frame_counts(T, u, zmap, cell_counts)
        return Dict(
            labels[k] => (;
                cell_count = cell_counts[k], counts = cv[k],
                fractions = fv[k],
            ) for k in 1:K
        )
    end
end

function zone_summary(
        states::AbstractVector{<:AbstractArray}, zones::AbstractArray;
        zone_labels = nothing
    )
    return _zone_summary_trajectory(states, zones, nothing, zone_labels)
end

function zone_summary(
        sol::CASolution{<:AbstractArray}, zones::AbstractArray;
        zone_labels = nothing
    )
    return _zone_summary_trajectory(sol.u, zones, sol.t, zone_labels)
end

function zone_summary(
        ::CASolution{<:LayeredState}, zones::AbstractArray;
        zone_labels = nothing
    )
    return throw(ArgumentError("zone_summary expects single-layer array states; extract one layer first, e.g. [s.layer for s in sol.u]"))
end

# Neighbours of a cell for measures: lattice offsets with boundary semantics, cells beyond a
# Constant edge excluded.
function _measure_neighbours(space::Lattice, offsets, I)
    out = CartesianIndex{ndims(space)}[]
    for o in offsets
        J, beyond = _boundary_lookup(space, I + o)
        beyond == 0 && push!(out, J)
    end
    return out
end
_measure_neighbours(space::GraphSpace, offsets, i) = space.neighbours[i]
_measure_offsets(space::Lattice, nbhd) = neighbourhood_offsets(nbhd, space).offsets
_measure_offsets(space::GraphSpace, nbhd) = ()

"""
    cluster_sizes(u, pred=!iszero; space=Torus(size(u)...), neighbourhood=VonNeumann(1))

The sizes, largest first, of the connected clusters of cells whose state
satisfies `pred`, connected through `neighbourhood` on `space` (periodic edges
wrap; nothing lies beyond other edges). For a [`GraphSpace`](@ref), clusters
follow the graph's edges and `neighbourhood` is ignored.

```jldoctest
julia> cluster_sizes([1 1 0 0; 0 0 0 1; 0 0 0 1]; space=Grid(3, 4))
2-element Vector{Int64}:
 2
 2
```
"""
function cluster_sizes(
        u::AbstractArray, pred = (!iszero); space = _default_space(u),
        neighbourhood = VonNeumann(1)
    )
    _check_shape(u, space)
    offsets = _measure_offsets(space, neighbourhood)
    seen = falses(size(u))
    sizes = Int[]
    stack = eltype(cells(space))[]
    for I in cells(space)
        (seen[I] || !pred(u[I])) && continue
        seen[I] = true
        push!(stack, I)
        n = 0
        while !isempty(stack)
            J = pop!(stack)
            n += 1
            for K in _measure_neighbours(space, offsets, J)
                if !seen[K] && pred(u[K])
                    seen[K] = true
                    push!(stack, K)
                end
            end
        end
        push!(sizes, n)
    end
    return sort!(sizes; rev = true)
end

"""
    morans_i(x; space=Torus(size(x)...), neighbourhood=VonNeumann(1)) -> Float64

Moran's I spatial autocorrelation of the numbers `x`, with weight 1 between
each cell and each of its neighbours (cells beyond a non-periodic edge are not
neighbours): near 1 for smooth patches, near `-1/(n - 1)` for no pattern, and
negative for checkerboards.

```jldoctest
julia> morans_i([isodd(i + j) ? 1.0 : 0.0 for i in 1:6, j in 1:6])
-1.0
```
"""
function morans_i(
        x::AbstractArray{<:Real}; space = _default_space(x),
        neighbourhood = VonNeumann(1)
    )
    _check_shape(x, space)
    offsets = _measure_offsets(space, neighbourhood)
    m = sum(x) / length(x)
    num = 0.0
    W = 0
    for I in cells(space)
        for J in _measure_neighbours(space, offsets, I)
            num += (x[I] - m) * (x[J] - m)
            W += 1
        end
    end
    den = sum(v -> (v - m)^2, x)
    den == 0 && throw(ArgumentError("Moran's I is undefined for a constant field"))
    return length(x) / W * num / den
end
