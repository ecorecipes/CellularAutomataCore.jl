# States. A state is an array the size of its space, or a NamedTuple of such arrays (one per
# layer, structure-of-arrays). A cell of a layered state is the NamedTuple of its layer values.

const LayeredState = NamedTuple{<:Any, <:Tuple{Vararg{AbstractArray}}}

"""
    read_cell(u, I)
    read_cell(model, I)
    read_cell(backend, state, I)

The state of the cell at `I` (a `CartesianIndex`, a tuple such as an agent's
`pos`, or a linear index; a vertex on a [`GraphSpace`](@ref)). The first form
reads directly from a state `u` (an array or a `NamedTuple` of layer arrays),
the second reads from the Agents.jl model or Ark.jl world of
[`AgentsBackend`](@ref) or [`ArkBackend`](@ref) for mobile agents, and the
third is part of the interface every backend implements.
"""
Base.@propagate_inbounds read_cell(u::AbstractArray, I) = u[I]
Base.@propagate_inbounds read_cell(u::AbstractArray, I::Tuple) = u[CartesianIndex(I)]
Base.@propagate_inbounds function read_cell(u::LayeredState, I)
    return NamedTuple{keys(u)}(_read_layers(values(u), I))
end
Base.@propagate_inbounds function read_cell(u::LayeredState, I::Tuple)
    return read_cell(u, CartesianIndex(I))
end

# Unrolled over the layers: `map` over a long tuple of arrays of different element types is not
# inferred and allocates on every cell.
Base.@propagate_inbounds _read_layers(::Tuple{}, I) = ()
Base.@propagate_inbounds function _read_layers(as::Tuple, I)
    return (first(as)[I], _read_layers(Base.tail(as), I)...)
end

"""
    write_cell!(u, I, v)
    write_cell!(model, I, v)
    write_cell!(backend, state, I, v)

Set the cell at `I` to `v`, converted to the state's cell type; the forms are
those of [`read_cell`](@ref). For a layered state (`NamedTuple` of arrays), the
fields of `v` may be given in any order.
"""
Base.@propagate_inbounds function write_cell!(u::AbstractArray, I, v)
    u[I] = v
    return nothing
end
Base.@propagate_inbounds function write_cell!(u::AbstractArray, I::Tuple, v)
    return write_cell!(u, CartesianIndex(I), v)
end
Base.@propagate_inbounds function write_cell!(u::LayeredState, I, v::NamedTuple)
    return _write_layers!(values(u), values(_ordered(u, v)), I)
end
Base.@propagate_inbounds function write_cell!(u::LayeredState, I::Tuple, v::NamedTuple)
    return write_cell!(u, CartesianIndex(I), v)
end

# Unrolled over the layers: a multi-argument `foreach` over tuples of different element types
# goes through `zip` and allocates on every cell.
Base.@propagate_inbounds _write_layers!(::Tuple{}, ::Tuple{}, I) = nothing
Base.@propagate_inbounds function _write_layers!(as::Tuple, xs::Tuple, I)
    first(as)[I] = first(xs)
    return _write_layers!(Base.tail(as), Base.tail(xs), I)
end

@inline _read(u, I) = @inbounds read_cell(u, I)
@inline _write!(u, I, v) = @inbounds write_cell!(u, I, v)

# Reorder a cell value into the layer order of the state, so rules may build their result
# NamedTuple in any order.
@inline _ordered(::NamedTuple{K}, v::NamedTuple) where {K} = NamedTuple{K}(v)

"""
    CellularAutomataCore.convert_cell(u, v)

Convert a cell value `v` to the element type of a single-array state `u`, or to
a `NamedTuple` with the layer names, order and element types of a layered state
`u`.
"""
@inline convert_cell(u::AbstractArray, v) = convert(eltype(u), v)
@inline function convert_cell(u::LayeredState, v::NamedTuple)
    return map((a, x) -> convert(eltype(a), x), u, _ordered(u, v))
end
@inline _convert_cell(u, v) = convert_cell(u, v)

"""
    CellularAutomataCore.fill_value(u, v)

Convert a [`Constant`](@ref) boundary value `v` to the cell layout and element
types of state `u`. On a layered state, a `NamedTuple` fills any unnamed layers
with zero and a scalar fills every layer.
"""
@inline fill_value(u::AbstractArray, v) = convert(eltype(u), v)
# Layers a NamedTuple does not name read zero, as under the default Constant(0).
@inline function fill_value(u::LayeredState, v::NamedTuple)
    return convert_cell(u, merge(map(_ -> 0, u), v))
end
@inline fill_value(u::LayeredState, v) = map(a -> convert(eltype(a), v), u)
@inline _fill_value(u, v) = fill_value(u, v)

_state_size(u::AbstractArray) = size(u)
_state_size(u::LayeredState) = size(first(values(u)))

function _check_shape(u::AbstractArray, space)
    size(u) == size(space) ||
        throw(StateShapeError("the initial state", size(space), size(u)))
    return nothing
end
function _check_shape(u::LayeredState, space)
    isempty(u) && throw(ArgumentError("a layered state needs at least one layer"))
    for (k, a) in pairs(u)
        size(a) == size(space) ||
            throw(
            StateShapeError(
                "layer $(repr(k)) of the initial state", size(space),
                size(a)
            )
        )
    end
    return nothing
end

# A Constant boundary is read mid-run, so a value the state cannot hold is caught when the problem
# is built. Only numbers are checked: a rule that reads no neighbours may never read the boundary of
# a state of tuples or symbols, whose default Constant(0) must stay legal.
_check_boundaries(u, space) = nothing
function _check_boundaries(u, space::Lattice)
    foreach(b -> _check_boundary(u, b, space), boundaries(space))
    return nothing
end
_check_boundary(u, ::AbstractBoundary, space) = nothing
_check_boundary(u, b::Constant, space) = _check_fill(u, b.value, space)

_holds(T, x) = true
function _holds(::Type{T}, x::Number) where {T <: Number}
    try
        convert(T, x)
        return true
    catch e
        e isa InexactError || rethrow()
        return false
    end
end

function _boundary_mismatch(v, space, msg)
    return IncompatibleSpaceError(
        "the boundary Constant($(repr(v)))", _describe(space),
        msg
    )
end

function _check_fill(u::AbstractArray, v, space)
    v isa NamedTuple &&
        throw(_boundary_mismatch(v, space, "it names layers, and the state has none"))
    _holds(eltype(u), v) ||
        throw(_boundary_mismatch(v, space, "a state of $(eltype(u)) cannot hold it"))
    return nothing
end
function _check_fill(u::LayeredState, v::NamedTuple, space)
    unknown = Tuple(k for k in keys(v) if !haskey(u, k))
    isempty(unknown) ||
        throw(
        _boundary_mismatch(
            v, space,
            "the state has no layer $(join(map(repr, unknown), ", ")); its layers are $(keys(u))"
        )
    )
    for (k, x) in pairs(v)
        _holds(eltype(u[k]), x) ||
            throw(
            _boundary_mismatch(
                v, space,
                "layer $(repr(k)) of $(eltype(u[k])) cannot hold $x"
            )
        )
    end
    return nothing
end
function _check_fill(u::LayeredState, v, space)
    for (k, a) in pairs(u)
        _holds(eltype(a), v) ||
            throw(
            _boundary_mismatch(
                v, space,
                "a number fills every layer, and layer $(repr(k)) of $(eltype(a)) cannot hold it; name the layers to give them their own values, as in Constant((; $(k)=...))"
            )
        )
    end
    return nothing
end

"""
    CellularAutomataCore.copy_state(u)

Return an independent copy of state `u` (an array, or a `NamedTuple` of arrays
copied layer by layer).
"""
copy_state(u::AbstractArray) = copy(u)
copy_state(u::LayeredState) = map(copy, u)
_copy_state(u) = copy_state(u)

"""
    CellularAutomataCore.copy_state!(dst, src) -> dst

Copy state `src` into pre-allocated state buffer `dst` in place (layer by layer
for a layered state, matching layer names regardless of order). Returns `dst`.
"""
copy_state!(dst::AbstractArray, src::AbstractArray) = copyto!(dst, src)
function copy_state!(dst::LayeredState, src::LayeredState)
    foreach(copyto!, values(dst), values(_ordered(dst, src)))
    return dst
end
_copy_into!(dst, src) = copy_state!(dst, src)

"""
    single_seed(dims...; value=1, T=Int8)

A state of zeros of element type `T` with a single cell set to `value` at the
centre (rounded towards the first index): the classic starting point of
elementary cellular automata.

```jldoctest
julia> single_seed(5)
5-element Vector{Int8}:
 0
 0
 1
 0
 0
```
"""
function single_seed(dims::Integer...; value = 1, T::Type = Int8)
    u = zeros(T, dims...)
    u[CartesianIndex(map(n -> cld(n, 2), dims))] = value
    return u
end

"""
    place!(u, pattern, corner=nothing)

Copy the array `pattern` into the state `u` with its first cell at the index
`corner` (a tuple or `CartesianIndex`), or centred in `u` when `corner` is
`nothing`. Returns `u`. Useful with patterns read by [`parse_rle`](@ref).
"""
function place!(
        u::AbstractArray{T, N}, pattern::AbstractArray{<:Any, N},
        corner = nothing
    ) where {T, N}
    any(size(pattern) .> size(u)) &&
        throw(ArgumentError("pattern of size $(size(pattern)) does not fit in a state of size $(size(u))"))
    c = corner === nothing ? (size(u) .- size(pattern)) .÷ 2 .+ 1 : Tuple(corner)
    all(c .>= 1) && all(c .+ size(pattern) .- 1 .<= size(u)) ||
        throw(ArgumentError("pattern placed at $c does not fit in a state of size $(size(u))"))
    for I in CartesianIndices(pattern)
        u[CartesianIndex(Tuple(I) .+ c .- 1)] = pattern[I]
    end
    return u
end

"""
    disturb!(u, rng; fraction, value=nothing, from=nothing) -> u

Disturb a single-layer state in place, as a pulse perturbation for resilience experiments:
each eligible cell is set to `value` independently with probability `fraction`. A cell is
eligible if `from` is `nothing` (every cell), if it holds `from`, or, when `from` is a
function, if `from(value_of_cell)` is true (`from = >(0)` for every occupied cell).
`value` defaults to `zero(eltype(u))`; give it for states whose
element type has no zero (for example `Symbol`s). One `rand(rng)` is drawn per eligible cell,
in the state's linear order, so the same `rng` state gives the same disturbance; `rng` is any
random number generator (for example `Xoshiro(1)` from Random). For a layered state, disturb
one layer: `disturb!(u.layer, rng; ...)`.

```julia
using Random
u = ones(Int8, 100, 100)
disturb!(u, Xoshiro(1); fraction=0.3)   # clear about 30% of the occupied cells
```
"""
function disturb!(u::AbstractArray, rng; fraction::Real, value = nothing, from = nothing)
    0 <= fraction <= 1 || throw(ArgumentError("fraction must be in [0, 1], got $fraction"))
    v = value === nothing ? zero(eltype(u)) : convert(eltype(u), value)
    for i in eachindex(u)
        _eligible(u[i], from) || continue
        rand(rng) < fraction && (u[i] = v)
    end
    return u
end

_eligible(x, ::Nothing) = true
_eligible(x, from::Function) = from(x)::Bool
_eligible(x, from) = x == from
