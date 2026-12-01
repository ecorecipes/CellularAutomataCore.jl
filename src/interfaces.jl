# EcologicalInterfaces adapter verbs for CAProblem and CASolution.

_has_param(::NullParameters, ::Symbol) = false
_has_param(::Nothing, ::Symbol) = false
_has_param(p::NamedTuple, k::Symbol) = haskey(p, k)
_has_param(p::AbstractDict, k::Symbol) = haskey(p, k)
function _has_param(p, k::Symbol)
    return isstructtype(typeof(p)) && !(p isa AbstractArray) && !(p isa Tuple) &&
           k in fieldnames(typeof(p))
end

function _update_ca_params(p, θ::NamedTuple)
    isempty(θ) && return p
    if p isa NullParameters || p === nothing
        return θ
    elseif p isa NamedTuple
        return merge(p, θ)
    elseif p isa AbstractDict
        d = copy(p)
        for (k, v) in pairs(θ)
            d[k] = v
        end
        return d
    elseif isstructtype(typeof(p)) && !(p isa AbstractArray) && !(p isa Tuple)
        T = typeof(p)
        fns = fieldnames(T)
        for k in keys(θ)
            k in fns || throw(ArgumentError("parameter type $T has no field :$k"))
        end
        vals = ntuple(length(fns)) do i
            fn = fns[i]
            return haskey(θ, fn) ? getfield(θ, fn) : getfield(p, fn)
        end
        try
            return Base.typename(T).wrapper(vals...)
        catch
            return T(vals...)
        end
    else
        throw(ArgumentError("cannot update parameters of type $(typeof(p)) from NamedTuple $(keys(θ))"))
    end
end

function _compose_callbacks(old_cb, new_cb)
    old_cb === nothing && return new_cb
    new_cb === nothing && return old_cb
    cbs = (_discrete_callbacks(old_cb)..., _discrete_callbacks(new_cb)...)
    return CallbackSet(cbs...)
end

EcologicalInterfaces.with_parameters(prob::CAProblem, ::Nothing) = prob
function EcologicalInterfaces.with_parameters(prob::CAProblem, θ::NamedTuple)
    isempty(θ) && return prob
    p = prob.p
    u0 = prob.u0
    tspan = prob.tspan
    covariates = prob.covariates
    mask = prob.mask
    seed = prob.seed
    p_keys = Symbol[]
    p_vals = Any[]
    for (k, v) in pairs(θ)
        if k === :p && !_has_param(p, :p)
            p = v isa NamedTuple ? _update_ca_params(p, v) : v
        elseif k === :u0 && !_has_param(p, :u0)
            u0 = v
        elseif k === :tspan && !_has_param(p, :tspan)
            tspan = v
        elseif k === :covariates && !_has_param(p, :covariates)
            covariates = (covariates isa NamedTuple && v isa NamedTuple) ?
                         merge(covariates, v) : v
        elseif k === :mask && !_has_param(p, :mask)
            mask = v
        elseif k === :seed && !_has_param(p, :seed)
            seed = v
        else
            push!(p_keys, k)
            push!(p_vals, v)
        end
    end
    if !isempty(p_keys)
        p = _update_ca_params(p, NamedTuple{Tuple(p_keys)}(Tuple(p_vals)))
    end
    return remake(prob; p, u0, tspan, covariates, mask, seed)
end
function EcologicalInterfaces.with_parameters(prob::CAProblem, θ::AbstractDict)
    isempty(θ) && return prob
    if prob.p isa AbstractDict
        return remake(prob; p=merge(prob.p, θ))
    end
    nt = NamedTuple{Tuple(Symbol(k) for k in keys(θ))}(Tuple(values(θ)))
    return EcologicalInterfaces.with_parameters(prob, nt)
end
"""
    EcologicalInterfaces.with_parameters(prob::CAProblem, θ) -> CAProblem

Return a new [`CAProblem`](@ref) with parameters (and optionally `u0`, `tspan`,
`covariates`, `mask`, or `seed`) updated from `θ` via `remake`, without mutating `prob`.
When `θ` is a `NamedTuple`, keys matching fields of `prob.p` (or all non-structural keys)
are merged into `prob.p`.
"""
function EcologicalInterfaces.with_parameters(prob::CAProblem, θ)
    return remake(prob; p=θ)
end

const _ACTION_SOLVER_KEYS = (:saveat, :save_everystep, :save_start, :save_end, :backend,
                             :alg)

EcologicalInterfaces.apply_action(prob::CAProblem, ::Nothing) = prob
EcologicalInterfaces.apply_action(prob::CAProblem, ::NoIntervention) = prob
function EcologicalInterfaces.apply_action(prob::CAProblem,
                                           cb::Union{DiscreteCallback,CallbackSet})
    kw = Dict{Symbol,Any}(pairs(prob.kwargs))
    kw[:callback] = _compose_callbacks(get(kw, :callback, nothing), cb)
    new_kwargs = NamedTuple{Tuple(keys(kw))}(Tuple(values(kw)))
    return remake(prob; kwargs=new_kwargs)
end
function EcologicalInterfaces.apply_action(prob::CAProblem, action::NamedTuple)
    isempty(action) && return prob
    p = prob.p
    u0 = prob.u0
    tspan = prob.tspan
    covariates = prob.covariates
    mask = prob.mask
    seed = prob.seed
    kw = Dict{Symbol,Any}(pairs(prob.kwargs))
    extra_keys = Symbol[]
    extra_vals = Any[]
    for (k, v) in pairs(action)
        if k === :p
            p = v isa Function ? v(p) :
                v isa NamedTuple ? _update_ca_params(p, v) : v
        elseif k === :u0
            u0 = v isa Function ? v(copy_state(u0)) : v
        elseif k === :tspan
            tspan = v
        elseif k === :covariates
            covariates = (covariates isa NamedTuple && v isa NamedTuple) ?
                         merge(covariates, v) : v
        elseif k === :mask
            mask = v
        elseif k === :seed
            seed = v
        elseif k === :callback
            kw[:callback] = _compose_callbacks(get(kw, :callback, nothing), v)
        elseif k in _ACTION_SOLVER_KEYS
            kw[k] = v
        elseif _has_param(p, k)
            push!(extra_keys, k)
            push!(extra_vals, v)
        else
            throw(ArgumentError("unknown action key :$k for CAProblem"))
        end
    end
    if !isempty(extra_keys)
        p = _update_ca_params(p, NamedTuple{Tuple(extra_keys)}(Tuple(extra_vals)))
    end
    new_kwargs = isempty(kw) ? (;) : NamedTuple{Tuple(keys(kw))}(Tuple(values(kw)))
    return remake(prob; p, u0, tspan, covariates, mask, seed, kwargs=new_kwargs)
end
"""
    EcologicalInterfaces.apply_action(prob::CAProblem, action) -> CAProblem

Return a new [`CAProblem`](@ref) under management intervention `action` without mutating
`prob`. Supports `nothing`, `NoIntervention()`, any callable `action(prob)`, or a
`NamedTuple` with keys among `:p`, `:u0`, `:tspan`, `:covariates`, `:mask`, `:callback`
(composed with any existing callback via `CallbackSet`), `:alg`, `:seed`, solver keywords,
or parameter names present in `prob.p`.
"""
function EcologicalInterfaces.apply_action(prob::CAProblem, action)
    return action(prob)
end

"""
    EcologicalInterfaces.simulate(prob::CAProblem; rng=nothing, alg=nothing, kwargs...) -> CASolution

Run `prob` once. When `rng` is supplied, reseeds the counter-based Philox RNG via
`remake(prob; seed = rand(rng, UInt64))` before solving so common random numbers (CRN)
remain aligned across actions. Defaults to the algorithm stored in `prob.kwargs` if
present, [`Gillespie`](@ref) for an [`EventRule`](@ref), and [`Synchronous`](@ref)
otherwise.
"""
function EcologicalInterfaces.simulate(prob::CAProblem; rng=nothing, alg=nothing, kwargs...)
    p = rng === nothing ? prob : remake(prob; seed=rand(rng, UInt64))
    chosen_alg = if alg !== nothing
        alg
    elseif haskey(p.kwargs, :alg)
        p.kwargs.alg
    elseif p.rule isa EventRule
        Gillespie()
    else
        Synchronous()
    end
    return solve(p, chosen_alg; kwargs...)
end

_known_states(::Life) = 0:1
_known_states(r::Wolfram) = 0:(r.states - 1)
_known_states(r::Totalistic) = 0:(r.states - 1)
_known_states(r::Generations) = 0:(r.states - 1)
_known_states(r::LocalRule) = r.states
_known_states(r::ProbabilisticRule) = r.states
_known_states(r::EventRule) = r.states
_known_states(::AbstractRule) = nothing

_int_state_key(v::Integer) = v < 0 ? Symbol("state_neg_", abs(v)) : Symbol("state_", v)

function _ca_state_outcome(prob::CAProblem, u::AbstractArray{Bool})
    s1 = count(identity, u)
    n = length(u)
    return (state_0=n - s1, state_1=s1, nonzero=s1, total=n)
end

function _ca_state_outcome(prob::CAProblem, u::AbstractArray{<:Integer})
    counts = state_counts(u)
    known = _known_states(prob.rule)
    vals = Set{Int}()
    if known !== nothing
        for v in known
            v isa Integer && push!(vals, Int(v))
        end
    else
        if prob.u0 isa AbstractArray{<:Integer}
            for v in prob.u0
                push!(vals, Int(v))
            end
        end
    end
    for k in keys(counts)
        push!(vals, Int(k))
    end
    sorted_vals = sort!(collect(vals))
    ks = Symbol[_int_state_key(v) for v in sorted_vals]
    vs = Int[get(counts, convert(eltype(u), v), 0) for v in sorted_vals]
    push!(ks, :nonzero, :total)
    push!(vs, count(!iszero, u), length(u))
    return NamedTuple{Tuple(ks)}(Tuple(vs))
end

function _ca_state_outcome(::CAProblem, u::AbstractArray{<:Real})
    isempty(u) && return (total=0.0, mean=0.0, min=0.0, max=0.0)
    s = Float64(sum(u))
    lo, hi = extrema(u)
    return (total=s, mean=s / length(u), min=Float64(lo), max=Float64(hi))
end

function _ca_state_outcome(::CAProblem, u::AbstractArray{E}) where {E<:Enum}
    insts = instances(E)
    ks = Symbol[Symbol(v) for v in insts]
    vs = Int[count(==(v), u) for v in insts]
    if !(:total in ks)
        push!(ks, :total)
        push!(vs, length(u))
    end
    return NamedTuple{Tuple(ks)}(Tuple(vs))
end

function _ca_state_outcome(prob::CAProblem, u::AbstractArray{Symbol})
    counts = state_counts(u)
    known = _known_states(prob.rule)
    syms = if known !== nothing
        Symbol[Symbol(v) for v in known]
    else
        s = Set{Symbol}(keys(counts))
        if prob.u0 isa AbstractArray{Symbol}
            union!(s, prob.u0)
        end
        sort!(collect(s))
    end
    for k in keys(counts)
        k in syms || push!(syms, k)
    end
    ks = copy(syms)
    vs = Int[get(counts, s, 0) for s in syms]
    if !(:total in ks)
        push!(ks, :total)
        push!(vs, length(u))
    end
    return NamedTuple{Tuple(ks)}(Tuple(vs))
end

function _ca_state_outcome(::CAProblem, u::LayeredState)
    ks = Symbol[]
    vs = Float64[]
    for (k, a) in pairs(u)
        if eltype(a) <: Real
            push!(ks, k)
            push!(vs, Float64(sum(a)))
        elseif eltype(a) <: Enum
            for v in instances(eltype(a))
                push!(ks, Symbol(k, :_, Symbol(v)))
                push!(vs, Float64(count(==(v), a)))
            end
        else
            push!(ks, k)
            push!(vs, Float64(length(unique(a))))
        end
    end
    return NamedTuple{Tuple(ks)}(Tuple(vs))
end

_ca_state_outcome(::CAProblem, u::Real) = (value=Float64(u),)

function _ca_state_outcome(::CAProblem, u)
    return (n_states=length(unique(u)), total=length(u))
end

"""
    EcologicalInterfaces.outcome(sol::CASolution) -> NamedTuple
    EcologicalInterfaces.outcome(prob::CAProblem, sol::CASolution) -> NamedTuple

Extract a `NamedTuple` of finite real summaries from the final state of `sol`:

- for `Bool` or integer arrays: state counts `:state_0`, `:state_1`, … plus `:nonzero` and
  `:total`;
- for `Enum` or `Symbol` arrays: counts per state plus `:total`;
- for continuous real arrays: `:total`, `:mean`, `:min`, `:max`;
- for layered (`NamedTuple` of arrays) states: per-layer totals.
"""
function EcologicalInterfaces.outcome(prob::CAProblem, sol::CASolution)
    u = isempty(sol.u) ? prob.u0 : final_state(sol)
    return _ca_state_outcome(prob, u)
end
EcologicalInterfaces.outcome(sol::CASolution) = EcologicalInterfaces.outcome(sol.prob, sol)
