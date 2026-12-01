"""
    CellularAutomataCoreDecisionAnalysisExt

Weak-dependency extension bridging `CellularAutomataCore.jl` with `DecisionAnalysis.jl`.
The four simulation adapter verbs (`with_parameters`, `apply_action`, `simulate`, `outcome`)
are implemented directly on `CAProblem` and `CASolution` via `EcologicalInterfaces.jl`; this
extension adds `ca_decision_problem` and the `Observation`-based study design
`CAObservationStudy <: DecisionAnalysis.AbstractStudyDesign` (`ca_observation_study`) for EVSI.
"""
module CellularAutomataCoreDecisionAnalysisExt

using CellularAutomataCore: CellularAutomataCore, AbstractScheme, CAProblem, Detection,
                            GaussianError, Misclassification, Observation,
                            observation_logpdf, simulate_observation
using DecisionAnalysis: DecisionAnalysis, AbstractRegression, AbstractStudyDesign,
                        DecisionProblem, FunctionUtility, PayoffTable, SampleBelief,
                        SplineRegression, SummaryStatistics, outcomes, payoff_table
using EcologicalInterfaces: AbstractUtility, NoIntervention, simulate, with_parameters
using Random: AbstractRNG, Xoshiro

# ─── DecisionProblem builder ──────────────────────────────────────────────────

function _normalise_actions(actions)
    if actions isa NamedTuple
        return Pair{Symbol,Any}[Symbol(k) => v for (k, v) in pairs(actions)]
    elseif actions isa AbstractDict
        return Pair{Symbol,Any}[Symbol(k) => v for (k, v) in pairs(actions)]
    end
    out = Pair{Symbol,Any}[]
    for (i, item) in enumerate(actions)
        if item isa Pair
            push!(out, Symbol(first(item)) => last(item))
        elseif item isa NoIntervention
            push!(out, :no_intervention => item)
        else
            push!(out, Symbol(:action_, i) => item)
        end
    end
    return out
end

function _cost_lookup(action_costs)
    action_costs === nothing && return Dict{Symbol,Float64}()
    d = Dict{Symbol,Float64}()
    if action_costs isa NamedTuple
        for (k, v) in pairs(action_costs)
            fv = Float64(v)
            isfinite(fv) ||
                throw(ArgumentError("action cost for :$k must be finite, got $v"))
            d[Symbol(k)] = fv
        end
    elseif action_costs isa AbstractDict
        for (k, v) in pairs(action_costs)
            fv = Float64(v)
            isfinite(fv) ||
                throw(ArgumentError("action cost for :$k must be finite, got $v"))
            d[Symbol(k)] = fv
        end
    else
        for item in action_costs
            item isa Pair ||
                throw(ArgumentError("action_costs must be a Dict, NamedTuple, or collection of pairs"))
            k = Symbol(first(item))
            fv = Float64(last(item))
            isfinite(fv) ||
                throw(ArgumentError("action cost for :$k must be finite, got $(last(item))"))
            d[k] = fv
        end
    end
    return d
end

function _resolve_utility(utility)
    if utility isa AbstractUtility
        return utility
    elseif utility isa Symbol
        return FunctionUtility(; name=utility) do o
            haskey(o, utility) ||
                throw(ArgumentError("outcome $(keys(o)) has no field :$utility"))
            return Float64(getproperty(o, utility))
        end
    elseif utility isa Function
        return FunctionUtility(o -> Float64(utility(o)); name=:ca_custom)
    end
    return throw(ArgumentError("utility must be an AbstractUtility, outcome field Symbol, or callable; got $(typeof(utility))"))
end

function _ca_decision_problem(prob::CAProblem, actions, draws; utility,
                              action_costs=nothing, replicates::Integer=1,
                              seed::Integer=1, baseline=nothing, feasible=nothing,
                              belief=nothing)
    act_pairs = _normalise_actions(actions)
    isempty(act_pairs) && throw(ArgumentError("actions must be non-empty"))
    sample_bel = draws isa SampleBelief ? draws : SampleBelief(draws)
    tbl = outcomes(prob, act_pairs, sample_bel; replicates=Int(replicates), seed=Int(seed),
                   on_error=:throw)
    u = _resolve_utility(utility)
    pt = payoff_table(tbl, u)
    costs = _cost_lookup(action_costs)
    if !isempty(costs)
        Q = Float64.(pt.Q)
        for (i, a) in enumerate(pt.actions)
            c = get(costs, a, 0.0)
            c == 0.0 || (Q[i, :] .-= c)
        end
        pt = PayoffTable(pt.actions, pt.states, Q; standard_errors=pt.standard_errors,
                         replicates=pt.replicates, noise_correlation=pt.noise_correlation)
    end
    bel = belief === nothing ? SampleBelief(tbl) : belief
    base_sym = baseline === nothing ? nothing : Symbol(baseline)
    return DecisionProblem(pt, bel; feasible, baseline=base_sym)
end

# ─── Observation-based study design for EVSI ──────────────────────────────────

struct CAObservationData{T<:Real}
    times::Vector{T}
    reports::Vector{Vector{Any}}
end

struct CAObservationStudy{P<:CAProblem,O<:Observation,T<:Real,M,A} <: AbstractStudyDesign
    prob::P
    obs::O
    times::Vector{T}
    mask::M
    alg::A
    mc_seeds::Vector{UInt64}
end

function _ca_observation_study(prob::CAProblem, obs::Observation; times=nothing,
                               mask=nothing, alg=nothing, n_mc::Integer=1,
                               mc_seed::Integer=0)
    n_mc >= 1 || throw(ArgumentError("n_mc must be at least 1, got $n_mc"))
    alg === nothing || alg isa AbstractScheme ||
        throw(ArgumentError("alg must be nothing or an AbstractScheme, got $(typeof(alg))"))
    t0, t1 = prob.tspan
    T = typeof(t1)
    ts = if times === nothing
        T[t1]
    elseif times isa Real
        T[convert(T, times)]
    else
        sort!(unique!(T[convert(T, t) for t in times]))
    end
    isempty(ts) && throw(ArgumentError("times must be non-empty"))
    for t in ts
        (t0 <= t <= t1) ||
            throw(ArgumentError("observation time $t lies outside prob.tspan $(prob.tspan)"))
    end
    m = mask === nothing ? nothing : BitVector(mask)
    seed_rng = Xoshiro(mc_seed % UInt64)
    mc_seeds = UInt64[rand(seed_rng, UInt64) for _ in 1:Int(n_mc)]
    return CAObservationStudy(prob, obs, ts, m, alg, mc_seeds)
end

function _logmeanexp(xs::AbstractVector{Float64})
    m = maximum(xs)
    isinf(m) && m < 0 && return -Inf
    acc = 0.0
    for x in xs
        acc += exp(x - m)
    end
    return m + log(acc) - log(length(xs))
end

function DecisionAnalysis.simulate_study(rng::AbstractRNG, s::CAObservationStudy, θ)
    p_θ = with_parameters(s.prob, θ)
    sol = simulate(p_θ; rng, alg=s.alg, saveat=s.times)
    reports = Vector{Vector{Any}}(undef, length(s.times))
    for (k, t) in enumerate(s.times)
        obs_seed = rand(rng, UInt64)
        rep = simulate_observation(s.obs, sol(t), round(Int, t); seed=obs_seed, mask=s.mask)
        reports[k] = Vector{Any}(rep)
    end
    return CAObservationData(s.times, reports)
end

function DecisionAnalysis.study_loglikelihood(s::CAObservationStudy,
                                              data::CAObservationData, θ)
    length(data.reports) == length(s.times) ||
        throw(ArgumentError("observation data has $(length(data.reports)) time slices, expected $(length(s.times))"))
    p_θ = with_parameters(s.prob, θ)
    n_mc = length(s.mc_seeds)
    lls = Vector{Float64}(undef, n_mc)
    for m in 1:n_mc
        sol = simulate(p_θ; rng=Xoshiro(s.mc_seeds[m]), alg=s.alg, saveat=s.times)
        ll = 0.0
        for (k, t) in enumerate(s.times)
            ll += observation_logpdf(s.obs, data.reports[k], sol(t))
            ll == -Inf && break
        end
        lls[m] = ll
    end
    return _logmeanexp(lls)
end

function _obs_slice_summary(::Detection, rep::AbstractVector)
    n = 0
    pos = 0
    for y in rep
        y === missing && continue
        n += 1
        (y === true || y == 1) && (pos += 1)
    end
    return n > 0 ? pos / n : 0.0
end

function _obs_slice_summary(::GaussianError, rep::AbstractVector)
    n = 0
    acc = 0.0
    for y in rep
        y === missing && continue
        n += 1
        acc += Float64(y)
    end
    return n > 0 ? acc / n : 0.0
end

function _obs_summary(link::Union{Detection,GaussianError}, data::CAObservationData)
    prefix = link isa Detection ? :detection_rate : :mean_report
    nt = length(data.reports)
    if nt == 1
        return NamedTuple{(prefix,)}((_obs_slice_summary(link, data.reports[1]),))
    end
    ks = ntuple(k -> Symbol(prefix, :_, k), nt)
    vs = ntuple(k -> _obs_slice_summary(link, data.reports[k]), nt)
    return NamedTuple{ks}(vs)
end

function _obs_summary(link::Misclassification, data::CAObservationData)
    ncols = size(link.M, 2)
    n_keep = max(1, ncols - 1)
    nt = length(data.reports)
    ks = Symbol[]
    vs = Float64[]
    for k in 1:nt
        rep = data.reports[k]
        n = count(!ismissing, rep)
        for b in 1:n_keep
            nm = nt == 1 ? Symbol(:class_, b, :_frac) : Symbol(:t, k, :_class_, b, :_frac)
            push!(ks, nm)
            push!(vs, n > 0 ? count(y -> !ismissing(y) && y == b, rep) / n : 0.0)
        end
    end
    return NamedTuple{Tuple(ks)}(Tuple(vs))
end

function DecisionAnalysis.SummaryStatistics(belief::Union{SampleBelief,DecisionProblem},
                                            design::CAObservationStudy;
                                            seed::Union{Nothing,Integer}=nothing,
                                            regression::AbstractRegression=SplineRegression())
    seed === nothing && throw(ArgumentError("give `seed`"))
    rng = Xoshiro(seed)
    b = belief isa SampleBelief ? belief : belief.belief
    n = length(b.weights)
    cols = b.draws
    ks = keys(cols)
    summaries = map(1:n) do i
        θ = NamedTuple{ks}(Tuple(getfield(cols, k)[i] for k in ks))
        data = DecisionAnalysis.simulate_study(rng, design, θ)
        return _obs_summary(design.obs.link, data)
    end
    return SummaryStatistics(summaries; regression)
end

function DecisionAnalysis.study_posterior(::AbstractRNG, ::CAObservationStudy, data, prior;
                                          draws::Integer=1000)
    return throw(ArgumentError("CAObservationStudy has no closed-form conjugate posterior; " *
                               "use SummaryStatistics or ImportanceSampling"))
end

end # module CellularAutomataCoreDecisionAnalysisExt
