# DecisionAnalysis.jl weak-dependency extension entry points.
# Dispatched through Base.get_extension so there are zero method overwrites or hard
# dependencies on DecisionAnalysis.jl.

const _NEEDS_DA = "needs DecisionAnalysis.jl: run `using DecisionAnalysis` first"

function _require_da_ext(fn::Symbol)
    ext = Base.get_extension(CellularAutomataCore, :CellularAutomataCoreDecisionAnalysisExt)
    ext === nothing && throw(ArgumentError("$fn $_NEEDS_DA"))
    return ext
end

"""
    ca_decision_problem(prob::CAProblem, actions, draws; utility, action_costs=nothing,
                        replicates=1, seed=1, baseline=nothing, feasible=nothing,
                        belief=nothing)

Build a `DecisionAnalysis.DecisionProblem` for a [`CAProblem`](@ref) by running
`DecisionAnalysis.outcomes` across management `actions` and parameter `draws` with seeded
common random numbers (CRN) reseeding the counter-based Philox RNG per `(draw, replicate)`.

- `utility`: an `EcologicalInterfaces.AbstractUtility`, a `Symbol` naming an outcome field of
  `outcome(prob, sol)`, or a callable `o -> Real`.
- `action_costs`: optional `Dict`, `NamedTuple`, or vector of `label => cost` pairs deducting a
  fixed cost per action row from the resulting `PayoffTable`.
- `belief`: optional override belief (for example `ScenarioSet` or `CredalSet`); defaults to
  `SampleBelief(tbl)`.

Needs `DecisionAnalysis.jl` (`using DecisionAnalysis`).
"""
function ca_decision_problem(prob::CAProblem, actions, draws; utility,
                             action_costs=nothing, replicates::Integer=1,
                             seed::Integer=1, baseline=nothing, feasible=nothing,
                             belief=nothing)
    ext = _require_da_ext(:ca_decision_problem)
    return ext._ca_decision_problem(prob, actions, draws; utility, action_costs, replicates,
                                    seed, baseline, feasible, belief)
end

"""
    ca_observation_study(prob::CAProblem, obs::Observation; times=nothing, mask=nothing,
                         alg=nothing, n_mc=1, mc_seed=0)

Construct a `CAObservationStudy <: DecisionAnalysis.AbstractStudyDesign` pairing a
[`CAProblem`](@ref) (on any [`Lattice`](@ref) or [`GraphSpace`](@ref), single-layer or
layered) with an [`Observation`](@ref) model ([`Detection`](@ref),
[`Misclassification`](@ref), or [`GaussianError`](@ref), with optional [`Footprint`](@ref)).

- `times`: observation time or collection of times within `prob.tspan` (defaults to
  `prob.tspan[2]`).
- `mask`: optional boolean vector per observation unit selecting observed units (`false`
  entries yield `missing` reports, skipped in [`observation_logpdf`](@ref)).
- `alg`: optional [`AbstractScheme`](@ref) override.
- `n_mc`, `mc_seed`: number of seeded Monte Carlo trajectories averaged in log-likelihood
  evaluation (`study_loglikelihood`) for stochastic cellular automata.

Supports `DecisionAnalysis.simulate_study`, `DecisionAnalysis.study_loglikelihood` (for
`ImportanceSampling` EVSI), and `DecisionAnalysis.SummaryStatistics` (for regression-based
EVSI). Needs `DecisionAnalysis.jl` (`using DecisionAnalysis`).
"""
function ca_observation_study(prob::CAProblem, obs::Observation; times=nothing,
                              mask=nothing, alg=nothing, n_mc::Integer=1,
                              mc_seed::Integer=0)
    ext = _require_da_ext(:ca_observation_study)
    return ext._ca_observation_study(prob, obs; times, mask, alg, n_mc, mc_seed)
end
