"""
    AdaptiveManagementDecisionAnalysisExt

Bidirectional bridge between `AdaptiveManagement.jl` and `DecisionAnalysis.jl`:

- `DecisionAnalysis.PayoffTable(mdp::EcologicalMDP)` and
  `DecisionAnalysis.DecisionProblem(pomdp::EcologicalPOMDP, b0)`.
- `to_decision_analysis(pomdp, b0)` exporting `(; problem, experiments, transitions,
  signal_of)` directly for `DecisionAnalysis.adaptive_management`.
- `EcologicalPOMDP(problem::DecisionProblem, experiments; transitions, discount, horizon,
  signal_of)` lifting a `DecisionAnalysis` sequential problem into `AdaptiveManagement`'s
  scalable POMDP solvers.
- `DecisionAnalysis.OutcomeTable(comp::MSEComparison)` converting CRN closed-loop MSE
  replicate metrics into a `DecisionAnalysis.OutcomeTable` for robust rules and VOI.
"""
module AdaptiveManagementDecisionAnalysisExt

using AdaptiveManagement: AdaptiveManagement, EcologicalMDP, EcologicalPOMDP, MSEComparison,
                          POMDPDomainError, n_actions, n_states
using DecisionAnalysis: DecisionAnalysis, DecisionProblem, Experiment, FiniteBelief,
                        OutcomeTable, PayoffTable, feasible_actions, feasible_payoff

function DecisionAnalysis.PayoffTable(mdp::EcologicalMDP)
    return PayoffTable(copy(mdp.actions), copy(mdp.states), copy(mdp.rewards))
end

function DecisionAnalysis.DecisionProblem(pomdp::EcologicalPOMDP,
                                          b0::AbstractVector{<:Real})
    pt = PayoffTable(pomdp.mdp)
    return DecisionProblem(pt, collect(b0); baseline=pomdp.mdp.baseline)
end

function _to_decision_analysis(pomdp::EcologicalPOMDP, b0::AbstractVector{<:Real})
    problem = DecisionProblem(pomdp, b0)
    exps = Pair{Symbol,Experiment}[pomdp.mdp.actions[a] =>
                                       Experiment(copy(pomdp.observation_kernels[a]);
                                                  signals=copy(pomdp.observations),
                                                  states=copy(pomdp.mdp.states))
                                   for a in 1:n_actions(pomdp)]
    trans = Pair{Symbol,Matrix}[pomdp.mdp.actions[a] => copy(pomdp.mdp.transitions[a])
                                for a in 1:n_actions(pomdp)]
    return (; problem, experiments=exps, transitions=trans, signal_of=pomdp.signal_of)
end

function AdaptiveManagement.EcologicalPOMDP(problem::DecisionProblem, experiments;
                                            transitions=nothing, discount::Real=1.0,
                                            horizon::Union{Nothing,Integer}=nothing,
                                            signal_of::Symbol=:current)
    actions = feasible_actions(problem)
    Q = feasible_payoff(problem).Q
    states = copy(problem.payoff.states)
    ns, na = length(states), length(actions)
    # Build transitions
    trans_mats = if transitions === nothing
        [Matrix{Float64}(I_mat(ns)) for _ in 1:na]
    elseif transitions isa AbstractMatrix{<:Real}
        [Matrix(transitions) for _ in 1:na]
    else
        it = transitions isa AbstractVector ? transitions : pairs(transitions)
        named = Dict{Symbol,AbstractMatrix}(Symbol(k) => v for (k, v) in it)
        [Matrix(named[a]) for a in actions]
    end
    # Build observation matrices over unified signal space
    exp_map = if experiments isa Experiment
        Dict{Symbol,Experiment}(a => experiments for a in actions)
    else
        it = experiments isa AbstractVector ? experiments : pairs(experiments)
        Dict{Symbol,Experiment}(Symbol(k) => v for (k, v) in it)
    end
    all_signals = Symbol[]
    for a in actions
        haskey(exp_map, a) || continue
        for s in exp_map[a].signals
            s in all_signals || push!(all_signals, s)
        end
    end
    isempty(all_signals) && push!(all_signals, :none)
    no = length(all_signals)
    obs_mats = Matrix[]
    for a in actions
        if haskey(exp_map, a)
            e = exp_map[a]
            M = zeros(eltype(e.likelihood), no, ns)
            for (r, sig) in enumerate(e.signals)
                idx = findfirst(==(sig), all_signals)
                M[idx, :] = view(e.likelihood, r, :)
            end
            push!(obs_mats, M)
        else
            M = zeros(Int, no, ns)
            M[1, :] .= 1
            push!(obs_mats, M)
        end
    end
    T_el = promote_type(eltype(Q), typeof(discount), (eltype(M) for M in trans_mats)...,
                        (eltype(M) for M in obs_mats)...)
    # Keep baseline only if feasible
    base = problem.baseline !== nothing && problem.baseline in actions ? problem.baseline :
           nothing
    return EcologicalPOMDP(states, actions, all_signals,
                           [Matrix{T_el}(M) for M in trans_mats],
                           [Matrix{T_el}(M) for M in obs_mats], Matrix{T_el}(Q);
                           discount=T_el(discount), horizon, baseline=base, signal_of)
end

function I_mat(n::Int)
    M = zeros(Float64, n, n)
    for i in 1:n
        M[i, i] = 1.0
    end
    return M
end

function DecisionAnalysis.OutcomeTable(comp::MSEComparison)
    rows = NamedTuple[]
    for res in comp.results
        for i in 1:(res.n_replicates)
            push!(rows,
                  (; draw=i, action=res.procedure_name, replicate=1,
                   model_index=res.replicate_model_index[i],
                   mean_yield=res.replicate_yields[i], aav=res.replicate_aavs[i],
                   p_above_bmsy=res.replicate_p_above_bmsy[i],
                   p_below_blim=res.replicate_p_below_blim[i],
                   survived=res.replicate_collapsed[i] ? 0.0 : 1.0,
                   terminal_biomass=res.replicate_terminal_biomass[i]))
        end
    end
    return OutcomeTable(rows;
                        outcomes=[:mean_yield, :aav, :p_above_bmsy, :p_below_blim,
                                  :survived, :terminal_biomass],
                        parameters=[:model_index])
end

end # module AdaptiveManagementDecisionAnalysisExt
