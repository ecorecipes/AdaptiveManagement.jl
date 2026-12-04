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
- `static_vs_dynamic_voi`, `dynamic_evpi`, and `value_of_probing` comparing single-period
  myopic `DecisionAnalysis.evpi` against multi-period passive-adaptive, active-adaptive
  (dual-control probing), and dynamic-EVPI values for `AdaptiveModelPOMDP`.
"""
module AdaptiveManagementDecisionAnalysisExt

using AdaptiveManagement: AdaptiveManagement, AdaptiveModelPOMDP, DynamicVOIComparison,
    EcologicalMDP, EcologicalPOMDP, MSEComparison, POMDPDomainError,
    adaptive_value_decomposition, belief_over_models, evaluate_policy, finite_horizon_mdp,
    n_actions, n_states, value_iteration
using DecisionAnalysis: DecisionAnalysis, DecisionProblem, Experiment, FiniteBelief,
    OutcomeTable, PayoffTable, act_now_value, evpi, feasible_actions, feasible_payoff
using LinearAlgebra: dot
using Random: AbstractRNG, Xoshiro

function DecisionAnalysis.PayoffTable(mdp::EcologicalMDP)
    return PayoffTable(copy(mdp.actions), copy(mdp.states), copy(mdp.rewards))
end

function DecisionAnalysis.DecisionProblem(
        pomdp::EcologicalPOMDP,
        b0::AbstractVector{<:Real}
    )
    pt = PayoffTable(pomdp.mdp)
    return DecisionProblem(pt, collect(b0); baseline = pomdp.mdp.baseline)
end

function _to_decision_analysis(pomdp::EcologicalPOMDP, b0::AbstractVector{<:Real})
    problem = DecisionProblem(pomdp, b0)
    exps = Pair{Symbol, Experiment}[
        pomdp.mdp.actions[a] =>
            Experiment(
            copy(pomdp.observation_kernels[a]);
            signals = copy(pomdp.observations),
            states = copy(pomdp.mdp.states)
        )
            for a in 1:n_actions(pomdp)
    ]
    trans = Pair{Symbol, Matrix}[
        pomdp.mdp.actions[a] => copy(pomdp.mdp.transitions[a])
            for a in 1:n_actions(pomdp)
    ]
    return (; problem, experiments = exps, transitions = trans, signal_of = pomdp.signal_of)
end

function AdaptiveManagement.EcologicalPOMDP(
        problem::DecisionProblem, experiments;
        transitions = nothing, discount::Real = 1.0,
        horizon::Union{Nothing, Integer} = nothing,
        signal_of::Symbol = :current
    )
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
        named = Dict{Symbol, AbstractMatrix}(Symbol(k) => v for (k, v) in it)
        [Matrix(named[a]) for a in actions]
    end
    # Build observation matrices over unified signal space
    exp_map = if experiments isa Experiment
        Dict{Symbol, Experiment}(a => experiments for a in actions)
    else
        it = experiments isa AbstractVector ? experiments : pairs(experiments)
        Dict{Symbol, Experiment}(Symbol(k) => v for (k, v) in it)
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
    T_el = promote_type(
        eltype(Q), typeof(discount), (eltype(M) for M in trans_mats)...,
        (eltype(M) for M in obs_mats)...
    )
    # Keep baseline only if feasible
    base = problem.baseline !== nothing && problem.baseline in actions ? problem.baseline :
        nothing
    return EcologicalPOMDP(
        states, actions, all_signals,
        [Matrix{T_el}(M) for M in trans_mats],
        [Matrix{T_el}(M) for M in obs_mats], Matrix{T_el}(Q);
        discount = T_el(discount), horizon, baseline = base, signal_of
    )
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
            push!(
                rows,
                (;
                    draw = i, action = res.procedure_name, replicate = 1,
                    model_index = res.replicate_model_index[i],
                    mean_yield = res.replicate_yields[i], aav = res.replicate_aavs[i],
                    p_above_bmsy = res.replicate_p_above_bmsy[i],
                    p_below_blim = res.replicate_p_below_blim[i],
                    survived = res.replicate_collapsed[i] ? 0.0 : 1.0,
                    terminal_biomass = res.replicate_terminal_biomass[i],
                )
            )
        end
    end
    return OutcomeTable(
        rows;
        outcomes = [
            :mean_yield, :aav, :p_above_bmsy, :p_below_blim,
            :survived, :terminal_biomass,
        ],
        parameters = [:model_index]
    )
end

function _ext_averaged_mdp(am::AdaptiveModelPOMDP, w::Vector{Float64})
    nx, na = length(am.physical_states), length(am.actions)
    nm = length(am.models)
    Ts = [zeros(Float64, nx, nx) for _ in 1:na]
    R = zeros(Float64, na, nx)
    for m in 1:nm
        wm = w[m]
        wm <= 0.0 && continue
        R .+= wm .* Float64.(am.models[m].rewards)
        for a in 1:na
            Ts[a] .+= wm .* Float64.(am.models[m].transitions[a])
        end
    end
    return EcologicalMDP(
        am.physical_states, am.actions, Ts, R;
        discount = Float64(am.models[1].discount),
        horizon = am.models[1].horizon, baseline = am.models[1].baseline
    )
end

function _eval_nonstationary_mdp(mdp::EcologicalMDP, policies::Matrix{Int})
    H, nx = size(policies)
    γ = Float64(mdp.discount)
    V = zeros(Float64, nx)
    for t in H:-1:1
        V_new = Vector{Float64}(undef, nx)
        for x in 1:nx
            a = policies[t, x]
            V_new[x] = Float64(mdp.rewards[a, x]) +
                γ * dot(view(mdp.transitions[a], :, x), V)
        end
        V = V_new
    end
    return V
end

function _static_vs_dynamic_voi(
        am_pomdp::AdaptiveModelPOMDP, b0::AbstractVector{<:Real};
        horizon::Union{Nothing, Integer} = am_pomdp.pomdp.mdp.horizon,
        tol::Real = 1.0e-3, solver::Symbol = :sarsop,
        n_beliefs::Integer = 64, rng::AbstractRNG = Xoshiro(1)
    )
    ns = n_states(am_pomdp)
    length(b0) == ns ||
        throw(POMDPDomainError("joint belief length $(length(b0)) != $ns"))
    b0_f = Float64[Float64(v) for v in b0]

    # Single-period myopic static VOI via DecisionAnalysis
    dp_static = DecisionProblem(am_pomdp.pomdp, b0_f)
    static_act = Float64(act_now_value(dp_static))
    static_evpi_val = Float64(evpi(dp_static))
    static_perf = static_act + static_evpi_val

    # Multi-period four-way adaptive decomposition
    decomp = adaptive_value_decomposition(
        am_pomdp.pomdp, b0_f; horizon, tol, solver, n_beliefs, rng
    )

    # Multi-period structural-only EVPI (value of resolving model identity given observed x)
    nx = length(am_pomdp.physical_states)
    nm = length(am_pomdp.models)
    w = belief_over_models(am_pomdp, b0_f)
    avg_mdp = _ext_averaged_mdp(am_pomdp, w)
    v_models = Vector{Vector{Float64}}(undef, nm)
    v_avg = Vector{Vector{Float64}}(undef, nm)
    if horizon !== nothing
        H = Int(horizon)
        avg_fh = finite_horizon_mdp(avg_mdp; horizon = H)
        for m in 1:nm
            v_models[m] = Float64.(vec(view(finite_horizon_mdp(am_pomdp.models[m]; horizon = H).values, 1, :)))
            v_avg[m] = _eval_nonstationary_mdp(am_pomdp.models[m], avg_fh.policies)
        end
    else
        vi_tol = min(Float64(tol) * 1.0e-4, 1.0e-10)
        avg_pol = value_iteration(avg_mdp; tol = vi_tol)
        for m in 1:nm
            v_models[m] = Float64.(value_iteration(am_pomdp.models[m]; tol = vi_tol).values)
            v_avg[m] = Float64.(evaluate_policy(am_pomdp.models[m], avg_pol))
        end
    end
    perf_struct = 0.0
    nolearn_struct = 0.0
    for m in 1:nm
        off = (m - 1) * nx
        for x in 1:nx
            bm = b0_f[off + x]
            perf_struct += bm * v_models[m][x]
            nolearn_struct += bm * v_avg[m][x]
        end
    end
    struct_evpi = max(0.0, perf_struct - nolearn_struct)

    dyn_evpi = max(0.0, decomp.evpi)
    vol = max(0.0, decomp.value_of_learning)
    vop = max(0.0, decomp.value_of_probing)
    gap = dyn_evpi - static_evpi_val
    return DynamicVOIComparison(
        static_evpi_val,
        static_act,
        static_perf,
        decomp.fixed_plan,
        decomp.passive,
        decomp.active,
        decomp.active_upper,
        decomp.perfect,
        dyn_evpi,
        struct_evpi,
        vol,
        vop,
        gap,
        vol > static_evpi_val + 1.0e-9,
        dyn_evpi > static_evpi_val + 1.0e-9,
        decomp.horizon,
        decomp.discount,
        decomp
    )
end

function _dynamic_evpi(
        am_pomdp::AdaptiveModelPOMDP, b0::AbstractVector{<:Real};
        horizon::Union{Nothing, Integer} = am_pomdp.pomdp.mdp.horizon,
        tol::Real = 1.0e-3, solver::Symbol = :sarsop,
        n_beliefs::Integer = 64, rng::AbstractRNG = Xoshiro(1)
    )
    return _static_vs_dynamic_voi(
        am_pomdp, b0; horizon, tol, solver, n_beliefs, rng
    ).dynamic_evpi
end

function _value_of_probing(
        am_pomdp::AdaptiveModelPOMDP, b0::AbstractVector{<:Real};
        horizon::Union{Nothing, Integer} = am_pomdp.pomdp.mdp.horizon,
        tol::Real = 1.0e-3, solver::Symbol = :sarsop,
        n_beliefs::Integer = 64, rng::AbstractRNG = Xoshiro(1)
    )
    return _static_vs_dynamic_voi(
        am_pomdp, b0; horizon, tol, solver, n_beliefs, rng
    ).value_of_probing
end

end # module AdaptiveManagementDecisionAnalysisExt
