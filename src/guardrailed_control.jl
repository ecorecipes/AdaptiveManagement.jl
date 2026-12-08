# Chance-constrained / guardrailed MDP control, risk-sensitive Bellman backups
# (entropic exponential-utility and coherent CVaR), and particle-filter guardrailed
# Ecological Model Predictive Control (MPC).

# ------------------------------------------------------------------------------
# Probabilistic Safe Minimum Standard Guardrails for Finite MDPs
# ------------------------------------------------------------------------------

"""
    ResilienceGuardrailSpec(name::Symbol, scores::AbstractMatrix{<:Real},
                            threshold::Real, min_prob::Real)

Specification of a probabilistic Safe Minimum Standard (chance constraint) on a latent
resilience metric over an [`EcologicalMDP`](@ref):

    P(R(a, s) ≥ threshold) ≥ min_prob

Fields:
- `name::Symbol`: unique identifier for the guardrail (for example `:recovery_rate` or
  `:resilience_floor`).
- `scores::Matrix{Float64}`: action-by-state matrix `scores[a, s]` of latent resilience
  values matching `mdp.rewards` orientation (rows = actions, columns = states).
- `threshold::Float64`: minimum acceptable resilience threshold `τ`.
- `min_prob::Float64`: minimum required satisfaction probability `c ∈ [0, 1]`.
"""
struct ResilienceGuardrailSpec
    name::Symbol
    scores::Matrix{Float64}
    threshold::Float64
    min_prob::Float64

    function ResilienceGuardrailSpec(
            name::Symbol, scores::Matrix{Float64}, threshold::Float64, min_prob::Float64
        )
        isempty(scores) &&
            throw(MDPDomainError("guardrail :$name scores matrix must not be empty"))
        all(isfinite, scores) ||
            throw(MDPDomainError("guardrail :$name scores matrix contains non-finite entries"))
        isfinite(threshold) ||
            throw(ArgumentError("guardrail :$name threshold must be finite, got $threshold"))
        (isfinite(min_prob) && 0.0 <= min_prob <= 1.0) ||
            throw(ArgumentError("guardrail :$name min_prob must lie in [0, 1], got $min_prob"))
        return new(name, copy(scores), threshold, min_prob)
    end
end

function ResilienceGuardrailSpec(
        name::Symbol, scores::AbstractMatrix{<:Real}, threshold::Real, min_prob::Real
    )
    return ResilienceGuardrailSpec(
        name, Matrix{Float64}(scores), Float64(threshold), Float64(min_prob)
    )
end

"""
    GuardrailedCMDP(mdp::EcologicalMDP,
                    guardrails::AbstractVector{ResilienceGuardrailSpec};
                    initial_belief = nothing)

A discounted chance-constrained (guardrailed) Markov decision process imposing probabilistic
Safe Minimum Standards over the discounted state-action occupation measure `μ(a, s)`:

    maximise    ∑_{a, s} R[a, s] μ(a, s)
    subject to  ∑_a μ(a, s′) - γ ∑_{a, s} T[a][s′, s] μ(a, s) = μ_0[s′]   ∀ s′ ∈ S
                ∑_{a, s} I(R_k[a, s] ≥ τ_k) μ(a, s) ≥ c_k ∑_{a, s} μ(a, s)   ∀ k
                μ(a, s) ≥ 0

Because flow conservation enforces `∑_{a, s} μ(a, s) = 1 / (1 - γ)`, each guardrail
constraint is equivalently `(1 - γ) ∑_{a, s} I(R_k[a, s] ≥ τ_k) μ(a, s) ≥ c_k`, whose dual
multiplier `y_k ≥ 0` is the exact marginal shadow price `-∂V* / ∂c_k`.

When `initial_belief === nothing`, defaults to the uniform distribution over `mdp.states`.
Requires `0 ≤ mdp.discount < 1`.
"""
struct GuardrailedCMDP
    mdp::EcologicalMDP{Float64}
    initial_belief::Vector{Float64}
    guardrails::Vector{ResilienceGuardrailSpec}
end

function GuardrailedCMDP(
        mdp::EcologicalMDP,
        guardrails::AbstractVector{ResilienceGuardrailSpec};
        initial_belief::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    Float64(mdp.discount) < 1.0 ||
        throw(MDPDomainError("GuardrailedCMDP requires discount < 1, got $(mdp.discount)"))
    ns, na = n_states(mdp), n_actions(mdp)
    isempty(guardrails) &&
        throw(MDPDomainError("GuardrailedCMDP requires at least one ResilienceGuardrailSpec"))
    _check_unique_labels(
        Symbol[g.name for g in guardrails], "guardrail names", MDPDomainError
    )
    for g in guardrails
        size(g.scores) == (na, ns) ||
            throw(
            MDPDomainError(
                "guardrail :$(g.name) scores must have size ($na, $ns) " *
                    "(actions × states), got $(size(g.scores))"
            )
        )
    end
    b0 = if initial_belief === nothing
        fill(1.0 / ns, ns)
    else
        _check_probability_vector(initial_belief, ns, "initial_belief", MDPDomainError)
        Float64[Float64(v) for v in initial_belief]
    end
    mdp_f = EcologicalMDP{Float64}(
        copy(mdp.states), copy(mdp.actions),
        Matrix{Float64}[Matrix{Float64}(M) for M in mdp.transitions],
        Matrix{Float64}(mdp.rewards), Float64(mdp.discount), mdp.horizon, mdp.baseline
    )
    return GuardrailedCMDP(mdp_f, b0, collect(ResilienceGuardrailSpec, guardrails))
end

"""
    GuardrailedCMDPProgram

Solver-agnostic JuMP occupation-measure linear programme constructed by
[`guardrailed_cmdp_program`](@ref) for a [`GuardrailedCMDP`](@ref).

Fields:
- `gcmdp::GuardrailedCMDP`: underlying guardrailed CMDP.
- `model::JuMP.Model`: JuMP linear programme.
- `occupation::Matrix{JuMP.VariableRef}`: occupation-measure variables `μ[a, s] ≥ 0`.
- `flow_constraints::Vector{JuMP.ConstraintRef}`: state flow-conservation equalities.
- `guardrail_constraints::Vector{JuMP.ConstraintRef}`: discounted occupancy chance
  constraints `(1 - γ) ∑_{a, s} I_k[a, s] μ[a, s] ≥ c_k`.
- `indicators::Vector{Matrix{Float64}}`: binary satisfaction indicator matrices `I_k[a, s]`.
"""
struct GuardrailedCMDPProgram
    gcmdp::GuardrailedCMDP
    model::JuMP.Model
    occupation::Matrix{JuMP.VariableRef}
    flow_constraints::Vector{JuMP.ConstraintRef}
    guardrail_constraints::Vector{JuMP.ConstraintRef}
    indicators::Vector{Matrix{Float64}}
end

"""
    GuardrailedCMDPResult

Solution and coerced-resilience diagnostic of a [`GuardrailedCMDP`](@ref) returned by
[`solve_guardrailed_cmdp`](@ref).

Fields:
- `policy::MDPPolicy{Float64}`: optimal stationary guardrailed policy (randomised or pure).
- `unconstrained_policy::MDPPolicy{Float64}`: unconstrained optimal MDP policy.
- `occupation_measure::Matrix{Float64}`: optimal discounted occupation measure `μ[a, s]`.
- `unconstrained_value::Float64`: unconstrained expected discounted reward `μ_0 ⋅ V*_unc`.
- `guardrailed_value::Float64`: optimal guardrailed expected discounted reward.
- `shadow_cost::Float64`: exact reward shadow cost `unconstrained_value - guardrailed_value ≥ 0`.
- `shadow_prices::Vector{Float64}`: exact LP dual shadow prices `y_k = -∂V*/∂c_k ≥ 0`.
- `flow_duals::Vector{Float64}`: exact LP dual values `v*(s)` of the flow constraints
  (satisfying strong duality `guardrailed_value == μ_0 ⋅ v* - c ⋅ y`).
- `satisfaction_probabilities::Vector{Float64}`: achieved discounted occupancy satisfaction
  probability `(1 - γ) ∑ I_k μ*` for each guardrail.
- `unconstrained_satisfaction::Vector{Float64}`: satisfaction probability achieved by the
  unconstrained optimal policy for each guardrail.
- `min_probs::Vector{Float64}`: required minimum probabilities `c_k`.
- `guardrail_names::Vector{Symbol}`: guardrail identifiers.
- `unconstrained_violates::Vector{Symbol}`: guardrails breached by the unconstrained policy.
- `guardrail_breach_detected::Bool`: `true` iff `!isempty(unconstrained_violates)`.
- `baseline_erosion_detected::Bool`: `true` iff `mdp.baseline !== nothing` and the
  unconstrained policy degrades expected discounted resilience below the baseline action.
- `coerced_detected::Bool`: `guardrail_breach_detected || baseline_erosion_detected`.
- `status::Symbol`: solver termination status (`:optimal`, `:infeasible`, etc.).
- `feasible::Bool`: whether an optimal feasible guardrailed policy exists.
"""
struct GuardrailedCMDPResult
    policy::MDPPolicy{Float64}
    unconstrained_policy::MDPPolicy{Float64}
    occupation_measure::Matrix{Float64}
    unconstrained_value::Float64
    guardrailed_value::Float64
    shadow_cost::Float64
    shadow_prices::Vector{Float64}
    flow_duals::Vector{Float64}
    satisfaction_probabilities::Vector{Float64}
    unconstrained_satisfaction::Vector{Float64}
    min_probs::Vector{Float64}
    guardrail_names::Vector{Symbol}
    unconstrained_violates::Vector{Symbol}
    guardrail_breach_detected::Bool
    baseline_erosion_detected::Bool
    coerced_detected::Bool
    status::Symbol
    feasible::Bool
end

function _guardrail_indicator(g::ResilienceGuardrailSpec)
    na, ns = size(g.scores)
    ind = Matrix{Float64}(undef, na, ns)
    τ = g.threshold
    @inbounds for s in 1:ns, a in 1:na
        ind[a, s] = g.scores[a, s] >= τ ? 1.0 : 0.0
    end
    return ind
end

function _policy_occupation_measure(
        mdp::EcologicalMDP{Float64}, pol::MDPPolicy{Float64}, μ0::Vector{Float64}
    )
    ns, na = n_states(mdp), n_actions(mdp)
    P = Matrix{Float64}(policy_transition_matrix(mdp, pol))
    γ = mdp.discount
    A = Matrix{Float64}(I, ns, ns) .- γ .* P
    d = max.(A \ μ0, 0.0)
    X = zeros(Float64, na, ns)
    ap = pol.action_probabilities
    if pol.is_randomized && ap !== nothing
        @inbounds for s in 1:ns, a in 1:na
            X[a, s] = ap[a, s] * d[s]
        end
    else
        @inbounds for s in 1:ns
            X[pol.policy[s], s] = d[s]
        end
    end
    return X
end

function _constant_action_occupation(
        mdp::EcologicalMDP{Float64}, action_idx::Int, μ0::Vector{Float64}
    )
    ns, na = n_states(mdp), n_actions(mdp)
    P = mdp.transitions[action_idx]
    A = Matrix{Float64}(I, ns, ns) .- mdp.discount .* P
    d = max.(A \ μ0, 0.0)
    X = zeros(Float64, na, ns)
    @inbounds for s in 1:ns
        X[action_idx, s] = d[s]
    end
    return X
end

"""
    guardrailed_cmdp_program(gcmdp::GuardrailedCMDP; optimizer = nothing) -> GuardrailedCMDPProgram
    guardrailed_cmdp_program(gcmdp::GuardrailedCMDP, optimizer) -> GuardrailedCMDPProgram

Construct the solver-agnostic JuMP occupation-measure linear programme for `gcmdp`:

    maximise    ∑_{a, s} R[a, s] μ[a, s]
    subject to  ∑_a μ[a, s′] - γ ∑_{a, s} T[a][s′, s] μ[a, s] = μ_0[s′]   ∀ s′ ∈ S
                (1 - γ) ∑_{a, s} I(R_k[a, s] ≥ τ_k) μ[a, s] ≥ c_k         ∀ k = 1, …, K
                μ[a, s] ≥ 0

Pass any MathOptInterface-compatible `optimizer` (such as `HiGHS.Optimizer`) to attach it
to the model, or omit `optimizer` to inspect the solver-agnostic JuMP formulation.
"""
function guardrailed_cmdp_program(gcmdp::GuardrailedCMDP; optimizer = nothing)
    mdp = gcmdp.mdp
    na, ns = n_actions(mdp), n_states(mdp)
    γ = mdp.discount
    one_minus_γ = 1.0 - γ
    model = optimizer === nothing ? JuMP.Model() : JuMP.Model(optimizer)
    x = JuMP.@variable(model, [1:na, 1:ns], lower_bound = 0.0)
    JuMP.@objective(
        model, Max,
        sum(mdp.rewards[a, s] * x[a, s] for a in 1:na, s in 1:ns)
    )
    flow = JuMP.ConstraintRef[]
    for s2 in 1:ns
        con = JuMP.@constraint(
            model,
            sum(x[a, s2] for a in 1:na) -
                γ * sum(mdp.transitions[a][s2, s] * x[a, s] for a in 1:na, s in 1:ns) ==
                gcmdp.initial_belief[s2]
        )
        push!(flow, con)
    end
    gcons = JuMP.ConstraintRef[]
    inds = Matrix{Float64}[]
    for g in gcmdp.guardrails
        ind = _guardrail_indicator(g)
        push!(inds, ind)
        con = JuMP.@constraint(
            model,
            one_minus_γ * sum(ind[a, s] * x[a, s] for a in 1:na, s in 1:ns) >= g.min_prob
        )
        push!(gcons, con)
    end
    return GuardrailedCMDPProgram(
        gcmdp, model, Matrix{JuMP.VariableRef}(x), flow, gcons, inds
    )
end

function guardrailed_cmdp_program(gcmdp::GuardrailedCMDP, optimizer)
    return guardrailed_cmdp_program(gcmdp; optimizer)
end

"""
    solve_guardrailed_cmdp(gcmdp::GuardrailedCMDP, optimizer;
                           verbose = false, check_feasible = true) -> GuardrailedCMDPResult
    solve_guardrailed_cmdp(gcmdp::GuardrailedCMDP; optimizer,
                           verbose = false, check_feasible = true) -> GuardrailedCMDPResult

Solve `gcmdp` via its solver-agnostic JuMP occupation-measure linear programme
([`guardrailed_cmdp_program`](@ref)) using `optimizer` (for example `HiGHS.Optimizer`).

Computes the unconstrained optimal MDP policy for comparison, detects coerced resilience
(`coerced_detected`), extracts the optimal stationary (possibly randomised) guardrailed
policy, and returns exact reward shadow cost and LP dual shadow prices `y_k ≥ 0`. Throws
[`MDPDomainError`](@ref) if infeasible and `check_feasible = true`.
"""
function solve_guardrailed_cmdp(
        gcmdp::GuardrailedCMDP, optimizer;
        verbose::Bool = false, check_feasible::Bool = true
    )
    optimizer === nothing &&
        throw(ArgumentError("solve_guardrailed_cmdp requires a JuMP optimizer (e.g. HiGHS.Optimizer)"))
    mdp = gcmdp.mdp
    na, ns = n_actions(mdp), n_states(mdp)
    γ = mdp.discount
    one_minus_γ = 1.0 - γ
    μ0 = gcmdp.initial_belief
    ng = length(gcmdp.guardrails)
    gnames = Symbol[g.name for g in gcmdp.guardrails]
    c_req = Float64[g.min_prob for g in gcmdp.guardrails]

    # Unconstrained benchmark and coerced-resilience detection
    unc_pol = policy_iteration(mdp)
    unc_val = Float64(dot(μ0, unc_pol.values))
    X_unc = _policy_occupation_measure(mdp, unc_pol, μ0)
    inds = Matrix{Float64}[_guardrail_indicator(g) for g in gcmdp.guardrails]
    unc_sat = Float64[
        clamp(one_minus_γ * sum(inds[k][a, s] * X_unc[a, s] for a in 1:na, s in 1:ns), 0.0, 1.0)
            for k in 1:ng
    ]
    unc_violates = Symbol[
        gnames[k] for k in 1:ng if unc_sat[k] < c_req[k] - 1.0e-9
    ]
    guardrail_breach = !isempty(unc_violates)

    baseline_erosion = false
    if mdp.baseline !== nothing
        b_idx = _resolve_index(mdp.actions, mdp.baseline, "baseline", MDPDomainError)
        X_base = _constant_action_occupation(mdp, b_idx, μ0)
        for k in 1:ng
            sc = gcmdp.guardrails[k].scores
            e_unc = one_minus_γ * sum(sc[a, s] * X_unc[a, s] for a in 1:na, s in 1:ns)
            e_base = one_minus_γ * sum(sc[a, s] * X_base[a, s] for a in 1:na, s in 1:ns)
            if e_unc < e_base - 1.0e-9
                baseline_erosion = true
                break
            end
        end
    end
    coerced = guardrail_breach || baseline_erosion

    # Solve occupation-measure LP
    prog = guardrailed_cmdp_program(gcmdp; optimizer)
    verbose || JuMP.set_silent(prog.model)
    JuMP.optimize!(prog.model)
    term = JuMP.termination_status(prog.model)
    is_opt = term == JuMP.MOI.OPTIMAL || term == JuMP.MOI.ALMOST_OPTIMAL
    if !is_opt
        status = Symbol(lowercase(string(term)))
        check_feasible &&
            throw(MDPDomainError("guardrailed CMDP could not be solved to optimality (status: $status)"))
        empty_pol = MDPPolicy{Float64}(
            copy(mdp.states), copy(mdp.actions), ones(Int, ns),
            nothing, zeros(Float64, ns), zeros(Float64, na, ns),
            :guardrailed_cmdp, 0, Inf, false, false
        )
        return GuardrailedCMDPResult(
            empty_pol, unc_pol, zeros(Float64, na, ns), unc_val, NaN, NaN,
            fill(NaN, ng), fill(NaN, ns), fill(NaN, ng), unc_sat, c_req,
            gnames, unc_violates, guardrail_breach, baseline_erosion, coerced,
            status, false
        )
    end

    X = max.(Float64.(JuMP.value.(prog.occupation)), 0.0)
    Π = zeros(Float64, na, ns)
    det_pol = Vector{Int}(undef, ns)
    is_rand = false
    for s in 1:ns
        col_sum = sum(view(X, :, s))
        if col_sum > 1.0e-12
            for a in 1:na
                Π[a, s] = X[a, s] / col_sum
            end
            best_a = argmax(view(Π, :, s))
            det_pol[s] = best_a
            if Π[best_a, s] < 1.0 - 1.0e-7
                is_rand = true
            end
        else
            best_a = unc_pol.policy[s]
            Π[best_a, s] = 1.0
            det_pol[s] = best_a
        end
    end
    V = Vector{Float64}(evaluate_policy(mdp, Π))
    Q = Matrix{Float64}(_compute_q_values(mdp, V))
    obj_raw = JuMP.objective_value(prog.model)
    obj = obj_raw isa Real ? Float64(obj_raw) :
        throw(MDPDomainError("expected scalar guardrailed CMDP objective, got $(typeof(obj_raw))"))
    shadow_cost = max(0.0, unc_val - obj)
    sat_probs = Float64[
        clamp(one_minus_γ * sum(inds[k][a, s] * X[a, s] for a in 1:na, s in 1:ns), 0.0, 1.0)
            for k in 1:ng
    ]

    shadow_prices = zeros(Float64, ng)
    flow_duals = zeros(Float64, ns)
    if JuMP.has_duals(prog.model)
        for k in 1:ng
            # In JuMP, shadow_price on a `>= c_k` constraint in a Max LP is the objective
            # gain per unit relaxation (decreasing c_k), i.e. y_k = -∂V*/∂c_k >= 0.
            sp = Float64(JuMP.shadow_price(prog.guardrail_constraints[k]))
            shadow_prices[k] = sp > 0.0 ? sp : 0.0
        end
        for s in 1:ns
            flow_duals[s] = Float64(JuMP.shadow_price(prog.flow_constraints[s]))
        end
    end

    pol = MDPPolicy{Float64}(
        copy(mdp.states), copy(mdp.actions), det_pol,
        is_rand ? Π : nothing, V, Q, :guardrailed_cmdp, 1, 0.0, true, is_rand
    )
    return GuardrailedCMDPResult(
        pol, unc_pol, X, unc_val, obj, shadow_cost, shadow_prices, flow_duals,
        sat_probs, unc_sat, c_req, gnames, unc_violates, guardrail_breach,
        baseline_erosion, coerced, :optimal, true
    )
end

function solve_guardrailed_cmdp(
        gcmdp::GuardrailedCMDP; optimizer,
        verbose::Bool = false, check_feasible::Bool = true
    )
    return solve_guardrailed_cmdp(gcmdp, optimizer; verbose, check_feasible)
end

# ------------------------------------------------------------------------------
# Risk-Sensitive MDPs: Entropic (Howard–Matheson) & Coherent CVaR Backups
# ------------------------------------------------------------------------------

"""
    RiskSensitiveMDP(mdp::EcologicalMDP; mode = :entropic, risk_param = -0.5,
                     cvar_alpha = 0.2, horizon = mdp.horizon)

Dynamic risk-sensitive Markov decision process wrapping an [`EcologicalMDP`](@ref) under
Ruszczyński (2010) time-consistent one-step risk measures:

- `mode = :entropic`: exponential-utility (Howard–Matheson) certainty equivalent
  `ρ_θ(V) = (1 / θ) log(E[exp(θ V)])` with risk parameter `θ = risk_param` (`θ < 0`
  risk-averse, `θ = 0` risk-neutral, `θ > 0` risk-seeking).
- `mode = :cvar`: coherent lower-tail Conditional Value-at-Risk `CVaR_α(V)` over the worst
  `α = cvar_alpha ∈ (0, 1]` fraction of transition outcomes (`α = 1` reduces identically to
  risk-neutral expectation; `α → 0⁺` approaches minimax worst-case).

Solved by [`solve_risk_sensitive_mdp`](@ref).
"""
struct RiskSensitiveMDP{T <: Real}
    mdp::EcologicalMDP{T}
    mode::Symbol
    risk_param::Float64
    cvar_alpha::Float64
    horizon::Union{Nothing, Int}
end

function RiskSensitiveMDP(
        mdp::EcologicalMDP{T};
        mode::Symbol = :entropic,
        risk_param::Real = -0.5,
        cvar_alpha::Real = 0.2,
        horizon::Union{Nothing, Integer} = mdp.horizon
    ) where {T}
    mode in (:entropic, :cvar) ||
        throw(ArgumentError("mode must be :entropic or :cvar, got :$mode"))
    isfinite(risk_param) ||
        throw(ArgumentError("risk_param must be finite, got $risk_param"))
    (isfinite(cvar_alpha) && 0.0 < cvar_alpha <= 1.0) ||
        throw(ArgumentError("cvar_alpha must lie in (0, 1], got $cvar_alpha"))
    h = if horizon === nothing
        nothing
    else
        horizon >= 1 || throw(ArgumentError("horizon must be at least 1, got $horizon"))
        Int(horizon)
    end
    return RiskSensitiveMDP{T}(mdp, mode, Float64(risk_param), Float64(cvar_alpha), h)
end

"""
    RiskSensitiveMDPResult

Solution of a [`RiskSensitiveMDP`](@ref) returned by [`solve_risk_sensitive_mdp`](@ref),
including certainty-equivalent comparison against the matching risk-neutral optimum.

Fields:
- `policy::MDPPolicy{Float64}`: optimal risk-sensitive stationary (or period-1) policy.
- `values::Vector{Float64}`: risk-sensitive certainty-equivalent value function `V_rs(s)`.
- `q_values::Matrix{Float64}`: risk-sensitive state-action value matrix `Q_rs[a, s]`.
- `risk_neutral_policy::MDPPolicy{Float64}`: matching risk-neutral optimal policy.
- `risk_neutral_values::Vector{Float64}`: matching risk-neutral optimal value `V_rn(s)`.
- `expected_values_under_policy::Vector{Float64}`: risk-neutral expected value achieved by
  executing the risk-sensitive `policy`.
- `certainty_equivalent_diff::Vector{Float64}`: `V_rs(s) - V_rn(s)` (nonpositive for
  risk-averse parameters, zero for risk-neutral, nonnegative for risk-seeking).
- `risk_premium::Vector{Float64}`: `V_rn(s) - V_rs(s)`.
- `policy_differs::BitVector`: per-state indicator of whether the risk-sensitive action
  differs from the risk-neutral action.
- `mode::Symbol`, `risk_param::Float64`, `cvar_alpha::Float64`,
  `horizon::Union{Nothing, Int}`, `iterations::Int`, `residual::Float64`, `converged::Bool`.
"""
struct RiskSensitiveMDPResult
    policy::MDPPolicy{Float64}
    values::Vector{Float64}
    q_values::Matrix{Float64}
    risk_neutral_policy::MDPPolicy{Float64}
    risk_neutral_values::Vector{Float64}
    expected_values_under_policy::Vector{Float64}
    certainty_equivalent_diff::Vector{Float64}
    risk_premium::Vector{Float64}
    policy_differs::BitVector
    mode::Symbol
    risk_param::Float64
    cvar_alpha::Float64
    horizon::Union{Nothing, Int}
    iterations::Int
    residual::Float64
    converged::Bool
end

function _entropic_certainty_equivalent(
        probs::AbstractVector, vals::Vector{Float64}, θ::Float64
    )
    if abs(θ) <= 1.0e-12
        acc = 0.0
        @inbounds for i in eachindex(probs)
            acc += Float64(probs[i]) * vals[i]
        end
        return acc
    end
    m = -Inf
    @inbounds for i in eachindex(probs)
        p = Float64(probs[i])
        p > 0.0 || continue
        z = θ * vals[i]
        z > m && (m = z)
    end
    s = 0.0
    @inbounds for i in eachindex(probs)
        p = Float64(probs[i])
        p > 0.0 || continue
        s += p * exp(θ * vals[i] - m)
    end
    return (m + log(s)) / θ
end

function _lower_cvar(
        probs::AbstractVector, vals::Vector{Float64},
        order::Vector{Int}, α::Float64
    )
    if α >= 1.0 - 1.0e-15
        acc = 0.0
        @inbounds for i in eachindex(probs)
            acc += Float64(probs[i]) * vals[i]
        end
        return acc
    end
    remaining = α
    weighted = 0.0
    @inbounds for idx in order
        p = Float64(probs[idx])
        p > 0.0 || continue
        take = p < remaining ? p : remaining
        weighted += take * vals[idx]
        remaining -= take
        remaining <= 1.0e-15 && break
    end
    return weighted / α
end

"""
    risk_sensitive_bellman_backup(mdp::EcologicalMDP, V::AbstractVector{<:Real};
                                  mode = :entropic, risk_param = -0.5,
                                  cvar_alpha = 0.2) -> NamedTuple

Apply one exact risk-sensitive Bellman optimality backup to `V`:

    (T_ρ V)(s) = max_a [ R[a, s] + γ ρ_{S′ ∼ T[a](· | s)}(V(S′)) ]

where `ρ` is either the entropic certainty equivalent (`mode = :entropic`, parameter
`risk_param`) or coherent lower-tail CVaR (`mode = :cvar`, level `cvar_alpha ∈ (0, 1]`).

Returns `(; values, policy, q_values)`.
"""
function risk_sensitive_bellman_backup(
        mdp::EcologicalMDP{T}, V::AbstractVector{<:Real};
        mode::Symbol = :entropic, risk_param::Real = -0.5, cvar_alpha::Real = 0.2
    ) where {T}
    mode in (:entropic, :cvar) ||
        throw(ArgumentError("mode must be :entropic or :cvar, got :$mode"))
    isfinite(risk_param) ||
        throw(ArgumentError("risk_param must be finite, got $risk_param"))
    (isfinite(cvar_alpha) && 0.0 < cvar_alpha <= 1.0) ||
        throw(ArgumentError("cvar_alpha must lie in (0, 1], got $cvar_alpha"))
    ns, na = n_states(mdp), n_actions(mdp)
    length(V) == ns ||
        throw(MDPDomainError("value vector length $(length(V)) does not match $ns states"))
    Vf = Float64[Float64(v) for v in V]
    γ = Float64(mdp.discount)
    θ = Float64(risk_param)
    α = Float64(cvar_alpha)
    order = mode === :cvar ? sortperm(Vf) : Int[]

    Q = Matrix{Float64}(undef, na, ns)
    for a in 1:na
        Ta = mdp.transitions[a]
        for s in 1:ns
            col = view(Ta, :, s)
            ce = if mode === :entropic
                _entropic_certainty_equivalent(col, Vf, θ)
            else
                _lower_cvar(col, Vf, order, α)
            end
            Q[a, s] = Float64(mdp.rewards[a, s]) + γ * ce
        end
    end

    V_new = Vector{Float64}(undef, ns)
    pol = Vector{Int}(undef, ns)
    @inbounds for s in 1:ns
        best_v = Q[1, s]
        best_a = 1
        for a in 2:na
            qa = Q[a, s]
            if qa > best_v
                best_v = qa
                best_a = a
            end
        end
        V_new[s] = best_v
        pol[s] = best_a
    end
    return (; values = V_new, policy = pol, q_values = Q)
end

"""
    solve_risk_sensitive_mdp(rs::RiskSensitiveMDP; tol = 1e-9, max_iter = 10_000,
                             strict = false) -> RiskSensitiveMDPResult
    solve_risk_sensitive_mdp(mdp::EcologicalMDP; mode = :entropic, risk_param = -0.5,
                             cvar_alpha = 0.2, horizon = mdp.horizon, tol = 1e-9,
                             max_iter = 10_000, strict = false) -> RiskSensitiveMDPResult

Solve an [`EcologicalMDP`](@ref) under entropic (exponential utility / Howard–Matheson) or
coherent lower-tail CVaR risk-sensitive Bellman backups, and compare the resulting
certainty-equivalent value function and policy against the matching risk-neutral optimum
([`value_iteration`](@ref) for infinite horizon or [`finite_horizon_mdp`](@ref) for finite
`horizon`).

Because both one-step entropic and lower-tail CVaR operators are monotone and
translation-invariant, the discounted Bellman operator is a strict `γ`-contraction in
`‖·‖_∞` for every `0 ≤ γ < 1`.
"""
function solve_risk_sensitive_mdp(
        rs::RiskSensitiveMDP;
        tol::Real = 1.0e-9, max_iter::Integer = 10_000, strict::Bool = false
    )
    (isfinite(tol) && tol > 0.0) || throw(ArgumentError("tol must be positive, got $tol"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be at least 1, got $max_iter"))
    mdp = rs.mdp
    ns, na = n_states(mdp), n_actions(mdp)
    γ = Float64(mdp.discount)
    method_sym = rs.mode === :entropic ? :risk_sensitive_entropic : :risk_sensitive_cvar

    V = zeros(Float64, ns)
    pol = ones(Int, ns)
    Q = zeros(Float64, na, ns)
    residual = 0.0
    iters = 0
    converged = false

    if rs.horizon !== nothing
        H = rs.horizon
        for t in 1:H
            iters = t
            step = risk_sensitive_bellman_backup(
                mdp, V; mode = rs.mode, risk_param = rs.risk_param, cvar_alpha = rs.cvar_alpha
            )
            residual = maximum(abs, step.values .- V)
            V = step.values
            pol = step.policy
            Q = step.q_values
        end
        converged = true
        fh_rn = finite_horizon_mdp(mdp; horizon = H)
        rn_vals = Float64.(vec(view(fh_rn.values, 1, :)))
        rn_acts = Int.(vec(view(fh_rn.policies, 1, :)))
        V_next_rn = H > 1 ? Float64.(vec(view(fh_rn.values, 2, :))) : zeros(Float64, ns)
        rn_q = Matrix{Float64}(_compute_q_values(mdp, V_next_rn))
        rn_pol = MDPPolicy{Float64}(
            copy(mdp.states), copy(mdp.actions), rn_acts, nothing,
            rn_vals, rn_q, :finite_horizon_mdp, H, 0.0, true, false
        )
        exp_under_rs = Float64.(evaluate_policy(mdp, pol; horizon = H))
    else
        γ < 1.0 ||
            throw(
            MDPDomainError(
                "infinite-horizon solve_risk_sensitive_mdp requires discount < 1, got $γ"
            )
        )
        stop_tol = γ == 0.0 ? Float64(tol) :
            min(Float64(tol), Float64(tol) * (1.0 - γ) / (2.0 * γ))
        residual = Inf
        for k in 1:Int(max_iter)
            iters = k
            step = risk_sensitive_bellman_backup(
                mdp, V; mode = rs.mode, risk_param = rs.risk_param, cvar_alpha = rs.cvar_alpha
            )
            residual = maximum(abs, step.values .- V)
            V = step.values
            pol = step.policy
            Q = step.q_values
            if residual <= stop_tol
                converged = true
                break
            end
        end
        if !converged && strict
            throw(
                ConvergenceError(
                    method_sym, iters, residual, Float64(tol),
                    "risk-sensitive value iteration did not converge within $max_iter iterations"
                )
            )
        end
        rn_pol_raw = value_iteration(mdp; tol = min(Float64(tol), 1.0e-10))
        rn_vals = Float64.(rn_pol_raw.values)
        rn_pol = MDPPolicy{Float64}(
            copy(rn_pol_raw.states), copy(rn_pol_raw.actions), copy(rn_pol_raw.policy),
            nothing, rn_vals, Matrix{Float64}(rn_pol_raw.q_values),
            rn_pol_raw.method, rn_pol_raw.iterations, rn_pol_raw.residual,
            rn_pol_raw.converged, false
        )
        exp_under_rs = Float64.(evaluate_policy(mdp, pol))
    end

    rs_pol = MDPPolicy{Float64}(
        copy(mdp.states), copy(mdp.actions), pol, nothing, copy(V), copy(Q),
        method_sym, iters, residual, converged, false
    )
    ce_diff = V .- rn_vals
    risk_prem = rn_vals .- V
    differs = BitVector(undef, ns)
    for s in 1:ns
        differs[s] = pol[s] != rn_pol.policy[s]
    end
    return RiskSensitiveMDPResult(
        rs_pol, V, Q, rn_pol, rn_vals, exp_under_rs, ce_diff, risk_prem, differs,
        rs.mode, rs.risk_param, rs.cvar_alpha, rs.horizon, iters, residual, converged
    )
end

function solve_risk_sensitive_mdp(
        mdp::EcologicalMDP;
        mode::Symbol = :entropic,
        risk_param::Real = -0.5,
        cvar_alpha::Real = 0.2,
        horizon::Union{Nothing, Integer} = mdp.horizon,
        tol::Real = 1.0e-9,
        max_iter::Integer = 10_000,
        strict::Bool = false
    )
    rs = RiskSensitiveMDP(mdp; mode, risk_param, cvar_alpha, horizon)
    return solve_risk_sensitive_mdp(rs; tol, max_iter, strict)
end

# ------------------------------------------------------------------------------
# Guardrailed Ecological MPC (Particle-Filter Chance-Constrained Control)
# ------------------------------------------------------------------------------

function _extract_mpc_particles(x0)
    if x0 isa ParticleState
        d = size(x0.pre_resample_particles, 1)
        return x0.pre_resample_particles, x0.pre_resample_weights, d == 1
    elseif x0 isa Real
        return reshape(Float64[Float64(x0)], 1, 1), Float64[1.0], true
    else
        v = _as_state_vec(x0)
        return reshape(v, length(v), 1), Float64[1.0], false
    end
end

function _guardrailed_particle_eval(
        mpc::EcologicalMPC, particles::Matrix{Float64}, weights::Vector{Float64},
        is_scalar::Bool, u_seq::Vector{Float64}, u_prev::Union{Nothing, Float64},
        resilience_fn, threshold::Float64
    )
    N = mpc.horizon
    d, np = size(particles)
    ulo, uhi = mpc.control_bounds
    step_probs = zeros(Float64, N)
    shortfall_sum = 0.0
    res_sum = 0.0

    for i in 1:np
        w = weights[i]
        w <= 0.0 && continue
        x_cur = is_scalar ? particles[1, i] : Float64[particles[r, i] for r in 1:d]
        prev_u = u_prev
        for h in 1:N
            u = clamp(u_seq[h], ulo, uhi)
            if prev_u !== nothing && mpc.action_rate_limit !== nothing
                u = clamp(u, prev_u - mpc.action_rate_limit, prev_u + mpc.action_rate_limit)
            end
            if mpc.feasible_control !== nothing
                u = clamp(Float64(mpc.feasible_control(x_cur, u)), ulo, uhi)
            end
            r_val = Float64(resilience_fn(x_cur, u))
            if r_val >= threshold
                step_probs[h] += w
            else
                shortfall_sum += w * (r_val - threshold)
            end
            res_sum += w * r_val
            if h < N
                x_raw = mpc.dynamics(x_cur, u)
                x_cur = is_scalar ? Float64(x_raw) : Float64.(x_raw)
            end
            prev_u = u
        end
    end

    min_prob = minimum(step_probs)
    mean_prob = mean(step_probs)
    mean_shortfall = shortfall_sum / N
    mean_res = res_sum / N
    return step_probs, min_prob, mean_prob, mean_shortfall, mean_res
end

function _guardrailed_candidate_tuple(
        mpc::EcologicalMPC, x_init, particles::Matrix{Float64}, weights::Vector{Float64},
        is_scalar::Bool, u_seq::Vector{Float64}, u_prev::Union{Nothing, Float64},
        resilience_fn, threshold::Float64, min_prob_req::Float64
    )
    pen_obj, raw_obj, pred_states, mpc_feas, min_margin = _mpc_rollout_score(
        mpc, x_init, u_seq, u_prev
    )
    step_probs, min_p, mean_p, mean_short, mean_res = _guardrailed_particle_eval(
        mpc, particles, weights, is_scalar, u_seq, u_prev, resilience_fn, threshold
    )
    g_feas = min_p >= min_prob_req - 1.0e-12
    # Lexicographic ranking:
    # 1. Satisfying the probabilistic guardrail strictly dominates infeasible sequences.
    # 2. Among feasible sequences, maximise the MPC penalised objective.
    # 3. Among infeasible sequences (fallback), maximise worst-step safety probability,
    #    then average step safety probability, then negative shortfall (smooth margin),
    #    then expected resilience, then MPC objective.
    key = if g_feas
        (1, 0.0, 0.0, 0.0, 0.0, pen_obj)
    else
        (0, min_p, mean_p, mean_short, mean_res, pen_obj)
    end
    return key, g_feas, step_probs, min_p, pen_obj, raw_obj, pred_states, mpc_feas, min_margin
end

function _gkey_better(a::Tuple{Int, Float64, Float64, Float64, Float64, Float64}, b::Tuple{Int, Float64, Float64, Float64, Float64, Float64})
    a[1] != b[1] && return a[1] > b[1]
    if a[1] == 1
        return a[6] > b[6] + 1.0e-12
    end
    abs(a[2] - b[2]) > 1.0e-12 && return a[2] > b[2]
    abs(a[3] - b[3]) > 1.0e-12 && return a[3] > b[3]
    abs(a[4] - b[4]) > 1.0e-12 && return a[4] > b[4]
    abs(a[5] - b[5]) > 1.0e-12 && return a[5] > b[5]
    return a[6] > b[6] + 1.0e-12
end

function _guardrailed_mpc_refine!(
        u_seq::Vector{Float64}, mpc::EcologicalMPC, x_init,
        particles::Matrix{Float64}, weights::Vector{Float64}, is_scalar::Bool,
        u_prev::Union{Nothing, Float64}, resilience_fn, threshold::Float64,
        min_prob_req::Float64, n_passes::Int
    )
    N = mpc.horizon
    ulo, uhi = mpc.control_bounds
    best_key = _guardrailed_candidate_tuple(
        mpc, x_init, particles, weights, is_scalar, u_seq, u_prev,
        resilience_fn, threshold, min_prob_req
    )[1]
    for _ in 1:n_passes
        improved = false
        for t in 1:N
            lo, hi = ulo, uhi
            if t == 1 && u_prev !== nothing && mpc.action_rate_limit !== nothing
                lo = max(lo, u_prev - mpc.action_rate_limit)
                hi = min(hi, u_prev + mpc.action_rate_limit)
            elseif t > 1 && mpc.action_rate_limit !== nothing
                lo = max(lo, u_seq[t - 1] - mpc.action_rate_limit)
                hi = min(hi, u_seq[t - 1] + mpc.action_rate_limit)
            end
            hi <= lo + 1.0e-12 && continue
            orig = u_seq[t]
            best_u = orig
            best_k = best_key
            # Coarse 17-point sweep across [lo, hi]
            nc = 17
            step = (hi - lo) / (nc - 1)
            for k in 1:nc
                cand = lo + (k - 1) * step
                u_seq[t] = cand
                ck = _guardrailed_candidate_tuple(
                    mpc, x_init, particles, weights, is_scalar, u_seq, u_prev,
                    resilience_fn, threshold, min_prob_req
                )[1]
                if _gkey_better(ck, best_k)
                    best_k = ck
                    best_u = cand
                end
            end
            # Zoom-in coordinate grid refinement around best_u (handles step discontinuities)
            left = max(lo, best_u - step)
            right = min(hi, best_u + step)
            for _ in 1:4
                right <= left + 1.0e-8 * max(1.0, abs(left) + abs(right)) && break
                sub_n = 9
                sub_step = (right - left) / (sub_n - 1)
                for k in 1:sub_n
                    cand = left + (k - 1) * sub_step
                    u_seq[t] = cand
                    ck = _guardrailed_candidate_tuple(
                        mpc, x_init, particles, weights, is_scalar, u_seq, u_prev,
                        resilience_fn, threshold, min_prob_req
                    )[1]
                    if _gkey_better(ck, best_k)
                        best_k = ck
                        best_u = cand
                    end
                end
                left = max(lo, best_u - sub_step)
                right = min(hi, best_u + sub_step)
            end
            u_seq[t] = best_u
            if _gkey_better(best_k, best_key)
                best_key = best_k
                improved = true
            end
        end
        improved || break
    end
    return u_seq, best_key
end

"""
    guardrailed_mpc_action(mpc::EcologicalMPC, x0; resilience_fn, threshold,
                           min_prob = 0.8, u_prev = nothing, n_starts = 5,
                           max_passes = 8, state_summary = :mean,
                           quantile_level = 0.25) -> NamedTuple
    guardrailed_mpc_action(mpc::EcologicalMPC, x0, resilience_fn, threshold::Real,
                           min_prob::Real; kwargs...) -> NamedTuple

Solve the receding-horizon [`EcologicalMPC`](@ref) control problem from `x0` (a
[`ParticleState`](@ref), scalar, or state vector) subject to the probabilistic
particle-filter resilience guardrail:

    P(resilience_fn(x_{t+h}, u_{t+h}) ≥ threshold) ≥ min_prob   for h = 0, …, N - 1.

When no admissible control sequence satisfies `min_prob` across the prediction horizon,
gracefully falls back (`fallback_used = true`) to the maximum-safety control sequence that
maximises worst-step and average guardrail satisfaction probability (breaking ties by
minimising expected resilience shortfall).

Returns `(; action, control_sequence, predicted_states, objective, penalized_objective,
feasible, guardrail_feasible, fallback_used, coerced_detected, min_state_margin,
step_satisfaction_probs, min_satisfaction_prob, guardrail_breach_prob,
unconstrained_action, unconstrained_objective, shadow_cost)`.
"""
function guardrailed_mpc_action(
        mpc::EcologicalMPC, x0;
        resilience_fn, threshold::Real, min_prob::Real = 0.8,
        u_prev::Union{Nothing, Real} = nothing,
        n_starts::Integer = 5, max_passes::Integer = 8,
        state_summary::Symbol = :mean, quantile_level::Real = 0.25
    )
    isfinite(threshold) ||
        throw(ArgumentError("threshold must be finite, got $threshold"))
    (isfinite(min_prob) && 0.0 <= min_prob <= 1.0) ||
        throw(ArgumentError("min_prob must lie in [0, 1], got $min_prob"))
    τ = Float64(threshold)
    c_req = Float64(min_prob)
    up = u_prev === nothing ? nothing : Float64(u_prev)

    # Unconstrained benchmark
    unc = mpc_action(
        mpc, x0; u_prev = up, n_starts, max_passes, state_summary, quantile_level
    )
    x_init = if x0 isa ParticleState
        d = size(x0.particles, 1)
        v = if state_summary === :mean
            particle_mean(x0)
        elseif state_summary === :quantile
            Float64[particle_quantile(x0, quantile_level; dim = i) for i in 1:d]
        else
            throw(ArgumentError("state_summary must be :mean or :quantile, got :$state_summary"))
        end
        d == 1 ? v[1] : v
    else
        x0
    end
    particles, weights, is_scalar = _extract_mpc_particles(x0)

    unc_step_probs, unc_min_p, _, _, _ = _guardrailed_particle_eval(
        mpc, particles, weights, is_scalar, unc.control_sequence, up, resilience_fn, τ
    )
    unc_guard_ok = unc_min_p >= c_req - 1.0e-12
    coerced = !unc_guard_ok

    if unc_guard_ok
        return (;
            action = unc.action,
            control_sequence = unc.control_sequence,
            predicted_states = unc.predicted_states,
            objective = unc.objective,
            penalized_objective = unc.penalized_objective,
            feasible = unc.feasible,
            guardrail_feasible = true,
            fallback_used = false,
            coerced_detected = false,
            min_state_margin = unc.min_state_margin,
            step_satisfaction_probs = unc_step_probs,
            min_satisfaction_prob = unc_min_p,
            guardrail_breach_prob = 1.0 - unc_min_p,
            unconstrained_action = unc.action,
            unconstrained_objective = unc.objective,
            shadow_cost = 0.0,
        )
    end

    N = mpc.horizon
    ulo, uhi = mpc.control_bounds
    ns = max(2, Int(n_starts))
    starts = Vector{Float64}[]
    for s in 1:ns
        frac = (s - 1) / (ns - 1)
        u0 = ulo + frac * (uhi - ulo)
        push!(starts, fill(u0, N))
    end
    push!(starts, copy(unc.control_sequence))
    push!(starts, 0.5 .* (fill(ulo, N) .+ unc.control_sequence))
    push!(starts, 0.5 .* (fill(uhi, N) .+ unc.control_sequence))

    best_u = copy(starts[1])
    best_key = _guardrailed_candidate_tuple(
        mpc, x_init, particles, weights, is_scalar, best_u, up, resilience_fn, τ, c_req
    )[1]
    for cand_init in starts
        cand = copy(cand_init)
        cand, ck = _guardrailed_mpc_refine!(
            cand, mpc, x_init, particles, weights, is_scalar, up,
            resilience_fn, τ, c_req, Int(max_passes)
        )
        if _gkey_better(ck, best_key)
            best_key = ck
            best_u = copy(cand)
        end
    end

    _, g_feas, step_probs, min_p, pen_obj, raw_obj, pred_states, mpc_feas, min_margin =
        _guardrailed_candidate_tuple(
        mpc, x_init, particles, weights, is_scalar, best_u, up, resilience_fn, τ, c_req
    )
    act = clamp(best_u[1], ulo, uhi)
    if up !== nothing && mpc.action_rate_limit !== nothing
        act = clamp(act, up - mpc.action_rate_limit, up + mpc.action_rate_limit)
    end
    if mpc.feasible_control !== nothing
        act = clamp(Float64(mpc.feasible_control(x_init, act)), ulo, uhi)
    end
    shadow_cost = max(0.0, unc.objective - raw_obj)
    return (;
        action = act,
        control_sequence = best_u,
        predicted_states = pred_states,
        objective = raw_obj,
        penalized_objective = pen_obj,
        feasible = mpc_feas && g_feas,
        guardrail_feasible = g_feas,
        fallback_used = !g_feas,
        coerced_detected = coerced,
        min_state_margin = min_margin,
        step_satisfaction_probs = step_probs,
        min_satisfaction_prob = min_p,
        guardrail_breach_prob = 1.0 - min_p,
        unconstrained_action = unc.action,
        unconstrained_objective = unc.objective,
        shadow_cost,
    )
end

function guardrailed_mpc_action(
        mpc::EcologicalMPC, x0, resilience_fn, threshold::Real, min_prob::Real;
        u_prev::Union{Nothing, Real} = nothing,
        n_starts::Integer = 5, max_passes::Integer = 8,
        state_summary::Symbol = :mean, quantile_level::Real = 0.25
    )
    return guardrailed_mpc_action(
        mpc, x0; resilience_fn, threshold, min_prob, u_prev, n_starts, max_passes,
        state_summary, quantile_level
    )
end

"""
    simulate_guardrailed_mpc(mpc::EcologicalMPC, x0; steps, resilience_fn, threshold,
                             min_prob = 0.8, true_dynamics = nothing, obs_model = nothing,
                             filter = nothing, prior_sampler = nothing,
                             state_summary = :mean, quantile_level = 0.25,
                             n_starts = 5, max_passes = 8, rng = Xoshiro(1)) -> NamedTuple
    simulate_guardrailed_mpc(mpc::EcologicalMPC, x0, resilience_fn, threshold::Real,
                             min_prob::Real; steps, kwargs...) -> NamedTuple

Run a closed-loop receding-horizon MPC simulation with particle-filter resilience
guardrails ([`guardrailed_mpc_action`](@ref)) alongside a Common-Random-Numbers matched
unconstrained [`simulate_mpc`](@ref) baseline.

Returns `(; states, estimates, observations, actions, rewards, resilience,
predicted_satisfaction_probs, step_fallback_used, discounted_return, total_return,
floor_violations, guardrail_breaches, guardrail_breach_rate, guardrail_satisfaction_rate,
fallback_rate, unconstrained_simulation, unconstrained_discounted_return,
unconstrained_total_return, unconstrained_breach_rate, shadow_cost, total_shadow_cost)`.
"""
function simulate_guardrailed_mpc(
        mpc::EcologicalMPC, x0;
        steps::Integer, resilience_fn, threshold::Real, min_prob::Real = 0.8,
        true_dynamics = nothing, obs_model = nothing,
        filter::Union{Nothing, ParticleBeliefFilter} = nothing,
        prior_sampler = nothing, state_summary::Symbol = :mean,
        quantile_level::Real = 0.25, n_starts::Integer = 5, max_passes::Integer = 8,
        rng::AbstractRNG = Xoshiro(1)
    )
    steps >= 1 || throw(ArgumentError("steps must be at least 1, got $steps"))
    isfinite(threshold) || throw(ArgumentError("threshold must be finite, got $threshold"))
    (isfinite(min_prob) && 0.0 <= min_prob <= 1.0) ||
        throw(ArgumentError("min_prob must lie in [0, 1], got $min_prob"))

    H = Int(steps)
    τ = Float64(threshold)
    sim_seed = rand(rng, UInt64)
    rng_g = Xoshiro(sim_seed)
    rng_u = Xoshiro(sim_seed)

    is_scalar = x0 isa Real
    x = is_scalar ? Float64(x0) : Float64.(x0)
    states = Vector{typeof(x)}(undef, H + 1)
    estimates = Vector{typeof(x)}(undef, H + 1)
    observations = Vector{Any}(undef, H)
    actions = Vector{Float64}(undef, H)
    rewards = Vector{Float64}(undef, H)
    resilience = Vector{Float64}(undef, H)
    pred_sat = Vector{Float64}(undef, H)
    step_fb = BitVector(undef, H)
    states[1] = x

    pstate = if filter !== nothing
        sampler = prior_sampler === nothing ? _ConstPriorSampler(_as_state_vec(x)) :
            prior_sampler
        init_particle_filter(filter, sampler; rng = rng_g)
    else
        nothing
    end
    estimates[1] = if pstate === nothing
        x
    else
        m = particle_mean(pstate)
        is_scalar ? m[1] : m
    end

    u_prev = nothing
    disc = 1.0
    disc_ret = 0.0
    tot_ret = 0.0
    violations = 0
    breaches = 0

    for t in 1:H
        x_in = pstate === nothing ? x : pstate
        res = guardrailed_mpc_action(
            mpc, x_in; resilience_fn, threshold = τ, min_prob, u_prev,
            n_starts, max_passes, state_summary, quantile_level
        )
        u = res.action
        actions[t] = u
        pred_sat[t] = res.min_satisfaction_prob
        step_fb[t] = res.fallback_used
        r_metric = Float64(resilience_fn(x, u))
        resilience[t] = r_metric
        if r_metric < τ
            breaches += 1
        end
        r = Float64(mpc.stage_reward(x, u))
        rewards[t] = r
        disc_ret += disc * r
        tot_ret += r
        disc *= mpc.discount
        x_raw = true_dynamics === nothing ? mpc.dynamics(x, u) : true_dynamics(x, u, rng_g)
        x = is_scalar ? Float64(x_raw) : Float64.(x_raw)
        states[t + 1] = x
        if mpc.state_floor !== nothing
            xv = _as_state_vec(x)
            if any(i -> xv[i] < mpc.state_floor[i] - 1.0e-9, eachindex(mpc.state_floor))
                violations += 1
            end
        end
        if filter !== nothing && pstate !== nothing
            y = obs_model === nothing ? x : obs_model(x, rng_g)
            observations[t] = y
            ps_next = update_particle_filter(filter, pstate, u, y; rng = rng_g)
            pstate = ps_next
            m = particle_mean(ps_next)
            estimates[t + 1] = is_scalar ? m[1] : m
        else
            observations[t] = obs_model === nothing ? x : obs_model(x, rng_g)
            estimates[t + 1] = x
        end
        u_prev = u
    end

    # CRN-matched unconstrained baseline
    unc_sim = simulate_mpc(
        mpc, x0; steps = H, true_dynamics, obs_model, filter, prior_sampler,
        state_summary, quantile_level, rng = rng_u
    )
    unc_breaches = 0
    for t in 1:H
        if Float64(resilience_fn(unc_sim.states[t], unc_sim.actions[t])) < τ
            unc_breaches += 1
        end
    end

    breach_rate = breaches / H
    unc_breach_rate = unc_breaches / H
    return (;
        states,
        estimates,
        observations,
        actions,
        rewards,
        resilience,
        predicted_satisfaction_probs = pred_sat,
        step_fallback_used = step_fb,
        discounted_return = disc_ret,
        total_return = tot_ret,
        floor_violations = violations,
        guardrail_breaches = breaches,
        guardrail_breach_rate = breach_rate,
        guardrail_satisfaction_rate = 1.0 - breach_rate,
        fallback_rate = Float64(mean(step_fb)),
        unconstrained_simulation = unc_sim,
        unconstrained_discounted_return = unc_sim.discounted_return,
        unconstrained_total_return = unc_sim.total_return,
        unconstrained_breach_rate = unc_breach_rate,
        shadow_cost = unc_sim.discounted_return - disc_ret,
        total_shadow_cost = unc_sim.total_return - tot_ret,
    )
end

function simulate_guardrailed_mpc(
        mpc::EcologicalMPC, x0, resilience_fn, threshold::Real, min_prob::Real;
        steps::Integer, true_dynamics = nothing, obs_model = nothing,
        filter::Union{Nothing, ParticleBeliefFilter} = nothing,
        prior_sampler = nothing, state_summary::Symbol = :mean,
        quantile_level::Real = 0.25, n_starts::Integer = 5, max_passes::Integer = 8,
        rng::AbstractRNG = Xoshiro(1)
    )
    return simulate_guardrailed_mpc(
        mpc, x0; steps, resilience_fn, threshold, min_prob, true_dynamics, obs_model,
        filter, prior_sampler, state_summary, quantile_level, n_starts, max_passes, rng
    )
end
