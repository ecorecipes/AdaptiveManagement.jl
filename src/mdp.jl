# Finite-state, finite-action discrete-time Markov decision processes (MDPs) and
# constrained MDPs (Altman 1999).
#
# Layout conventions (matching DecisionAnalysis.jl and FiniteKernels.jl):
# - Transition matrices `T[a][s′, s] = P(s′ | s, a)`: rows = next state, columns = current
#   state, so every column sums to one (column-stochastic).
# - Reward matrices `R[a, s]`: rows = actions, columns = states (matching PayoffTable.Q).

_default_atol(::Type{<:Union{Integer, Rational}}) = 0
_default_atol(::Type{T}) where {T <: AbstractFloat} = max(1.0e-9, 100 * eps(T))
_default_atol(::Type{T}) where {T <: Real} = _default_atol(float(T))

function _check_unique_labels(labels::AbstractVector, what::AbstractString, ErrType)
    isempty(labels) && throw(ErrType("$what must not be empty"))
    syms = Symbol[Symbol(x) for x in labels]
    allunique(syms) || throw(ErrType("$what contains duplicate labels: $syms"))
    return syms
end

function _check_stochastic_columns(
        M::AbstractMatrix{T}, what::AbstractString, ErrType;
        atol::Real = _default_atol(T)
    ) where {T <: Real}
    isempty(M) && throw(ErrType("$what must not be empty"))
    for j in axes(M, 2)
        col_sum = zero(T)
        for i in axes(M, 1)
            v = M[i, j]
            isfinite(v) || throw(ErrType("$what has non-finite entry at ($i, $j)"))
            v >= -atol || throw(ErrType("$what has negative entry $v at ($i, $j)"))
            col_sum += v
        end
        abs(col_sum - one(col_sum)) <= atol ||
            throw(
            ErrType(
                "$what must be column-stochastic (rows = next/obs, columns = " *
                    "current state), but column $j sums to $col_sum"
            )
        )
    end
    return nothing
end

function _check_probability_vector(
        p::AbstractVector{T}, n::Int, what::AbstractString,
        ErrType; atol::Real = _default_atol(T)
    ) where {T <: Real}
    length(p) == n || throw(ErrType("$what must have length $n, got $(length(p))"))
    total = zero(T)
    for (i, v) in enumerate(p)
        isfinite(v) || throw(ErrType("$what has non-finite entry at index $i"))
        v >= -atol || throw(ErrType("$what has negative entry $v at index $i"))
        total += v
    end
    abs(total - one(total)) <= atol ||
        throw(ErrType("$what must sum to 1, got $total"))
    return nothing
end

function _resolve_index(labels::Vector{Symbol}, x::Integer, what::AbstractString, ErrType)
    1 <= x <= length(labels) ||
        throw(ErrType("$what index $x out of bounds 1:$(length(labels))"))
    return Int(x)
end
function _resolve_index(labels::Vector{Symbol}, x::Symbol, what::AbstractString, ErrType)
    idx = findfirst(==(x), labels)
    idx === nothing && throw(ErrType("unknown $what :$x; expected one of $labels"))
    return idx
end

_named_pairs(x::AbstractVector) = x
_named_pairs(x) = pairs(x)

function _resolve_action_matrices(
        actions::Vector{Symbol}, transitions,
        what::AbstractString,
        ErrType
    )
    if transitions isa AbstractMatrix{<:Real}
        return AbstractMatrix[transitions for _ in actions]
    elseif transitions isa AbstractVector{<:AbstractMatrix}
        length(transitions) == length(actions) ||
            throw(ErrType("$what has $(length(transitions)) matrices for $(length(actions)) actions"))
        return AbstractMatrix[M for M in transitions]
    elseif transitions isa NamedTuple || transitions isa AbstractDict ||
            (
            transitions isa AbstractVector && !isempty(transitions) &&
                first(transitions) isa Pair
        )
        named = Dict{Symbol, AbstractMatrix}(
            Symbol(k) => v
                for (k, v) in _named_pairs(transitions)
        )
        for k in keys(named)
            k in actions ||
                throw(ErrType("$what names unknown action :$k; expected subset of $actions"))
        end
        out = AbstractMatrix[]
        for a in actions
            haskey(named, a) ||
                throw(ErrType("$what is missing an entry for action :$a"))
            push!(out, named[a])
        end
        return out
    else
        throw(
            ErrType(
                "$what must be a matrix, vector of matrices, or mapping from action " *
                    "names to matrices, got $(typeof(transitions))"
            )
        )
    end
end

"""
    EcologicalMDP(states, actions, transitions, rewards;
                  discount = 0.95, horizon = nothing, baseline = nothing)

An immutable finite-state, finite-action discrete-time Markov decision process.

- `states`: unique state labels (`AbstractVector{Symbol}` or convertible).
- `actions`: unique action labels (`AbstractVector{Symbol}` or convertible).
- `transitions`: column-stochastic transition matrices `T[a][s′, s] = P(s′ | s, a)` (rows =
  next state, columns = current state). Accepted as a vector of matrices (one per action),
  a single matrix shared across all actions, or a `NamedTuple`/`Dict`/vector of `action => T`
  pairs.
- `rewards`: matrix `R[a, s]` (rows = actions, columns = states) of finite immediate rewards.
- `discount`: discount factor `γ ∈ [0, 1]` (default `0.95`; infinite-horizon solvers require
  `γ < 1`).
- `horizon`: optional default finite horizon (`Int ≥ 1` or `nothing` for infinite horizon).
- `baseline`: optional baseline action label in `actions`.

When all inputs are `Rational` (or `Integer`), the MDP preserves exact rational element types.
"""
struct EcologicalMDP{T <: Real}
    states::Vector{Symbol}
    actions::Vector{Symbol}
    transitions::Vector{Matrix{T}}
    rewards::Matrix{T}
    discount::T
    horizon::Union{Nothing, Int}
    baseline::Union{Nothing, Symbol}
end

function EcologicalMDP(
        states::AbstractVector, actions::AbstractVector, transitions,
        rewards::AbstractMatrix{<:Real}; discount::Real = 0.95,
        horizon::Union{Nothing, Integer} = nothing,
        baseline::Union{Nothing, Symbol} = nothing
    )
    st = _check_unique_labels(states, "states", MDPDomainError)
    ac = _check_unique_labels(actions, "actions", MDPDomainError)
    ns, na = length(st), length(ac)
    size(rewards) == (na, ns) ||
        throw(MDPDomainError("rewards must have size ($na, $ns) (actions × states), got $(size(rewards))"))
    all(isfinite, rewards) || throw(MDPDomainError("rewards contains non-finite entries"))
    (isfinite(discount) && zero(discount) <= discount <= one(discount)) ||
        throw(MDPDomainError("discount must lie in [0, 1], got $discount"))
    h = if horizon === nothing
        nothing
    else
        horizon >= 1 || throw(MDPDomainError("horizon must be at least 1, got $horizon"))
        Int(horizon)
    end
    if baseline !== nothing
        baseline in ac ||
            throw(MDPDomainError("baseline :$baseline is not among actions $ac"))
    end
    raw_T = _resolve_action_matrices(ac, transitions, "transitions", MDPDomainError)
    for (ai, M) in enumerate(raw_T)
        size(M) == (ns, ns) ||
            throw(
            MDPDomainError(
                "transition matrix for action :$(ac[ai]) must be $ns × $ns, " *
                    "got $(size(M))"
            )
        )
        _check_stochastic_columns(
            M, "transition matrix for action :$(ac[ai])",
            MDPDomainError
        )
    end
    T_raw = promote_type(eltype(rewards), typeof(discount), (eltype(M) for M in raw_T)...)
    T = T_raw <: Integer ? Float64 : T_raw
    Ts = Matrix{T}[Matrix{T}(M) for M in raw_T]
    R = Matrix{T}(rewards)
    return EcologicalMDP{T}(st, ac, Ts, R, T(discount), h, baseline)
end

"""
    n_states(model) -> Int

Number of discrete states in an [`EcologicalMDP`](@ref), [`EcologicalPOMDP`](@ref), or
[`AdaptiveModelPOMDP`](@ref).
"""
n_states(mdp::EcologicalMDP) = length(mdp.states)

"""
    n_actions(model) -> Int

Number of discrete actions in an [`EcologicalMDP`](@ref), [`EcologicalPOMDP`](@ref), or
[`AdaptiveModelPOMDP`](@ref).
"""
n_actions(mdp::EcologicalMDP) = length(mdp.actions)

"""
    state_labels(model) -> Vector{Symbol}

Return a copy of the state labels of `model`.
"""
state_labels(mdp::EcologicalMDP) = copy(mdp.states)

"""
    action_labels(model) -> Vector{Symbol}

Return a copy of the action labels of `model`.
"""
action_labels(mdp::EcologicalMDP) = copy(mdp.actions)

"""
    transition_matrix(model, a) -> Matrix

Return a copy of the column-stochastic transition matrix `T[a]` (rows = next state,
columns = current state) for action `a` (index or `Symbol`).
"""
function transition_matrix(mdp::EcologicalMDP, a::Union{Integer, Symbol})
    idx = _resolve_index(mdp.actions, a, "action", MDPDomainError)
    return copy(mdp.transitions[idx])
end

"""
    MDPPolicy

Immutable stationary policy for an [`EcologicalMDP`](@ref), deterministic or randomized.

Fields:
- `states::Vector{Symbol}`: state labels.
- `actions::Vector{Symbol}`: action labels.
- `policy::Vector{Int}`: greedy/deterministic action index for each state.
- `action_probabilities::Union{Nothing,Matrix{T}}`: for randomized policies (such as a
  [`ConstrainedMDP`](@ref) optimum), column-stochastic matrix `Π[a, s] = P(a | s)`; `nothing`
  for deterministic policies.
- `values::Vector{T}`: state value function `V(s)`.
- `q_values::Matrix{T}`: state-action value matrix `Q[a, s]`.
- `method::Symbol`: solver identifier (`:value_iteration`, `:policy_iteration`, `:cmdp`).
- `iterations::Int`, `residual::Float64`, `converged::Bool`, `is_randomized::Bool`.

Also exposes the virtual property `pol.policy_actions` (returning `policy_actions(pol)`,
the `Vector{Symbol}` of prescribed action labels across all states).
"""
struct MDPPolicy{T <: Real}
    states::Vector{Symbol}
    actions::Vector{Symbol}
    policy::Vector{Int}
    action_probabilities::Union{Nothing, Matrix{T}}
    values::Vector{T}
    q_values::Matrix{T}
    method::Symbol
    iterations::Int
    residual::Float64
    converged::Bool
    is_randomized::Bool
end

function Base.getproperty(pol::MDPPolicy, s::Symbol)
    if s === :policy_actions
        return policy_actions(pol)
    end
    return getfield(pol, s)
end

function Base.propertynames(pol::MDPPolicy, private::Bool = false)
    return (fieldnames(typeof(pol))..., :policy_actions)
end

"""
    policy_action(pol::MDPPolicy, s) -> Symbol

Return the deterministic (or highest-probability) action label prescribed by `pol` in state
`s` (index or `Symbol`).
"""
function policy_action(pol::MDPPolicy, s::Union{Integer, Symbol})
    idx = _resolve_index(pol.states, s, "state", MDPDomainError)
    return pol.actions[pol.policy[idx]]
end

"""
    policy_actions(pol::MDPPolicy) -> Vector{Symbol}
    policy_actions(res::FiniteHorizonMDPResult, t::Integer) -> Vector{Symbol}

Return the vector of prescribed action labels across all states (at period `t` for a
[`FiniteHorizonMDPResult`](@ref)).
"""
function policy_actions(pol::MDPPolicy)
    return Symbol[pol.actions[a] for a in pol.policy]
end

"""
    policy_transition_matrix(mdp::EcologicalMDP, policy) -> Matrix

Compute the closed-loop column-stochastic state transition matrix `T_π[s′, s] = P(s′ | s, π)`
induced by `policy` (an [`MDPPolicy`](@ref), a vector of action indices or `Symbol`s, or a
column-stochastic randomized policy matrix `Π[a, s]`).
"""
function policy_transition_matrix(mdp::EcologicalMDP{T}, pol::MDPPolicy) where {T}
    if pol.is_randomized && pol.action_probabilities !== nothing
        return policy_transition_matrix(mdp, pol.action_probabilities)
    end
    return policy_transition_matrix(mdp, pol.policy)
end

function policy_transition_matrix(
        mdp::EcologicalMDP{T},
        pol::AbstractVector{<:Integer}
    ) where {T}
    ns = n_states(mdp)
    length(pol) == ns ||
        throw(MDPDomainError("policy length $(length(pol)) does not match $ns states"))
    P = Matrix{T}(undef, ns, ns)
    for s in 1:ns
        a = _resolve_index(mdp.actions, pol[s], "action", MDPDomainError)
        Ta = mdp.transitions[a]
        @inbounds for s2 in 1:ns
            P[s2, s] = Ta[s2, s]
        end
    end
    return P
end

function policy_transition_matrix(
        mdp::EcologicalMDP{T},
        pol::AbstractVector{Symbol}
    ) where {T}
    idxs = Int[_resolve_index(mdp.actions, a, "action", MDPDomainError) for a in pol]
    return policy_transition_matrix(mdp, idxs)
end

function policy_transition_matrix(
        mdp::EcologicalMDP{T},
        Π::AbstractMatrix{<:Real}
    ) where {T}
    na, ns = n_actions(mdp), n_states(mdp)
    size(Π) == (na, ns) ||
        throw(MDPDomainError("randomized policy matrix must have size ($na, $ns), got $(size(Π))"))
    _check_stochastic_columns(Π, "randomized policy matrix", MDPDomainError)
    R = promote_type(T, eltype(Π))
    P = zeros(R, ns, ns)
    for s in 1:ns
        for a in 1:na
            w = Π[a, s]
            iszero(w) && continue
            Ta = mdp.transitions[a]
            @inbounds for s2 in 1:ns
                P[s2, s] += w * Ta[s2, s]
            end
        end
    end
    return P
end

function _policy_rewards(mdp::EcologicalMDP{T}, pol::MDPPolicy) where {T}
    if pol.is_randomized && pol.action_probabilities !== nothing
        return _policy_rewards(mdp, pol.action_probabilities)
    end
    return _policy_rewards(mdp, pol.policy)
end
function _policy_rewards(mdp::EcologicalMDP{T}, pol::AbstractVector{<:Integer}) where {T}
    ns = n_states(mdp)
    length(pol) == ns ||
        throw(MDPDomainError("policy length $(length(pol)) does not match $ns states"))
    return T[
        mdp.rewards[_resolve_index(mdp.actions, pol[s], "action", MDPDomainError), s]
            for s in 1:ns
    ]
end
function _policy_rewards(mdp::EcologicalMDP{T}, pol::AbstractVector{Symbol}) where {T}
    idxs = Int[_resolve_index(mdp.actions, a, "action", MDPDomainError) for a in pol]
    return _policy_rewards(mdp, idxs)
end
function _policy_rewards(mdp::EcologicalMDP{T}, Π::AbstractMatrix{<:Real}) where {T}
    na, ns = n_actions(mdp), n_states(mdp)
    size(Π) == (na, ns) ||
        throw(MDPDomainError("randomized policy matrix must have size ($na, $ns), got $(size(Π))"))
    R_t = promote_type(T, eltype(Π))
    r = zeros(R_t, ns)
    for s in 1:ns
        acc = zero(R_t)
        for a in 1:na
            acc += Π[a, s] * mdp.rewards[a, s]
        end
        r[s] = acc
    end
    return r
end

function _compute_q_values(mdp::EcologicalMDP{T}, V::AbstractVector{S}) where {T, S <: Real}
    R_t = promote_type(T, S)
    na, ns = n_actions(mdp), n_states(mdp)
    Q = Matrix{R_t}(undef, na, ns)
    γ = mdp.discount
    for a in 1:na
        Ta = mdp.transitions[a]
        # (T_a' * V)[s] = sum_{s'} T_a[s', s] * V[s']
        @inbounds for s in 1:ns
            ev = zero(R_t)
            for s2 in 1:ns
                ev += Ta[s2, s] * V[s2]
            end
            Q[a, s] = mdp.rewards[a, s] + γ * ev
        end
    end
    return Q
end

"""
    bellman_backup(mdp::EcologicalMDP, V::AbstractVector{<:Real}) -> NamedTuple

Apply one exact Bellman optimality backup `T V` to value vector `V`:

    (T V)(s) = max_a [ R[a, s] + γ ∑_{s′} T[a][s′, s] V(s′) ]

Returns `(; values, policy, q_values)`. Ties are broken deterministically in favour of the
first action.
"""
function bellman_backup(mdp::EcologicalMDP, V::AbstractVector{<:Real})
    ns = n_states(mdp)
    length(V) == ns ||
        throw(MDPDomainError("value vector length $(length(V)) does not match $ns states"))
    Q = _compute_q_values(mdp, V)
    na = n_actions(mdp)
    R_t = eltype(Q)
    V_new = Vector{R_t}(undef, ns)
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
    value_iteration(mdp::EcologicalMDP; tol = 1e-10, max_iter = 10_000,
                    initial_values = nothing, strict = false) -> MDPPolicy

Solve an infinite-horizon discounted [`EcologicalMDP`](@ref) (`0 ≤ γ < 1`) by Bellman value
iteration.

Stops when the sup-norm Bellman residual `‖V_{k+1} - V_k‖_∞` is small enough to guarantee
both `residual ≤ tol` and `‖V_{k+1} - V*‖_∞ ≤ tol`. Throws [`ConvergenceError`](@ref) if
`strict = true` and `max_iter` is reached without convergence.
"""
function value_iteration(
        mdp::EcologicalMDP{T}; tol::Real = 1.0e-10, max_iter::Integer = 10_000,
        initial_values::Union{Nothing, AbstractVector{<:Real}} = nothing,
        strict::Bool = false
    ) where {T}
    mdp.discount < one(T) ||
        throw(MDPDomainError("value_iteration requires discount < 1, got $(mdp.discount)"))
    (isfinite(tol) && tol > 0) || throw(ArgumentError("tol must be positive, got $tol"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be at least 1, got $max_iter"))
    ns = n_states(mdp)
    F = float(T)
    V = if initial_values === nothing
        zeros(F, (ns,))
    else
        length(initial_values) == ns ||
            throw(MDPDomainError("initial_values has length $(length(initial_values)), expected $ns"))
        F[F(v) for v in initial_values]
    end
    γ = Float64(mdp.discount)
    stop_tol = γ == 0.0 ? Float64(tol) :
        min(Float64(tol), Float64(tol) * (1.0 - γ) / (2.0 * γ))
    pol = ones(Int, ns)
    Q = zeros(F, (n_actions(mdp), ns))
    residual = Inf
    iters = 0
    converged = false
    for k in 1:max_iter
        iters = k
        step = bellman_backup(mdp, V)
        V_new = step.values
        pol = step.policy
        Q = step.q_values
        residual = Float64(maximum(abs, V_new .- V))
        V = V_new
        if residual <= stop_tol
            converged = true
            break
        end
    end
    if !converged && strict
        throw(
            ConvergenceError(
                :value_iteration, iters, residual, Float64(tol),
                "value iteration did not converge within $max_iter iterations"
            )
        )
    end
    return MDPPolicy{F}(
        copy(mdp.states), copy(mdp.actions), pol, nothing, Vector{F}(V),
        Matrix{F}(Q), :value_iteration, iters, residual, converged, false
    )
end

"""
    evaluate_policy(mdp::EcologicalMDP, policy; horizon = nothing) -> Vector

Evaluate the value function `V^π(s)` of `policy` on `mdp`.

- When `horizon === nothing` (default), solves the exact infinite-horizon linear Bellman
  system `(I - γ T_πᵀ) V^π = r^π` (requires `discount < 1`).
- When `horizon::Integer` is given, computes the exact `horizon`-period discounted value by
  backward recursion (works for any `discount ∈ [0, 1]`).

Preserves exact `Rational` arithmetic when inputs are rational.
"""
function evaluate_policy(
        mdp::EcologicalMDP{T}, policy;
        horizon::Union{Nothing, Integer} = nothing
    ) where {T}
    P = policy_transition_matrix(mdp, policy)
    r = _policy_rewards(mdp, policy)
    ns = n_states(mdp)
    R_t = promote_type(eltype(P), eltype(r), T)
    if horizon !== nothing
        horizon >= 1 || throw(ArgumentError("horizon must be at least 1, got $horizon"))
        V = zeros(R_t, ns)
        Pt = permutedims(P)
        γ = R_t(mdp.discount)
        for _ in 1:horizon
            V = r .+ γ .* (Pt * V)
        end
        return V
    end
    mdp.discount < one(T) ||
        throw(MDPDomainError("infinite-horizon evaluate_policy requires discount < 1, got $(mdp.discount)"))
    A = Matrix{R_t}(I, ns, ns) .- R_t(mdp.discount) .* permutedims(P)
    return A \ Vector{R_t}(r)
end

"""
    policy_iteration(mdp::EcologicalMDP; max_iter = 1_000,
                     initial_policy = nothing, strict = false) -> MDPPolicy

Solve an infinite-horizon discounted [`EcologicalMDP`](@ref) (`0 ≤ γ < 1`) by Howard's exact
policy iteration. Preserves exact `Rational` arithmetic when the MDP has rational entries.
"""
function policy_iteration(
        mdp::EcologicalMDP{T}; max_iter::Integer = 1_000,
        initial_policy = nothing, strict::Bool = false
    ) where {T}
    mdp.discount < one(T) ||
        throw(MDPDomainError("policy_iteration requires discount < 1, got $(mdp.discount)"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be at least 1, got $max_iter"))
    ns, na = n_states(mdp), n_actions(mdp)
    pol = if initial_policy === nothing
        Int[argmax(view(mdp.rewards, :, s)) for s in 1:ns]
    elseif initial_policy isa AbstractVector{Symbol}
        Int[
            _resolve_index(mdp.actions, a, "action", MDPDomainError)
                for a in initial_policy
        ]
    else
        length(initial_policy) == ns ||
            throw(MDPDomainError("initial_policy length $(length(initial_policy)) != $ns"))
        Int[
            _resolve_index(mdp.actions, a, "action", MDPDomainError)
                for a in initial_policy
        ]
    end
    V = evaluate_policy(mdp, pol)
    Q = _compute_q_values(mdp, V)
    iters = 0
    converged = false
    for k in 1:max_iter
        iters = k
        V = evaluate_policy(mdp, pol)
        Q = _compute_q_values(mdp, V)
        scale = isempty(Q) ? one(Float64) : max(1.0, Float64(maximum(abs, Q)))
        tie_tol = T <: Rational ? zero(T) : 1.0e-12 * scale
        changed = false
        for s in 1:ns
            cur_a = pol[s]
            best_v = Q[cur_a, s]
            best_a = cur_a
            for a in 1:na
                qa = Q[a, s]
                if qa > best_v + tie_tol
                    best_v = qa
                    best_a = a
                end
            end
            if best_a != cur_a
                pol[s] = best_a
                changed = true
            end
        end
        if !changed
            converged = true
            break
        end
    end
    backup = bellman_backup(mdp, V)
    residual = Float64(maximum(abs, backup.values .- V))
    if !converged && strict
        throw(
            ConvergenceError(
                :policy_iteration, iters, residual, 0.0,
                "policy iteration did not converge within $max_iter iterations"
            )
        )
    end
    R_t = eltype(V)
    return MDPPolicy{R_t}(
        copy(mdp.states), copy(mdp.actions), pol, nothing, Vector{R_t}(V),
        Matrix{R_t}(Q), :policy_iteration, iters, residual, converged,
        false
    )
end

"""
    FiniteHorizonMDPResult

Exact backward-induction solution of a finite-horizon [`EcologicalMDP`](@ref).

Fields:
- `states::Vector{Symbol}`, `actions::Vector{Symbol}`
- `horizon::Int`, `discount::T`
- `values::Matrix{T}`: `values[t, s]` is the optimal value starting at period `t ∈ 1:horizon`
  in state `s` (so `values[1, :]` is the total `horizon`-period value).
- `policies::Matrix{Int}`: `policies[t, s]` is the optimal action index at period `t` in
  state `s`.
"""
struct FiniteHorizonMDPResult{T <: Real}
    states::Vector{Symbol}
    actions::Vector{Symbol}
    horizon::Int
    discount::T
    values::Matrix{T}
    policies::Matrix{Int}
end

function policy_actions(res::FiniteHorizonMDPResult, t::Integer)
    1 <= t <= res.horizon ||
        throw(ArgumentError("period $t out of bounds 1:$(res.horizon)"))
    return Symbol[res.actions[a] for a in view(res.policies, t, :)]
end

"""
    finite_horizon_mdp(mdp::EcologicalMDP; horizon = mdp.horizon,
                       terminal_values = nothing) -> FiniteHorizonMDPResult

Solve `mdp` over a finite planning horizon `horizon` by exact backward induction. Works for
any `discount ∈ [0, 1]` (including undiscounted `discount = 1`) and preserves exact
`Rational` arithmetic.
"""
function finite_horizon_mdp(
        mdp::EcologicalMDP{T};
        horizon::Union{Nothing, Integer} = mdp.horizon,
        terminal_values::Union{Nothing, AbstractVector{<:Real}} = nothing
    ) where {T}
    horizon === nothing &&
        throw(ArgumentError("horizon must be supplied (or set on the EcologicalMDP)"))
    horizon >= 1 || throw(ArgumentError("horizon must be at least 1, got $horizon"))
    H = Int(horizon)
    ns = n_states(mdp)
    R_t = terminal_values === nothing ? T : promote_type(T, eltype(terminal_values))
    V_next = if terminal_values === nothing
        zeros(R_t, ns)
    else
        length(terminal_values) == ns ||
            throw(MDPDomainError("terminal_values length $(length(terminal_values)) != $ns"))
        R_t[R_t(v) for v in terminal_values]
    end
    values = Matrix{R_t}(undef, H, ns)
    policies = Matrix{Int}(undef, H, ns)
    for t in H:-1:1
        step = bellman_backup(mdp, V_next)
        values[t, :] = step.values
        policies[t, :] = step.policy
        V_next = step.values
    end
    return FiniteHorizonMDPResult{R_t}(
        copy(mdp.states), copy(mdp.actions), H,
        R_t(mdp.discount),
        values, policies
    )
end

"""
    stationary_policy_distribution(mdp::EcologicalMDP, policy;
                                   tol = 1e-12, max_iter = 10_000) -> Vector{Float64}

Compute a stationary probability distribution `π` (`T_π π = π`, `∑ π = 1`, `π ≥ 0`) of the
closed-loop Markov chain induced by `policy` on `mdp`. Uses a direct linear solve for
irreducible chains and falls back to Cesàro power iteration for reducible or periodic chains.
"""
function stationary_policy_distribution(
        mdp::EcologicalMDP, policy; tol::Real = 1.0e-12,
        max_iter::Integer = 10_000
    )
    P = Matrix{Float64}(policy_transition_matrix(mdp, policy))
    ns = size(P, 1)
    ns == 1 && return [1.0]
    A = Matrix{Float64}(I, ns, ns) .- P
    A[end, :] .= 1.0
    rhs = zeros(Float64, ns)
    rhs[end] = 1.0
    F = qr(A)
    if abs(F.R[end, end]) > 1.0e-12
        π_sol = F \ rhs
        if all(x -> x >= -1.0e-9, π_sol) && norm(P * π_sol - π_sol, 1) <= 1.0e-7
            π_clean = max.(π_sol, 0.0)
            s = sum(π_clean)
            if s > 0
                return π_clean ./ s
            end
        end
    end
    # Fallback: Cesàro power iteration from uniform distribution (handles periodic & absorbing chains)
    v = fill(1.0 / ns, ns)
    acc = copy(v)
    prev_avg = copy(v)
    for k in 1:max_iter
        v = P * v
        acc .+= v
        avg = acc ./ (k + 1)
        if k > 20 && norm(P * avg - avg, 1) <= tol && norm(avg - prev_avg, 1) <= tol
            avg = max.(avg, 0.0)
            return avg ./ sum(avg)
        end
        prev_avg = avg
    end
    avg = max.(acc ./ (max_iter + 1), 0.0)
    return avg ./ sum(avg)
end

"""
    expected_hitting_time(mdp::EcologicalMDP, policy, target_states) -> Vector{Float64}

Compute the exact expected first-passage (hitting) time `h(s)` from every state `s` to the
target state set `target_states` under `policy`.

Target states have hitting time `0.0`; states from which `target_states` is unreachable have
hitting time `Inf`. For all other states, `h` solves `(I - T_π[U, U]ᵀ) h[U] = 1`.
"""
function expected_hitting_time(mdp::EcologicalMDP, policy, target_states)
    P = Matrix{Float64}(policy_transition_matrix(mdp, policy))
    ns = n_states(mdp)
    targets = Set{Int}()
    if target_states isa Union{Integer, Symbol}
        push!(
            targets,
            _resolve_index(mdp.states, target_states, "target state", MDPDomainError)
        )
    else
        for ts in target_states
            push!(targets, _resolve_index(mdp.states, ts, "target state", MDPDomainError))
        end
    end
    isempty(targets) && throw(ArgumentError("target_states must not be empty"))
    # Backward BFS to identify states that can reach `targets` with positive probability
    reachable = copy(targets)
    queue = collect(targets)
    while !isempty(queue)
        curr = popfirst!(queue)
        for s in 1:ns
            if !(s in reachable) && P[curr, s] > 0.0
                push!(reachable, s)
                push!(queue, s)
            end
        end
    end
    h = fill(Inf, ns)
    for t in targets
        h[t] = 0.0
    end
    transient = sort!(Int[s for s in reachable if !(s in targets)])
    isempty(transient) && return h
    Q_sub = permutedims(P[transient, transient])
    A = Matrix{Float64}(I, length(transient), length(transient)) .- Q_sub
    sol = A \ ones(Float64, length(transient))
    for (k, s) in enumerate(transient)
        h[s] = max(0.0, sol[k])
    end
    return h
end

function _sample_categorical(probs::AbstractVector{<:Real}, rng::AbstractRNG)
    u = rand(rng)
    acc = 0.0
    for i in eachindex(probs)
        acc += Float64(probs[i])
        u <= acc && return i
    end
    return lastindex(probs)
end

function _sample_categorical_col(M::AbstractMatrix{<:Real}, col::Int, rng::AbstractRNG)
    u = rand(rng)
    acc = 0.0
    rows = axes(M, 1)
    for i in rows
        acc += Float64(M[i, col])
        u <= acc && return i
    end
    return last(rows)
end

"""
    simulate_mdp(mdp::EcologicalMDP, policy, s0;
                 horizon, rng = Xoshiro(1)) -> NamedTuple

Simulate one trajectory of `mdp` for `horizon` steps starting from initial state `s0` (index
or `Symbol`) under `policy`, using `rng`.

Returns `(; states, actions, rewards, discounted_return, total_return)` where `states` has
length `horizon + 1`.
"""
function simulate_mdp(
        mdp::EcologicalMDP, policy, s0::Union{Integer, Symbol};
        horizon::Integer, rng::AbstractRNG = Xoshiro(1)
    )
    horizon >= 1 || throw(ArgumentError("horizon must be at least 1, got $horizon"))
    H = Int(horizon)
    s = _resolve_index(mdp.states, s0, "initial state", MDPDomainError)
    states = Vector{Symbol}(undef, H + 1)
    actions = Vector{Symbol}(undef, H)
    rewards = Vector{Float64}(undef, H)
    states[1] = mdp.states[s]
    disc = 1.0
    γ = Float64(mdp.discount)
    disc_ret = 0.0
    tot_ret = 0.0
    for t in 1:H
        a = if policy isa MDPPolicy
            ap = policy.action_probabilities
            if policy.is_randomized && ap !== nothing
                _sample_categorical_col(ap, s, rng)
            else
                policy.policy[s]
            end
        elseif policy isa FiniteHorizonMDPResult
            t_idx = min(t, policy.horizon)
            policy.policies[t_idx, s]
        elseif policy isa AbstractVector{<:Integer}
            Int(policy[s])
        elseif policy isa AbstractVector{Symbol}
            _resolve_index(mdp.actions, policy[s], "action", MDPDomainError)
        elseif policy isa AbstractMatrix{<:Real}
            _sample_categorical(view(policy, :, s), rng)
        else
            _resolve_index(mdp.actions, policy(mdp.states[s], t), "action", MDPDomainError)
        end
        r = Float64(mdp.rewards[a, s])
        actions[t] = mdp.actions[a]
        rewards[t] = r
        disc_ret += disc * r
        tot_ret += r
        disc *= γ
        s = _sample_categorical(view(mdp.transitions[a], :, s), rng)
        states[t + 1] = mdp.states[s]
    end
    return (; states, actions, rewards, discounted_return = disc_ret, total_return = tot_ret)
end

# ------------------------------------------------------------------------------
# Constrained Markov Decision Processes (Altman 1999) via JuMP
# ------------------------------------------------------------------------------

"""
    ConstrainedMDP(mdp, initial_distribution, costs, budgets;
                   constraint_names = nothing)

A discounted constrained Markov decision process (Altman 1999): maximise expected discounted
reward `E_π[∑_{t=0}^∞ γ^t R(a_t, s_t)]` starting from `initial_distribution` `μ_0`, subject
to `K` expected discounted cost constraints:

    E_π[∑_{t=0}^∞ γ^t C_k(a_t, s_t)] ≤ budgets[k]    for k = 1, ..., K

Each `costs[k]` is an `n_actions × n_states` matrix matching `mdp.rewards`. Requires
`0 ≤ mdp.discount < 1`.
"""
struct ConstrainedMDP{T <: Real}
    mdp::EcologicalMDP{T}
    initial_distribution::Vector{T}
    costs::Vector{Matrix{T}}
    budgets::Vector{T}
    constraint_names::Vector{Symbol}
end

function ConstrainedMDP(
        mdp::EcologicalMDP{T}, initial_distribution::AbstractVector{<:Real},
        costs::AbstractVector{<:AbstractMatrix{<:Real}},
        budgets::AbstractVector{<:Real};
        constraint_names::Union{Nothing, AbstractVector} = nothing
    ) where {T}
    mdp.discount < one(T) ||
        throw(MDPDomainError("ConstrainedMDP requires discount < 1, got $(mdp.discount)"))
    ns, na = n_states(mdp), n_actions(mdp)
    _check_probability_vector(
        initial_distribution, ns, "initial_distribution",
        MDPDomainError
    )
    isempty(costs) &&
        throw(MDPDomainError("ConstrainedMDP requires at least one constraint"))
    length(costs) == length(budgets) ||
        throw(MDPDomainError("number of cost matrices ($(length(costs))) must match budgets ($(length(budgets)))"))
    for (k, C) in enumerate(costs)
        size(C) == (na, ns) ||
            throw(MDPDomainError("cost matrix $k must have size ($na, $ns), got $(size(C))"))
        all(isfinite, C) ||
            throw(MDPDomainError("cost matrix $k contains non-finite entries"))
    end
    all(isfinite, budgets) || throw(MDPDomainError("budgets contains non-finite entries"))
    cnames = if constraint_names === nothing
        Symbol[Symbol(:constraint_, k) for k in eachindex(costs)]
    else
        length(constraint_names) == length(costs) ||
            throw(MDPDomainError("constraint_names length $(length(constraint_names)) != $(length(costs))"))
        _check_unique_labels(constraint_names, "constraint_names", MDPDomainError)
    end
    R_t = float(
        promote_type(
            T, eltype(initial_distribution), eltype(budgets),
            (eltype(C) for C in costs)...
        )
    )
    mdp_f = EcologicalMDP{R_t}(
        copy(mdp.states), copy(mdp.actions),
        Matrix{R_t}[Matrix{R_t}(M) for M in mdp.transitions],
        Matrix{R_t}(mdp.rewards), R_t(mdp.discount), mdp.horizon,
        mdp.baseline
    )
    return ConstrainedMDP{R_t}(
        mdp_f, R_t[R_t(v) for v in initial_distribution],
        Matrix{R_t}[Matrix{R_t}(C) for C in costs],
        R_t[R_t(b) for b in budgets], cnames
    )
end

"""
    CMDPProgram

A JuMP occupation-measure linear programme built by [`cmdp_program`](@ref) for a
[`ConstrainedMDP`](@ref).

Fields:
- `cmdp::ConstrainedMDP`: underlying constrained MDP.
- `model::JuMP.Model`: the JuMP optimisation model (`n_actions × n_states` nonnegative
  occupation-measure variables `x[a, s]`, `n_states` flow-conservation equalities, and `K`
  budget inequalities).
- `occupation`: matrix of JuMP variable references `x[a, s]`.
- `flow_constraints`: vector of state flow-conservation constraint references.
- `budget_constraints`: vector of resource/risk budget constraint references.
"""
struct CMDPProgram
    cmdp::ConstrainedMDP
    model::JuMP.Model
    occupation::Matrix{JuMP.VariableRef}
    flow_constraints::Vector{JuMP.ConstraintRef}
    budget_constraints::Vector{JuMP.ConstraintRef}
end

"""
    CMDPResult

Solution of a [`ConstrainedMDP`](@ref) returned by [`solve_cmdp`](@ref).

Fields:
- `policy::MDPPolicy{Float64}`: optimal stationary (possibly randomized) policy.
- `occupation_measure::Matrix{Float64}`: optimal discounted occupation measure `x[a, s]`.
- `objective::Float64`: optimal expected discounted reward `∑_{a,s} R[a, s] x[a, s]`.
- `constraint_values::Vector{Float64}`: achieved expected discounted cost per constraint.
- `budgets::Vector{Float64}`: upper bounds from the CMDP.
- `constraint_names::Vector{Symbol}`: names of the constraints.
- `status::Symbol`: termination status (`:optimal`, `:infeasible`, etc.).
- `feasible::Bool`: whether an optimal feasible solution was found.
"""
struct CMDPResult
    policy::MDPPolicy{Float64}
    occupation_measure::Matrix{Float64}
    objective::Float64
    constraint_values::Vector{Float64}
    budgets::Vector{Float64}
    constraint_names::Vector{Symbol}
    status::Symbol
    feasible::Bool
end

"""
    cmdp_program(cmdp::ConstrainedMDP; optimizer = nothing) -> CMDPProgram

Construct the Altman (1999) occupation-measure linear programme for `cmdp` as a `JuMP.Model`:

    maximise    ∑_{a, s} R[a, s] x[a, s]
    subject to  ∑_a x[a, s′] - γ ∑_{a, s} T[a][s′, s] x[a, s] = μ_0[s′]   ∀ s′ ∈ S
                ∑_{a, s} C_k[a, s] x[a, s] ≤ d_k                           ∀ k = 1, …, K
                x[a, s] ≥ 0

Variables: `|A| · |S|`. Constraints: `|S|` equalities plus `K` inequalities.
Pass any MathOptInterface-compatible `optimizer` (such as `HiGHS.Optimizer`) to attach it
to the model, or omit `optimizer` to inspect the solver-agnostic JuMP model.
"""
function cmdp_program(cmdp::ConstrainedMDP; optimizer = nothing)
    mdp = cmdp.mdp
    na, ns = n_actions(mdp), n_states(mdp)
    γ = Float64(mdp.discount)
    model = optimizer === nothing ? JuMP.Model() : JuMP.Model(optimizer)
    x = JuMP.@variable(model, [1:na, 1:ns], lower_bound = 0.0)
    JuMP.@objective(
        model, Max,
        sum(Float64(mdp.rewards[a, s]) * x[a, s] for a in 1:na, s in 1:ns)
    )
    flow = JuMP.ConstraintRef[]
    for s2 in 1:ns
        con = JuMP.@constraint(
            model,
            sum(x[a, s2] for a in 1:na) -
                γ * sum(
                Float64(mdp.transitions[a][s2, s]) * x[a, s]
                    for a in 1:na, s in 1:ns
            ) ==
                Float64(cmdp.initial_distribution[s2])
        )
        push!(flow, con)
    end
    bcons = JuMP.ConstraintRef[]
    for k in eachindex(cmdp.costs)
        C = cmdp.costs[k]
        con = JuMP.@constraint(
            model,
            sum(Float64(C[a, s]) * x[a, s] for a in 1:na, s in 1:ns) <=
                Float64(cmdp.budgets[k])
        )
        push!(bcons, con)
    end
    return CMDPProgram(cmdp, model, Matrix{JuMP.VariableRef}(x), flow, bcons)
end

"""
    solve_cmdp(cmdp::ConstrainedMDP; optimizer, verbose = false,
               check_feasible = true) -> CMDPResult

Solve `cmdp` via its JuMP occupation-measure linear programme ([`cmdp_program`](@ref)) using
the supplied MathOptInterface `optimizer` (for example `HiGHS.Optimizer`).

Extracts the optimal stationary randomized (or deterministic) policy
`π(a | s) = x[a, s] / ∑_{a′} x[a′, s]` for every reachable state, evaluates its exact state
value function, and checks constraint satisfaction. Throws [`MDPDomainError`](@ref) if the
problem is infeasible and `check_feasible = true`.
"""
function solve_cmdp(
        cmdp::ConstrainedMDP; optimizer, verbose::Bool = false,
        check_feasible::Bool = true
    )
    optimizer === nothing &&
        throw(ArgumentError("solve_cmdp requires a JuMP optimizer (e.g. optimizer = HiGHS.Optimizer)"))
    prog = cmdp_program(cmdp; optimizer)
    verbose || JuMP.set_silent(prog.model)
    JuMP.optimize!(prog.model)
    term = JuMP.termination_status(prog.model)
    is_opt = term == JuMP.MOI.OPTIMAL || term == JuMP.MOI.ALMOST_OPTIMAL
    mdp = cmdp.mdp
    na, ns = n_actions(mdp), n_states(mdp)
    if !is_opt
        status = Symbol(lowercase(string(term)))
        check_feasible &&
            throw(MDPDomainError("constrained MDP could not be solved to optimality (status: $status)"))
        empty_pol = MDPPolicy{Float64}(
            copy(mdp.states), copy(mdp.actions), ones(Int, ns),
            nothing, zeros(Float64, ns), zeros(Float64, na, ns),
            :cmdp, 0, Inf, false, false
        )
        return CMDPResult(
            empty_pol, zeros(Float64, na, ns), NaN,
            fill(NaN, length(cmdp.costs)), Float64.(cmdp.budgets),
            copy(cmdp.constraint_names), status, false
        )
    end
    X = max.(JuMP.value.(prog.occupation), 0.0)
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
            # Unreachable state under initial_distribution: pick highest immediate reward
            best_a = argmax(view(mdp.rewards, :, s))
            Π[best_a, s] = 1.0
            det_pol[s] = best_a
        end
    end
    V = Vector{Float64}(evaluate_policy(mdp, Π))
    Q = Matrix{Float64}(_compute_q_values(mdp, V))
    obj_raw = JuMP.objective_value(prog.model)
    obj = obj_raw isa Real ? Float64(obj_raw) :
        throw(MDPDomainError("expected scalar CMDP objective value, got $(typeof(obj_raw))"))
    cvals = Float64[
        sum(Float64(C[a, s]) * X[a, s] for a in 1:na, s in 1:ns)
            for C in cmdp.costs
    ]
    pol = MDPPolicy{Float64}(
        copy(mdp.states), copy(mdp.actions), det_pol,
        is_rand ? Π : nothing, V, Q, :cmdp, 1, 0.0, true, is_rand
    )
    return CMDPResult(
        pol, X, obj, cvals, Float64.(cmdp.budgets),
        copy(cmdp.constraint_names), :optimal, true
    )
end
