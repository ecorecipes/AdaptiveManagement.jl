# Partially Observable Markov Decision Processes (POMDPs), scalable point-based and anytime
# solvers (QMDP, FIB, PBVI, Perseus, SARSOP), adaptive value decomposition, and Dual-Control
# Multi-Model Ecological Adaptive Management (Williams 2011; Nichols et al. 2007; Chadès et al. 2012).
#
# All solvers operate in pure Julia with zero external solver dependencies and zero nested
# closures writing to captured variables.

"""
    EcologicalPOMDP(mdp, observations, observation_kernels; signal_of = :next)
    EcologicalPOMDP(states, actions, observations, transitions, observation_kernels, rewards;
                    discount = 0.95, horizon = nothing, baseline = nothing,
                    signal_of = :next)

An immutable finite-state, finite-action, finite-observation POMDP extending
[`EcologicalMDP`](@ref).

- `observations`: unique observation (signal) labels.
- `observation_kernels`: column-stochastic observation matrices `O[a][o, s] = P(o | s, a)`
  (rows = observations, columns = states). Accepted as a vector of matrices (one per action),
  a single matrix shared by all actions, or a `NamedTuple`/`Dict`/vector of `action => O`
  pairs (actions omitted from a mapping receive an uninformative observation kernel that
  always emits the first observation with probability 1).
- `signal_of`: `:next` (default, standard POMDP and Chadès et al. 2008: state transitions via
  `T[a]`, then observation is emitted from the next state `s′`) or `:current` (observation is
  emitted from the current state `s`, then state transitions via `T[a]`, matching
  `DecisionAnalysis.adaptive_management`).
"""
struct EcologicalPOMDP{T <: Real}
    mdp::EcologicalMDP{T}
    observations::Vector{Symbol}
    observation_kernels::Vector{Matrix{T}}
    signal_of::Symbol
end

function _resolve_observation_matrices(
        actions::Vector{Symbol}, ns::Int, no::Int,
        obs_kernels
    )
    if obs_kernels isa AbstractMatrix{<:Real}
        return AbstractMatrix[obs_kernels for _ in actions]
    elseif obs_kernels isa AbstractVector{<:AbstractMatrix}
        length(obs_kernels) == length(actions) ||
            throw(
            POMDPDomainError(
                "observation_kernels has $(length(obs_kernels)) matrices " *
                    "for $(length(actions)) actions"
            )
        )
        return AbstractMatrix[M for M in obs_kernels]
    elseif obs_kernels isa NamedTuple || obs_kernels isa AbstractDict ||
            (
            obs_kernels isa AbstractVector && !isempty(obs_kernels) &&
                first(obs_kernels) isa Pair
        )
        named = Dict{Symbol, AbstractMatrix}(
            Symbol(k) => v
                for (k, v) in _named_pairs(obs_kernels)
        )
        for k in keys(named)
            k in actions ||
                throw(
                POMDPDomainError(
                    "observation_kernels names unknown action :$k; " *
                        "expected subset of $actions"
                )
            )
        end
        uninformative = zeros(Int, no, ns)
        uninformative[1, :] .= 1
        return AbstractMatrix[get(named, a, uninformative) for a in actions]
    else
        throw(
            POMDPDomainError(
                "observation_kernels must be a matrix, vector of matrices, or " *
                    "mapping from actions to matrices, got $(typeof(obs_kernels))"
            )
        )
    end
end

function EcologicalPOMDP(
        mdp::EcologicalMDP{T}, observations::AbstractVector,
        observation_kernels; signal_of::Symbol = :next
    ) where {T}
    signal_of in (:next, :current) ||
        throw(POMDPDomainError("signal_of must be :next or :current, got :$signal_of"))
    obs = _check_unique_labels(observations, "observations", POMDPDomainError)
    ns, no = n_states(mdp), length(obs)
    raw_O = _resolve_observation_matrices(mdp.actions, ns, no, observation_kernels)
    for (ai, O) in enumerate(raw_O)
        size(O) == (no, ns) ||
            throw(
            POMDPDomainError(
                "observation matrix for action :$(mdp.actions[ai]) must " *
                    "be $no × $ns (observations × states), got $(size(O))"
            )
        )
        _check_stochastic_columns(
            O, "observation matrix for action :$(mdp.actions[ai])",
            POMDPDomainError
        )
    end
    R_raw = promote_type(T, (eltype(O) for O in raw_O)...)
    R_t = R_raw <: Integer ? Float64 : R_raw
    mdp_p = R_t === T ? mdp :
        EcologicalMDP{R_t}(
            copy(mdp.states), copy(mdp.actions),
            Matrix{R_t}[Matrix{R_t}(M) for M in mdp.transitions],
            Matrix{R_t}(mdp.rewards), R_t(mdp.discount), mdp.horizon,
            mdp.baseline
        )
    Os = Matrix{R_t}[Matrix{R_t}(O) for O in raw_O]
    return EcologicalPOMDP{R_t}(mdp_p, obs, Os, signal_of)
end

function EcologicalPOMDP(
        states::AbstractVector, actions::AbstractVector,
        observations::AbstractVector, transitions, observation_kernels,
        rewards::AbstractMatrix{<:Real}; discount::Real = 0.95,
        horizon::Union{Nothing, Integer} = nothing,
        baseline::Union{Nothing, Symbol} = nothing, signal_of::Symbol = :next
    )
    mdp = EcologicalMDP(states, actions, transitions, rewards; discount, horizon, baseline)
    return EcologicalPOMDP(mdp, observations, observation_kernels; signal_of)
end

n_states(pomdp::EcologicalPOMDP) = n_states(pomdp.mdp)
n_actions(pomdp::EcologicalPOMDP) = n_actions(pomdp.mdp)

"""
    n_observations(pomdp::EcologicalPOMDP) -> Int

Number of discrete observations in `pomdp`.
"""
n_observations(pomdp::EcologicalPOMDP) = length(pomdp.observations)

state_labels(pomdp::EcologicalPOMDP) = state_labels(pomdp.mdp)
action_labels(pomdp::EcologicalPOMDP) = action_labels(pomdp.mdp)

"""
    observation_labels(pomdp::EcologicalPOMDP) -> Vector{Symbol}

Return a copy of the observation labels of `pomdp`.
"""
observation_labels(pomdp::EcologicalPOMDP) = copy(pomdp.observations)

function transition_matrix(pomdp::EcologicalPOMDP, a::Union{Integer, Symbol})
    return transition_matrix(pomdp.mdp, a)
end

"""
    observation_matrix(pomdp::EcologicalPOMDP, a) -> Matrix

Return a copy of the column-stochastic observation kernel `O[a]` (rows = observations,
columns = states) for action `a` (index or `Symbol`).
"""
function observation_matrix(pomdp::EcologicalPOMDP, a::Union{Integer, Symbol})
    idx = _resolve_index(pomdp.mdp.actions, a, "action", POMDPDomainError)
    return copy(pomdp.observation_kernels[idx])
end

# Unified unnormalized belief-update operator K_{a, o}: unnormalized next belief is K_{a,o} * b.
# - signal_of === :next    -> K_{a,o} = Diagonal(O[a][o, :]) * T[a]
# - signal_of === :current -> K_{a,o} = T[a] * Diagonal(O[a][o, :])
function _ao_kernels(pomdp::EcologicalPOMDP{T}) where {T}
    na, no = n_actions(pomdp), n_observations(pomdp)
    kernels = Vector{Vector{Matrix{T}}}(undef, na)
    for a in 1:na
        Ta = pomdp.mdp.transitions[a]
        Oa = pomdp.observation_kernels[a]
        ka = Vector{Matrix{T}}(undef, no)
        for o in 1:no
            w = view(Oa, o, :)
            if pomdp.signal_of === :next
                ka[o] = Diagonal(w) * Ta
            else
                ka[o] = Ta * Diagonal(w)
            end
        end
        kernels[a] = ka
    end
    return kernels
end

function _ao_kernels_float(pomdp::EcologicalPOMDP)
    na, no = n_actions(pomdp), n_observations(pomdp)
    kernels = Vector{Vector{Matrix{Float64}}}(undef, na)
    for a in 1:na
        Ta = Matrix{Float64}(pomdp.mdp.transitions[a])
        Oa = Matrix{Float64}(pomdp.observation_kernels[a])
        ka = Vector{Matrix{Float64}}(undef, no)
        for o in 1:no
            w = view(Oa, o, :)
            ka[o] = pomdp.signal_of === :next ? Diagonal(w) * Ta : Ta * Diagonal(w)
        end
        kernels[a] = ka
    end
    return kernels
end

"""
    belief_update(pomdp::EcologicalPOMDP, b::AbstractVector{<:Real}, a, o) -> (b_next, p_obs)

Exact Bayesian belief update for action `a` and observation `o` (indices or `Symbol`s) from
prior belief `b` on the probability simplex.

Returns `(b_next, p_obs)` where `p_obs = P(o | b, a)` is the observation probability and
`b_next` is the normalised posterior belief over next states (or the zero vector if
`p_obs == 0`). Respects `pomdp.signal_of` (`:next` or `:current`) and preserves exact
`Rational` arithmetic when inputs are rational.
"""
function belief_update(
        pomdp::EcologicalPOMDP{T}, b::AbstractVector{<:Real},
        a::Union{Integer, Symbol}, o::Union{Integer, Symbol}
    ) where {T}
    ns = n_states(pomdp)
    _check_probability_vector(b, ns, "belief", POMDPDomainError)
    ai = _resolve_index(pomdp.mdp.actions, a, "action", POMDPDomainError)
    oi = _resolve_index(pomdp.observations, o, "observation", POMDPDomainError)
    R_raw = promote_type(T, eltype(b))
    R_t = R_raw <: Integer ? Rational{BigInt} : R_raw
    bv = R_t[R_t(x) for x in b]
    Ta = pomdp.mdp.transitions[ai]
    Oa = pomdp.observation_kernels[ai]
    w = Vector{R_t}(undef, ns)
    if pomdp.signal_of === :next
        pred = Ta * bv
        @inbounds for s in 1:ns
            w[s] = Oa[oi, s] * pred[s]
        end
    else
        u = Vector{R_t}(undef, ns)
        @inbounds for s in 1:ns
            u[s] = Oa[oi, s] * bv[s]
        end
        w = Ta * u
    end
    p_obs = sum(w)
    if p_obs <= zero(R_t)
        return zeros(R_t, ns), zero(R_t)
    end
    if R_t <: Rational
        b_next = R_t[v // p_obs for v in w]
        return b_next, p_obs
    end
    return w ./ p_obs, p_obs
end

# Fast internal Float64 belief update skipping full simplex validation (used inside solvers).
function _fast_belief_update(K_ao::Matrix{Float64}, b::Vector{Float64})
    w = K_ao * b
    p = sum(w)
    if p <= 1.0e-15
        return w, 0.0
    end
    w ./= p
    return w, p
end

"""
    AlphaVectorPolicy

Immutable piecewise-linear convex value function and policy for an [`EcologicalPOMDP`](@ref),
represented by a matrix of α-vectors `vectors[i, s]` and their associated action indices
`vector_actions[i]`.

Fields:
- `states::Vector{Symbol}`, `actions::Vector{Symbol}`
- `vectors::Matrix{T}`: rows are α-vectors; value at belief `b` is `max_i (vectors * b)[i]`.
- `vector_actions::Vector{Int}`: action index for each row of `vectors`.
- `method::Symbol`: solver identifier (`:qmdp`, `:fib`, `:pbvi`, `:perseus`, `:sarsop`,
  `:finite_horizon_exact`, `:finite_horizon_pbvi`).
- `lower_bound::Union{Nothing,Float64}`: certified lower bound at initial belief `b0` (if available).
- `upper_bound::Union{Nothing,Float64}`: certified upper bound at `b0` (if available).
- `bellman_gap::Union{Nothing,Float64}`: certified gap `upper_bound - lower_bound` (if available).
- `belief_points::Union{Nothing,Vector{Vector{Float64}}}`: representative belief set used.
- `stage_vectors::Union{Nothing,Vector{Tuple{Matrix{T},Vector{Int}}}}`: for finite-horizon
  solutions, stage `n` holds `(vectors, vector_actions)` with `n` periods remaining.
- `iterations::Int`, `converged::Bool`.
"""
struct AlphaVectorPolicy{T <: Real}
    states::Vector{Symbol}
    actions::Vector{Symbol}
    vectors::Matrix{T}
    vector_actions::Vector{Int}
    method::Symbol
    lower_bound::Union{Nothing, Float64}
    upper_bound::Union{Nothing, Float64}
    bellman_gap::Union{Nothing, Float64}
    belief_points::Union{Nothing, Vector{Vector{Float64}}}
    stage_vectors::Union{Nothing, Vector{Tuple{Matrix{T}, Vector{Int}}}}
    iterations::Int
    converged::Bool
end

"""
    alpha_value(alphas, b::AbstractVector{<:Real}; remaining = nothing) -> Real

Evaluate the piecewise-linear convex value function `V(b) = max_i α_i ⋅ b` represented by an
[`AlphaVectorPolicy`](@ref) or a matrix `alphas` whose rows are α-vectors. For a
finite-horizon policy with `stage_vectors`, pass `remaining = n` to evaluate with `n` periods
remaining.
"""
function alpha_value(vectors::AbstractMatrix{<:Real}, b::AbstractVector{<:Real})
    size(vectors, 2) == length(b) ||
        throw(POMDPDomainError("α-vector width $(size(vectors, 2)) != belief length $(length(b))"))
    size(vectors, 1) >= 1 || throw(POMDPDomainError("α-vector set must not be empty"))
    best = dot(view(vectors, 1, :), b)
    for i in 2:size(vectors, 1)
        v = dot(view(vectors, i, :), b)
        v > best && (best = v)
    end
    return best
end

function alpha_value(
        pol::AlphaVectorPolicy, b::AbstractVector{<:Real};
        remaining::Union{Nothing, Integer} = nothing
    )
    if remaining !== nothing && pol.stage_vectors !== nothing
        1 <= remaining <= length(pol.stage_vectors) ||
            throw(ArgumentError("remaining must be in 1:$(length(pol.stage_vectors)), got $remaining"))
        return alpha_value(first(pol.stage_vectors[remaining]), b)
    end
    return alpha_value(pol.vectors, b)
end

"""
    alpha_action(pol::AlphaVectorPolicy, b::AbstractVector{<:Real};
                 remaining = nothing) -> Symbol

Return the optimal action label recommended by `pol` at belief `b` (with `remaining` periods
left for finite-horizon policies).
"""
function alpha_action(
        pol::AlphaVectorPolicy, b::AbstractVector{<:Real};
        remaining::Union{Nothing, Integer} = nothing
    )
    idx = _alpha_best_action_index(pol, b; remaining)
    return pol.actions[idx]
end

function _alpha_best_action_index(
        pol::AlphaVectorPolicy, b::AbstractVector{<:Real};
        remaining::Union{Nothing, Integer} = nothing
    )
    vecs, acts = if remaining !== nothing && pol.stage_vectors !== nothing
        1 <= remaining <= length(pol.stage_vectors) ||
            throw(ArgumentError("remaining must be in 1:$(length(pol.stage_vectors)), got $remaining"))
        pol.stage_vectors[remaining]
    else
        (pol.vectors, pol.vector_actions)
    end
    size(vecs, 2) == length(b) ||
        throw(POMDPDomainError("α-vector width $(size(vecs, 2)) != belief length $(length(b))"))
    best_i = 1
    best_v = dot(view(vecs, 1, :), b)
    for i in 2:size(vecs, 1)
        v = dot(view(vecs, i, :), b)
        if v > best_v
            best_v = v
            best_i = i
        end
    end
    return acts[best_i]
end

"""
    prune_alpha_vectors(vectors::AbstractMatrix{<:Real}, vector_actions::AbstractVector{<:Integer};
                        atol = 1e-10) -> (pruned_vectors, pruned_actions)
    prune_alpha_vectors(pol::AlphaVectorPolicy; atol = 1e-10) -> AlphaVectorPolicy

Remove duplicate and pointwise-dominated α-vectors while preserving `max_i α_i ⋅ b` for every
belief `b` on the simplex (up to `atol`). For two-state problems, computes the exact convex
upper envelope over `[0, 1]`.
"""
function prune_alpha_vectors(
        vectors::AbstractMatrix{T},
        vector_actions::AbstractVector{<:Integer};
        atol::Real = 1.0e-10
    ) where {T <: Real}
    m, ns = size(vectors)
    length(vector_actions) == m ||
        throw(POMDPDomainError("vector_actions length $(length(vector_actions)) != $m rows"))
    m <= 1 && return Matrix{T}(vectors), Int[Int(a) for a in vector_actions]
    if ns == 2
        keep = _envelope_2d(vectors, atol)
        return Matrix{T}(vectors[keep, :]), Int[Int(vector_actions[i]) for i in keep]
    end
    # Sort descending by row sum so dominating vectors come first
    order = sortperm([sum(view(vectors, i, :)) for i in 1:m]; rev = true)
    kept = Int[]
    for idx in order
        dominated = false
        for prev in kept
            all_ge = true
            @inbounds for s in 1:ns
                if vectors[prev, s] + atol < vectors[idx, s]
                    all_ge = false
                    break
                end
            end
            if all_ge
                dominated = true
                break
            end
        end
        dominated || push!(kept, idx)
    end
    sort!(kept)
    return Matrix{T}(vectors[kept, :]), Int[Int(vector_actions[i]) for i in kept]
end

function prune_alpha_vectors(pol::AlphaVectorPolicy{T}; atol::Real = 1.0e-10) where {T}
    V, A = prune_alpha_vectors(pol.vectors, pol.vector_actions; atol)
    return AlphaVectorPolicy{T}(
        copy(pol.states), copy(pol.actions), V, A, pol.method,
        pol.lower_bound, pol.upper_bound, pol.bellman_gap,
        pol.belief_points, pol.stage_vectors, pol.iterations,
        pol.converged
    )
end

# Exact 2-state upper envelope of lines α[i, 1] * (1 - x) + α[i, 2] * x over x ∈ [0, 1].
function _envelope_2d(G::AbstractMatrix{T}, atol::Real) where {T <: Real}
    m = size(G, 1)
    m <= 1 && return collect(1:m)
    # Use Float64 for crossing checks when T is floating point, exact for Rational
    slopes = [G[i, 2] - G[i, 1] for i in 1:m]
    order = sort(1:m; by = i -> (slopes[i], -G[i, 1], i))
    hull = Int[]
    g_scale = T <: Rational ? one(T) : max(one(T), maximum(abs, G))
    slope_tol = T <: Rational ? zero(T) : max(T(atol), T(1.0e-12) * g_scale)
    x_tol = T <: Rational ? zero(T) : T(atol)
    for i in order
        if !isempty(hull)
            prev = hull[end]
            if abs(slopes[prev] - slopes[i]) <= slope_tol
                if G[i, 1] > G[prev, 1] + slope_tol
                    pop!(hull)
                else
                    continue
                end
            end
        end
        while length(hull) >= 2
            a, b = hull[end - 1], hull[end]
            # Crossing(a, i) <= Crossing(a, b) => b is redundant on [0, 1]
            c_ai = (G[a, 1] - G[i, 1]) / (slopes[i] - slopes[a])
            c_ab = (G[a, 1] - G[b, 1]) / (slopes[b] - slopes[a])
            if c_ai <= c_ab + x_tol
                pop!(hull)
            else
                break
            end
        end
        push!(hull, i)
    end
    keep = Int[]
    for k in eachindex(hull)
        i = hull[k]
        from = if k == 1
            zero(Float64)
        else
            j = hull[k - 1]
            max(0.0, Float64(G[j, 1] - G[i, 1]) / Float64(slopes[i] - slopes[j]))
        end
        to = if k == length(hull)
            one(Float64)
        else
            j = hull[k + 1]
            min(1.0, Float64(G[i, 1] - G[j, 1]) / Float64(slopes[j] - slopes[i]))
        end
        from < to - Float64(x_tol) && push!(keep, i)
    end
    if isempty(keep)
        # Degenerate all-equal lines: keep first
        push!(keep, first(hull))
    end
    return sort!(keep)
end

# Initial valid lower-bound α-vectors: exact value vectors of every constant-action policy
# V^{const a} = (I - γ T_aᵀ)⁻¹ R[a, :]. Every such vector is achieved by a valid open-loop
# policy, so max_a V^{const a} ⋅ b ≤ V*(b) everywhere on the simplex.
function _initial_lower_alphas(pomdp::EcologicalPOMDP)
    mdp = pomdp.mdp
    na, ns = n_actions(pomdp), n_states(pomdp)
    γ = Float64(mdp.discount)
    V = Matrix{Float64}(undef, na, ns)
    for a in 1:na
        Ta = Matrix{Float64}(mdp.transitions[a])
        ra = Float64[Float64(mdp.rewards[a, s]) for s in 1:ns]
        A = Matrix{Float64}(I, ns, ns) .- γ .* permutedims(Ta)
        V[a, :] = A \ ra
    end
    return prune_alpha_vectors(V, collect(1:na))
end

# ------------------------------------------------------------------------------
# QMDP & FIB (Fast Informed Bound) Upper-Bound Solvers
# ------------------------------------------------------------------------------

"""
    solve_qmdp(pomdp::EcologicalPOMDP; tol = 1e-10, max_iter = 10_000,
               b0 = nothing) -> AlphaVectorPolicy

Compute the QMDP upper bound and heuristic policy for an infinite-horizon discounted
[`EcologicalPOMDP`](@ref).

Solves the underlying fully observed [`EcologicalMDP`](@ref) for `Q*(a, s)` and uses its
rows as `|A|` α-vectors. Always satisfies `V*(b) ≤ V_QMDP(b) ≤ V_perfect(b)` for every belief
`b`.
"""
function solve_qmdp(
        pomdp::EcologicalPOMDP; tol::Real = 1.0e-10, max_iter::Integer = 10_000,
        b0::Union{Nothing, AbstractVector{<:Real}} = nothing
    )
    mdp_pol = value_iteration(pomdp.mdp; tol, max_iter)
    vecs = Matrix{Float64}(mdp_pol.q_values)
    acts = collect(1:n_actions(pomdp))
    ub = b0 === nothing ? nothing : Float64(alpha_value(vecs, Float64.(b0)))
    return AlphaVectorPolicy{Float64}(
        state_labels(pomdp), action_labels(pomdp), vecs, acts,
        :qmdp, nothing, ub, nothing, nothing, nothing,
        mdp_pol.iterations, mdp_pol.converged
    )
end

"""
    solve_fib(pomdp::EcologicalPOMDP; tol = 1e-9, max_iter = 5_000,
              b0 = nothing, strict = false) -> AlphaVectorPolicy

Compute the Fast Informed Bound (Hauskrecht 2000) for an infinite-horizon discounted
[`EcologicalPOMDP`](@ref):

    α_a^{(k+1)}(s) = R[a, s] + γ ∑_o max_{a′} (K_{a,o}ᵀ α_{a′}^{(k)})(s)

Always produces a tighter (or equal) certified upper bound than QMDP:
`V*(b) ≤ V_FIB(b) ≤ V_QMDP(b) ≤ V_perfect(b)` for every belief `b`.
"""
function solve_fib(
        pomdp::EcologicalPOMDP; tol::Real = 1.0e-9, max_iter::Integer = 5_000,
        b0::Union{Nothing, AbstractVector{<:Real}} = nothing, strict::Bool = false
    )
    pomdp.mdp.discount < 1 ||
        throw(POMDPDomainError("solve_fib requires discount < 1, got $(pomdp.mdp.discount)"))
    (isfinite(tol) && tol > 0) || throw(ArgumentError("tol must be positive, got $tol"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be at least 1, got $max_iter"))
    na, ns, no = n_actions(pomdp), n_states(pomdp), n_observations(pomdp)
    γ = Float64(pomdp.mdp.discount)
    R = Matrix{Float64}(pomdp.mdp.rewards)
    kernels = _ao_kernels_float(pomdp)
    # Initialize at QMDP Q-values (valid upper bound -> monotone descent from above!)
    qmdp = solve_qmdp(pomdp; tol = min(Float64(tol), 1.0e-10))
    α = copy(qmdp.vectors)
    α_next = similar(α)
    tmp = Vector{Float64}(undef, ns)
    best_s = Vector{Float64}(undef, ns)
    iters = 0
    residual = Inf
    converged = false
    for k in 1:max_iter
        iters = k
        for a in 1:na
            @inbounds for s in 1:ns
                α_next[a, s] = R[a, s]
            end
            for o in 1:no
                Kt = permutedims(kernels[a][o])
                mul!(best_s, Kt, view(α, 1, :))
                for a2 in 2:na
                    mul!(tmp, Kt, view(α, a2, :))
                    @inbounds for s in 1:ns
                        tmp[s] > best_s[s] && (best_s[s] = tmp[s])
                    end
                end
                @inbounds for s in 1:ns
                    α_next[a, s] += γ * best_s[s]
                end
            end
        end
        residual = maximum(abs, α_next .- α)
        α .= α_next
        if residual <= tol
            converged = true
            break
        end
    end
    if !converged && strict
        throw(
            ConvergenceError(
                :solve_fib, iters, residual, Float64(tol),
                "FIB did not converge within $max_iter iterations"
            )
        )
    end
    ub = b0 === nothing ? nothing : Float64(alpha_value(α, Float64.(b0)))
    return AlphaVectorPolicy{Float64}(
        state_labels(pomdp), action_labels(pomdp), α,
        collect(1:na), :fib, nothing, ub, nothing, nothing,
        nothing, iters, converged
    )
end

# ------------------------------------------------------------------------------
# Point-Based Backups & Reachable Belief Expansion (PBVI & Perseus)
# ------------------------------------------------------------------------------

function _l1_min_distance(b::Vector{Float64}, B::Vector{Vector{Float64}})
    best = Inf
    for q in B
        d = 0.0
        @inbounds for i in eachindex(b)
            d += abs(b[i] - q[i])
        end
        d < best && (best = d)
    end
    return best
end

function _seed_beliefs(ns::Int, b0::Union{Nothing, AbstractVector{<:Real}})
    B = Vector{Float64}[]
    if b0 !== nothing
        push!(B, Float64[Float64(x) for x in b0])
    end
    u = fill(1.0 / ns, ns)
    _l1_min_distance(u, B) > 1.0e-9 && push!(B, u)
    if ns <= 16
        for s in 1:ns
            e = zeros(Float64, ns)
            e[s] = 1.0
            _l1_min_distance(e, B) > 1.0e-9 && push!(B, e)
        end
    end
    return B
end

# Stochastic Simulation with Exploratory Action (SSEA, Pineau et al. 2003): expand reachable
# beliefs by adding farthest reachable successor in L1 distance from existing belief set.
function _expand_beliefs_ssea!(
        B::Vector{Vector{Float64}}, kernels, target::Int,
        rng::AbstractRNG
    )
    na = length(kernels)
    no = length(kernels[1])
    while length(B) < target
        n_curr = length(B)
        added_any = false
        for i in 1:n_curr
            length(B) >= target && break
            b = B[i]
            best_b = nothing
            best_d = 1.0e-6
            for a in 1:na
                # Sample or scan positive-probability observations
                for o in 1:no
                    b_next, p = _fast_belief_update(kernels[a][o], b)
                    p <= 1.0e-12 && continue
                    d = _l1_min_distance(b_next, B)
                    if d > best_d
                        best_d = d
                        best_b = b_next
                    end
                end
            end
            if best_b !== nothing
                push!(B, best_b)
                added_any = true
            end
        end
        # If deterministic enumeration found no new beliefs, try random exploratory walk
        if !added_any
            b = B[rand(rng, 1:length(B))]
            for _ in 1:5
                a = rand(rng, 1:na)
                probs = Float64[sum(kernels[a][o] * b) for o in 1:no]
                sp = sum(probs)
                sp <= 1.0e-12 && break
                probs ./= sp
                o = _sample_categorical(probs, rng)
                b_next, p = _fast_belief_update(kernels[a][o], b)
                p <= 1.0e-12 && break
                b = b_next
                if _l1_min_distance(b, B) > 1.0e-6
                    push!(B, b)
                    added_any = true
                    break
                end
            end
            added_any || break
        end
    end
    return B
end

# Precompute G_{a,o} = Γ * K_{a,o} (row i of G_{a,o} is α_iᵀ K_{a,o}).
function _precompute_ao_products(Γ::Matrix{Float64}, kernels)
    na = length(kernels)
    no = length(kernels[1])
    prods = Vector{Vector{Matrix{Float64}}}(undef, na)
    for a in 1:na
        pa = Vector{Matrix{Float64}}(undef, no)
        for o in 1:no
            pa[o] = Γ * kernels[a][o]
        end
        prods[a] = pa
    end
    return prods
end

# Exact point-based Bellman backup at a single belief `b`.
function _point_backup_single(b::Vector{Float64}, R::Matrix{Float64}, prods, γ::Float64)
    na, ns = size(R)
    no = length(prods[1])
    best_vec = Vector{Float64}(undef, ns)
    best_val = -Inf
    best_act = 1
    cand = Vector{Float64}(undef, ns)
    for a in 1:na
        @inbounds for s in 1:ns
            cand[s] = R[a, s]
        end
        for o in 1:no
            G = prods[a][o]
            n_rows = size(G, 1)
            bi = 1
            bv = dot(view(G, 1, :), b)
            for i in 2:n_rows
                v = dot(view(G, i, :), b)
                if v > bv
                    bv = v
                    bi = i
                end
            end
            @inbounds for s in 1:ns
                cand[s] += γ * G[bi, s]
            end
        end
        val = dot(cand, b)
        if val > best_val
            best_val = val
            best_act = a
            copyto!(best_vec, cand)
        end
    end
    return best_vec, best_act, best_val
end

# Full PBVI synchronous backup over all beliefs in B.
function _pbvi_backup_all(
        Γ::Matrix{Float64}, B::Vector{Vector{Float64}},
        R::Matrix{Float64},
        kernels, γ::Float64
    )
    prods = _precompute_ao_products(Γ, kernels)
    ns = size(R, 2)
    nb = length(B)
    out = Matrix{Float64}(undef, nb, ns)
    acts = Vector{Int}(undef, nb)
    for (j, b) in enumerate(B)
        vec, act, _ = _point_backup_single(b, R, prods, γ)
        out[j, :] = vec
        acts[j] = act
    end
    return prune_alpha_vectors(out, acts)
end

# Exact 2-state finite-horizon backup (Minkowski sum of 2D envelopes), matching Chadès 2008.
function _exact_2d_backup(Γ::Matrix{Float64}, R::Matrix{Float64}, kernels, γ::Float64)
    na = size(R, 1)
    blocks = Matrix{Float64}[]
    tags = Int[]
    for a in 1:na
        sums = reshape(Float64[R[a, 1], R[a, 2]], 1, 2)
        for K in kernels[a]
            later = γ .* (Γ * K)
            keep_l = _envelope_2d(later, 1.0e-12)
            later_env = later[keep_l, :]
            # Pairwise sum then prune to exact 2D upper envelope
            m1, m2 = size(sums, 1), size(later_env, 1)
            combined = Matrix{Float64}(undef, m1 * m2, 2)
            idx = 0
            for i in 1:m1, j in 1:m2
                idx += 1
                combined[idx, 1] = sums[i, 1] + later_env[j, 1]
                combined[idx, 2] = sums[i, 2] + later_env[j, 2]
            end
            keep_c = _envelope_2d(combined, 1.0e-12)
            sums = combined[keep_c, :]
        end
        push!(blocks, sums)
        append!(tags, fill(a, size(sums, 1)))
    end
    all_rows = reduce(vcat, blocks)
    keep = _envelope_2d(all_rows, 1.0e-12)
    return all_rows[keep, :], tags[keep]
end

"""
    solve_pbvi(pomdp::EcologicalPOMDP; b0 = nothing, n_beliefs = 64, max_iter = 200,
               expansion_steps = 4, tol = 1e-6, horizon = pomdp.mdp.horizon,
               exact_2d = true, rng = Xoshiro(1)) -> AlphaVectorPolicy

Solve an [`EcologicalPOMDP`](@ref) by Point-Based Value Iteration (Pineau, Gordon & Thrun
2003), scaling cleanly to dozens or hundreds of states.

- When `horizon === nothing` (infinite horizon, requires `discount < 1`), alternates SSEA
  reachable-belief expansion with synchronous point-based Bellman backups starting from the
  guaranteed lower bound of constant-action value vectors.
- When `horizon::Integer` is given (finite horizon, supports `discount ∈ [0, 1]`), performs
  `horizon` backward stages and stores every stage's α-vector set in `stage_vectors`. For
  two-state problems with `exact_2d = true`, uses exact 2D upper-envelope backups.
"""
function solve_pbvi(
        pomdp::EcologicalPOMDP;
        b0::Union{Nothing, AbstractVector{<:Real}} = nothing,
        n_beliefs::Integer = 64, max_iter::Integer = 200,
        expansion_steps::Integer = 4, tol::Real = 1.0e-6,
        horizon::Union{Nothing, Integer} = pomdp.mdp.horizon,
        exact_2d::Bool = true, rng::AbstractRNG = Xoshiro(1)
    )
    ns = n_states(pomdp)
    b0 !== nothing && _check_probability_vector(b0, ns, "b0", POMDPDomainError)
    n_beliefs >= 1 || throw(ArgumentError("n_beliefs must be at least 1, got $n_beliefs"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be at least 1, got $max_iter"))
    (isfinite(tol) && tol > 0) || throw(ArgumentError("tol must be positive, got $tol"))
    R = Matrix{Float64}(pomdp.mdp.rewards)
    γ = Float64(pomdp.mdp.discount)
    kernels = _ao_kernels_float(pomdp)
    b0_f = b0 === nothing ? nothing : Float64[Float64(x) for x in b0]

    # Finite-horizon PBVI (or exact 2D envelope when ns == 2 and exact_2d == true)
    if horizon !== nothing
        horizon >= 1 || throw(ArgumentError("horizon must be at least 1, got $horizon"))
        H = Int(horizon)
        if ns == 2 && exact_2d
            stages = Vector{Tuple{Matrix{Float64}, Vector{Int}}}(undef, H)
            Γ = zeros(Float64, 1, 2)
            acts = [1]
            for n in 1:H
                Γ, acts = _exact_2d_backup(Γ, R, kernels, γ)
                stages[n] = (Γ, acts)
            end
            lb = b0_f === nothing ? nothing : Float64(alpha_value(Γ, b0_f))
            return AlphaVectorPolicy{Float64}(
                state_labels(pomdp), action_labels(pomdp), Γ,
                acts, :finite_horizon_exact, lb, lb,
                lb === nothing ? nothing : 0.0, nothing,
                stages,
                H, true
            )
        end
        B = _seed_beliefs(ns, b0_f)
        _expand_beliefs_ssea!(B, kernels, Int(n_beliefs), rng)
        stages = Vector{Tuple{Matrix{Float64}, Vector{Int}}}(undef, H)
        Γ = zeros(Float64, 1, ns)
        acts = [1]
        for n in 1:H
            Γ, acts = _pbvi_backup_all(Γ, B, R, kernels, γ)
            stages[n] = (Γ, acts)
        end
        lb = b0_f === nothing ? nothing : Float64(alpha_value(Γ, b0_f))
        return AlphaVectorPolicy{Float64}(
            state_labels(pomdp), action_labels(pomdp), Γ,
            acts,
            :finite_horizon_pbvi, lb, nothing, nothing, B,
            stages, H, true
        )
    end

    # Infinite-horizon PBVI
    γ < 1.0 ||
        throw(POMDPDomainError("infinite-horizon solve_pbvi requires discount < 1, got $γ"))
    B = _seed_beliefs(ns, b0_f)
    Γ, acts = _initial_lower_alphas(pomdp)
    exp_rounds = max(1, Int(expansion_steps))
    iters_per_round = max(1, cld(Int(max_iter), exp_rounds))
    total_iters = 0
    converged = false
    for round in 1:exp_rounds
        target = min(
            Int(n_beliefs),
            max(length(B), ceil(Int, Int(n_beliefs) * round / exp_rounds))
        )
        _expand_beliefs_ssea!(B, kernels, target, rng)
        prev_vals = Float64[alpha_value(Γ, b) for b in B]
        for _ in 1:iters_per_round
            total_iters += 1
            Γ, acts = _pbvi_backup_all(Γ, B, R, kernels, γ)
            new_vals = Float64[alpha_value(Γ, b) for b in B]
            diff = maximum(abs, new_vals .- prev_vals)
            prev_vals = new_vals
            if diff <= tol
                if round == exp_rounds
                    converged = true
                end
                break
            end
            total_iters >= max_iter && break
        end
        total_iters >= max_iter && break
    end
    lb = b0_f === nothing ? nothing : Float64(alpha_value(Γ, b0_f))
    return AlphaVectorPolicy{Float64}(
        state_labels(pomdp), action_labels(pomdp), Γ, acts,
        :pbvi, lb, nothing, nothing, B, nothing, total_iters,
        converged
    )
end

"""
    solve_perseus(pomdp::EcologicalPOMDP; b0 = nothing, n_beliefs = 128, max_iter = 300,
                  tol = 1e-6, rng = Xoshiro(1)) -> AlphaVectorPolicy

Solve an infinite-horizon discounted [`EcologicalPOMDP`](@ref) by Perseus randomised
point-based value iteration (Spaan & Vlassis 2005).

Samples a reachable belief set `B` and updates only unimproved beliefs at each sweep,
guaranteeing monotonic lower-bound improvement `V_{k+1}(b) ≥ V_k(b)` for every `b ∈ B`.
"""
function solve_perseus(
        pomdp::EcologicalPOMDP;
        b0::Union{Nothing, AbstractVector{<:Real}} = nothing,
        n_beliefs::Integer = 128, max_iter::Integer = 300, tol::Real = 1.0e-6,
        rng::AbstractRNG = Xoshiro(1)
    )
    ns = n_states(pomdp)
    b0 !== nothing && _check_probability_vector(b0, ns, "b0", POMDPDomainError)
    γ = Float64(pomdp.mdp.discount)
    γ < 1.0 || throw(POMDPDomainError("solve_perseus requires discount < 1, got $γ"))
    n_beliefs >= 1 || throw(ArgumentError("n_beliefs must be at least 1, got $n_beliefs"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be at least 1, got $max_iter"))
    (isfinite(tol) && tol > 0) || throw(ArgumentError("tol must be positive, got $tol"))
    R = Matrix{Float64}(pomdp.mdp.rewards)
    kernels = _ao_kernels_float(pomdp)
    b0_f = b0 === nothing ? nothing : Float64[Float64(x) for x in b0]
    B = _seed_beliefs(ns, b0_f)
    _expand_beliefs_ssea!(B, kernels, Int(n_beliefs), rng)
    nb = length(B)
    Γ, acts = _initial_lower_alphas(pomdp)
    old_vals = Float64[alpha_value(Γ, b) for b in B]
    iters = 0
    converged = false
    for k in 1:max_iter
        iters = k
        prods = _precompute_ao_products(Γ, kernels)
        unimproved = collect(1:nb)
        new_rows = Vector{Float64}[]
        new_acts = Int[]
        new_vals = fill(-Inf, nb)
        while !isempty(unimproved)
            pick_pos = rand(rng, 1:length(unimproved))
            bi = unimproved[pick_pos]
            b = B[bi]
            vec, act, val = _point_backup_single(b, R, prods, γ)
            if val + 1.0e-12 < old_vals[bi]
                # Keep the best vector from Γ at b so V_{k+1}(b) >= V_k(b)
                best_old = argmax(Γ * b)
                vec = Vector{Float64}(Γ[best_old, :])
                act = acts[best_old]
            end
            push!(new_rows, vec)
            push!(new_acts, act)
            still = Int[]
            for idx in unimproved
                v = dot(vec, B[idx])
                v > new_vals[idx] && (new_vals[idx] = v)
                if new_vals[idx] + 1.0e-12 < old_vals[idx]
                    push!(still, idx)
                end
            end
            unimproved = still
        end
        Γ_cand = permutedims(reduce(hcat, new_rows))
        Γ, acts = prune_alpha_vectors(Γ_cand, new_acts)
        # Recompute exact values of pruned Γ over B
        cur_vals = Float64[alpha_value(Γ, b) for b in B]
        diff = maximum(abs, cur_vals .- old_vals)
        old_vals = cur_vals
        if diff <= tol
            converged = true
            break
        end
    end
    lb = b0_f === nothing ? nothing : Float64(alpha_value(Γ, b0_f))
    return AlphaVectorPolicy{Float64}(
        state_labels(pomdp), action_labels(pomdp), Γ, acts,
        :perseus, lb, nothing, nothing, B, nothing, iters,
        converged
    )
end

# ------------------------------------------------------------------------------
# SARSOP-Style Anytime Belief-Tree Search with Certified Sawtooth Upper Bound
# ------------------------------------------------------------------------------

mutable struct _SawtoothUpperBound
    corners::Vector{Float64}
    fib_vectors::Matrix{Float64}
    points::Vector{Vector{Float64}}
    values::Vector{Float64}
    gaps::Vector{Float64}
end

function _sawtooth_eval(u::_SawtoothUpperBound, b::Vector{Float64})
    ns = length(b)
    plane = 0.0
    @inbounds for s in 1:ns
        plane += b[s] * u.corners[s]
    end
    bound = min(plane, alpha_value(u.fib_vectors, b))
    pts = u.points
    gaps = u.gaps
    @inbounds for i in eachindex(pts)
        gap = gaps[i]
        gap >= -1.0e-14 && continue
        q = pts[i]
        share = Inf
        for s in 1:ns
            qs = q[s]
            qs <= 1.0e-15 && continue
            r = b[s] / qs
            r < share && (share = r)
        end
        if isfinite(share) && share > 0.0
            cand = plane + share * gap
            cand < bound && (bound = cand)
        end
    end
    return bound
end

function _sawtooth_update!(
        u::_SawtoothUpperBound, b::Vector{Float64}, new_val::Float64,
        max_points::Int
    )
    ns = length(b)
    # Check if b is a simplex corner
    corner_s = 0
    for s in 1:ns
        if b[s] > 1.0 - 1.0e-12
            corner_s = s
            break
        end
    end
    if corner_s != 0
        if new_val < u.corners[corner_s] - 1.0e-12
            u.corners[corner_s] = new_val
            for i in eachindex(u.points)
                u.gaps[i] = min(0.0, u.values[i] - dot(u.points[i], u.corners))
            end
        end
        return nothing
    end
    plane = dot(b, u.corners)
    gap = new_val - plane
    gap >= -1.0e-12 && return nothing
    # Replace an existing nearby point if one exists
    for i in eachindex(u.points)
        d = 0.0
        q = u.points[i]
        @inbounds for s in 1:ns
            d += abs(b[s] - q[s])
        end
        if d < 1.0e-6
            if new_val < u.values[i]
                u.values[i] = new_val
                u.gaps[i] = min(0.0, new_val - plane)
            end
            return nothing
        end
    end
    if length(u.points) >= max_points
        # Evict the point with smallest |gap| (least informative tooth)
        worst_i = argmax(u.gaps)
        if gap < u.gaps[worst_i]
            u.points[worst_i] = copy(b)
            u.values[worst_i] = new_val
            u.gaps[worst_i] = gap
        end
    else
        push!(u.points, copy(b))
        push!(u.values, new_val)
        push!(u.gaps, gap)
    end
    return nothing
end

function _sarsop_upper_q(
        u::_SawtoothUpperBound, b::Vector{Float64}, R::Matrix{Float64},
        kernels, γ::Float64, a::Int
    )
    ns = length(b)
    no = length(kernels[a])
    q = 0.0
    @inbounds for s in 1:ns
        q += R[a, s] * b[s]
    end
    for o in 1:no
        b_next, p = _fast_belief_update(kernels[a][o], b)
        p <= 1.0e-15 && continue
        q += γ * p * _sawtooth_eval(u, b_next)
    end
    return q
end

function _sarsop_upper_backup!(
        u::_SawtoothUpperBound, b::Vector{Float64},
        R::Matrix{Float64}, kernels, γ::Float64, max_points::Int
    )
    na = size(R, 1)
    best_q = -Inf
    best_a = 1
    for a in 1:na
        qa = _sarsop_upper_q(u, b, R, kernels, γ, a)
        if qa > best_q
            best_q = qa
            best_a = a
        end
    end
    _sawtooth_update!(u, b, best_q, max_points)
    return best_q, best_a
end

function _sarsop_lower_backup(
        Γ::Matrix{Float64}, acts::Vector{Int}, b::Vector{Float64},
        R::Matrix{Float64}, kernels, γ::Float64
    )
    na, ns = size(R)
    no = length(kernels[1])
    best_vec = Vector{Float64}(undef, ns)
    best_val = -Inf
    best_act = 1
    cand = Vector{Float64}(undef, ns)
    for a in 1:na
        @inbounds for s in 1:ns
            cand[s] = R[a, s]
        end
        for o in 1:no
            K = kernels[a][o]
            w = K * b
            p = sum(w)
            p <= 1.0e-15 && continue
            # Best alpha vector at w = K * b
            bi = 1
            bv = dot(view(Γ, 1, :), w)
            for i in 2:size(Γ, 1)
                v = dot(view(Γ, i, :), w)
                if v > bv
                    bv = v
                    bi = i
                end
            end
            # Contribution is γ * (Kᵀ * Γ[bi, :])
            α_row = view(Γ, bi, :)
            @inbounds for s in 1:ns
                acc = 0.0
                for s2 in 1:ns
                    acc += α_row[s2] * K[s2, s]
                end
                cand[s] += γ * acc
            end
        end
        val = dot(cand, b)
        if val > best_val
            best_val = val
            best_act = a
            copyto!(best_vec, cand)
        end
    end
    cur_val = alpha_value(Γ, b)
    if best_val > cur_val + 1.0e-12
        Γ_new = vcat(Γ, reshape(best_vec, 1, ns))
        acts_new = vcat(acts, best_act)
        return Γ_new, acts_new, best_val, true
    end
    return Γ, acts, cur_val, false
end

"""
    solve_sarsop(pomdp::EcologicalPOMDP, b0::AbstractVector{<:Real};
                 tol = 1e-3, max_iter = 500, max_nodes = 1_500,
                 max_depth = 60, rng = Xoshiro(1)) -> AlphaVectorPolicy

Anytime SARSOP-style belief-tree search (Kurniawati, Hsu & Lee 2008) for an infinite-horizon
discounted [`EcologicalPOMDP`](@ref) (`discount < 1`).

Maintains both a lower-bound α-vector set `Γ` (initialised from constant-action policies)
and a certified convex sawtooth upper bound `Υ` (initialised from [`solve_fib`](@ref)),
sampling optimistic high-uncertainty paths from `b0` and backing up both bounds until
`upper_bound - lower_bound ≤ tol` or `max_iter` trials are reached.

Always guarantees:
`lower_bound ≤ V*(b0) ≤ upper_bound ≤ V_FIB(b0) ≤ V_QMDP(b0) ≤ V_perfect(b0)`.
"""
function solve_sarsop(
        pomdp::EcologicalPOMDP, b0::AbstractVector{<:Real}; tol::Real = 1.0e-3,
        max_iter::Integer = 500, max_nodes::Integer = 1_500,
        max_depth::Integer = 60, rng::AbstractRNG = Xoshiro(1)
    )
    ns = n_states(pomdp)
    _check_probability_vector(b0, ns, "b0", POMDPDomainError)
    γ = Float64(pomdp.mdp.discount)
    γ < 1.0 || throw(POMDPDomainError("solve_sarsop requires discount < 1, got $γ"))
    (isfinite(tol) && tol > 0) || throw(ArgumentError("tol must be positive, got $tol"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be at least 1, got $max_iter"))
    b0_f = Float64[Float64(x) for x in b0]
    R = Matrix{Float64}(pomdp.mdp.rewards)
    kernels = _ao_kernels_float(pomdp)
    no = n_observations(pomdp)

    # Certified lower bound Γ and certified FIB upper bound
    Γ, acts = _initial_lower_alphas(pomdp)
    fib = solve_fib(pomdp; tol = min(Float64(tol) * 1.0e-2, 1.0e-9), b0 = b0_f)
    corners = Float64[maximum(view(fib.vectors, :, s)) for s in 1:ns]
    saw = _SawtoothUpperBound(
        corners, copy(fib.vectors), Vector{Float64}[], Float64[],
        Float64[]
    )

    # Initial warm-up sweep on corners (when moderate state space) & b0
    if ns <= 32
        for s in 1:ns
            e = zeros(Float64, ns)
            e[s] = 1.0
            Γ, acts, _, _ = _sarsop_lower_backup(Γ, acts, e, R, kernels, γ)
            _sarsop_upper_backup!(saw, e, R, kernels, γ, Int(max_nodes))
        end
    end
    Γ, acts, _, _ = _sarsop_lower_backup(Γ, acts, b0_f, R, kernels, γ)
    _sarsop_upper_backup!(saw, b0_f, R, kernels, γ, Int(max_nodes))

    lb = alpha_value(Γ, b0_f)
    ub = _sawtooth_eval(saw, b0_f)
    gap = max(0.0, ub - lb)
    iters = 0
    visited_set = Vector{Float64}[copy(b0_f)]

    for trial in 1:max_iter
        gap <= tol && break
        iters = trial
        # Periodically tighten corner bounds to sharpen the sawtooth roof
        if ns <= 32 && (trial == 1 || mod(trial, 15) == 0)
            for s in 1:ns
                e = zeros(Float64, ns)
                e[s] = 1.0
                Γ, acts, _, _ = _sarsop_lower_backup(Γ, acts, e, R, kernels, γ)
                _sarsop_upper_backup!(saw, e, R, kernels, γ, Int(max_nodes))
            end
        end
        # Sample an optimistic high-excess-uncertainty belief path from b0
        path = Vector{Float64}[copy(b0_f)]
        b = copy(b0_f)
        disc = 1.0
        for depth in 1:max_depth
            _, a_opt = _sarsop_upper_backup!(saw, b, R, kernels, γ, Int(max_nodes))
            disc *= γ
            disc < 1.0e-9 && break
            # Choose observation maximising weighted excess uncertainty
            best_score = 0.0
            best_next = nothing
            for o in 1:no
                b_next, p = _fast_belief_update(kernels[a_opt][o], b)
                p <= 1.0e-14 && continue
                w_gap = _sawtooth_eval(saw, b_next) - alpha_value(Γ, b_next)
                excess = w_gap - Float64(tol) / (2.0 * disc)
                score = p * excess
                if score > best_score
                    best_score = score
                    best_next = b_next
                end
            end
            best_next === nothing && break
            b = best_next
            push!(path, b)
            if length(visited_set) < max_nodes && _l1_min_distance(b, visited_set) > 1.0e-5
                push!(visited_set, copy(b))
            end
        end
        # Backup backwards from leaf to root
        for idx in length(path):-1:1
            bp = path[idx]
            Γ, acts, _, _ = _sarsop_lower_backup(Γ, acts, bp, R, kernels, γ)
            _sarsop_upper_backup!(saw, bp, R, kernels, γ, Int(max_nodes))
        end
        # Periodic pruning of dominated α-vectors
        if size(Γ, 1) > 64 && mod(trial, 10) == 0
            Γ, acts = prune_alpha_vectors(Γ, acts)
        end
        lb = alpha_value(Γ, b0_f)
        ub = _sawtooth_eval(saw, b0_f)
        gap = max(0.0, ub - lb)
    end
    Γ, acts = prune_alpha_vectors(Γ, acts)
    lb = alpha_value(Γ, b0_f)
    ub = max(lb, _sawtooth_eval(saw, b0_f))
    gap = max(0.0, ub - lb)
    return AlphaVectorPolicy{Float64}(
        state_labels(pomdp), action_labels(pomdp), Γ, acts,
        :sarsop, lb, ub, gap, visited_set, nothing, iters,
        gap <= tol
    )
end

# ------------------------------------------------------------------------------
# POMDP Simulation & Adaptive Value Decomposition
# ------------------------------------------------------------------------------

"""
    simulate_pomdp(pomdp::EcologicalPOMDP, policy, b0::AbstractVector{<:Real};
                   horizon, initial_state = nothing, rng = Xoshiro(1)) -> NamedTuple

Simulate one partially observed trajectory of `pomdp` for `horizon` periods starting from
prior belief `b0` under `policy` (an [`AlphaVectorPolicy`](@ref), an [`MDPPolicy`](@ref), a
fixed vector of action labels/indices, or a callable `policy(b, t)`).

If `initial_state` is omitted, the true initial state is sampled from `b0`. Returns
`(; states, actions, observations, beliefs, rewards, discounted_return, total_return)`.
"""
function simulate_pomdp(
        pomdp::EcologicalPOMDP, policy, b0::AbstractVector{<:Real};
        horizon::Integer, initial_state = nothing,
        rng::AbstractRNG = Xoshiro(1)
    )
    ns = n_states(pomdp)
    _check_probability_vector(b0, ns, "b0", POMDPDomainError)
    horizon >= 1 || throw(ArgumentError("horizon must be at least 1, got $horizon"))
    H = Int(horizon)
    b = Float64[Float64(x) for x in b0]
    s = if initial_state === nothing
        _sample_categorical(b, rng)
    else
        _resolve_index(pomdp.mdp.states, initial_state, "initial_state", POMDPDomainError)
    end
    states = Vector{Symbol}(undef, H + 1)
    actions = Vector{Symbol}(undef, H)
    observations = Vector{Symbol}(undef, H)
    beliefs = Vector{Vector{Float64}}(undef, H + 1)
    rewards = Vector{Float64}(undef, H)
    states[1] = pomdp.mdp.states[s]
    beliefs[1] = copy(b)
    γ = Float64(pomdp.mdp.discount)
    disc = 1.0
    disc_ret = 0.0
    tot_ret = 0.0
    for t in 1:H
        rem = H - t + 1
        a = if policy isa AlphaVectorPolicy
            _alpha_best_action_index(
                policy, b;
                remaining = policy.stage_vectors === nothing ? nothing :
                    min(rem, length(policy.stage_vectors))
            )
        elseif policy isa MDPPolicy
            policy.policy[argmax(b)]
        elseif policy isa AbstractVector{<:Integer}
            Int(policy[min(t, length(policy))])
        elseif policy isa AbstractVector{Symbol}
            _resolve_index(
                pomdp.mdp.actions, policy[min(t, length(policy))], "action",
                POMDPDomainError
            )
        else
            _resolve_index(pomdp.mdp.actions, policy(b, t), "action", POMDPDomainError)
        end
        r = Float64(pomdp.mdp.rewards[a, s])
        actions[t] = pomdp.mdp.actions[a]
        rewards[t] = r
        disc_ret += disc * r
        tot_ret += r
        disc *= γ
        s_next = _sample_categorical(view(pomdp.mdp.transitions[a], :, s), rng)
        o_state = pomdp.signal_of === :next ? s_next : s
        o = _sample_categorical(view(pomdp.observation_kernels[a], :, o_state), rng)
        observations[t] = pomdp.observations[o]
        b_next, p_obs = belief_update(pomdp, b, a, o)
        b = p_obs > 0.0 ? b_next : Vector{Float64}(pomdp.mdp.transitions[a] * b)
        s = s_next
        states[t + 1] = pomdp.mdp.states[s]
        beliefs[t + 1] = copy(b)
    end
    return (;
        states, actions, observations, beliefs, rewards, discounted_return = disc_ret,
        total_return = tot_ret,
    )
end

"""
    AdaptiveValueDecomposition

Immutable four-way value decomposition of an [`EcologicalPOMDP`](@ref) at initial belief
`b0`, ordering management regimes from no learning to perfect observation:

    fixed_plan ≤ passive ≤ active ≤ active_upper ≤ fib_upper ≤ qmdp_upper ≤ perfect

Fields:
- `fixed_plan::Float64`: best open-loop plan ignoring all observations.
- `passive::Float64`: passive adaptive management (updates belief on observations, but picks
  the action optimal assuming no future observations).
- `active::Float64`: active adaptive management lower bound (dual control).
- `active_upper::Float64`: certified upper bound on active value (SARSOP sawtooth or exact).
- `fib_upper::Float64`, `qmdp_upper::Float64`: FIB and QMDP upper bounds (when discounted).
- `perfect::Float64`: fully observed MDP value `b0 ⋅ V*_MDP`.
- `value_of_learning::Float64`: `active - fixed_plan`.
- `value_of_probing::Float64`: `active - passive`.
- `evpi::Float64`: `perfect - fixed_plan`.
- `horizon::Union{Nothing,Int}`, `discount::Float64`.
- `active_policy::AlphaVectorPolicy{Float64}`, `open_loop_policy::AlphaVectorPolicy{Float64}`.
"""
struct AdaptiveValueDecomposition
    fixed_plan::Float64
    passive::Float64
    active::Float64
    active_upper::Float64
    fib_upper::Union{Nothing, Float64}
    qmdp_upper::Union{Nothing, Float64}
    perfect::Float64
    value_of_learning::Float64
    value_of_probing::Float64
    evpi::Float64
    horizon::Union{Nothing, Int}
    discount::Float64
    active_policy::AlphaVectorPolicy{Float64}
    open_loop_policy::AlphaVectorPolicy{Float64}
end

# Construct the uninformative (open-loop) copy of a POMDP: one trivial observation always emitted.
function _open_loop_pomdp(pomdp::EcologicalPOMDP{T}) where {T}
    ns = n_states(pomdp)
    O_triv = ones(T, 1, ns)
    return EcologicalPOMDP(pomdp.mdp, [:none], O_triv; signal_of = pomdp.signal_of)
end

# Exact deterministic finite-horizon open-loop α-vector dynamic programming when the pruned
# α-vector cardinality stays within `max_vectors`. Because open-loop POMDPs emit only a
# single trivial observation, each stage requires no observation cross-product.
function _solve_open_loop_finite_exact(
        ol_pomdp::EcologicalPOMDP, H::Int, b0_f::Vector{Float64};
        max_vectors::Int = 2048
    )
    ns = n_states(ol_pomdp)
    na = n_actions(ol_pomdp)
    R = Matrix{Float64}(ol_pomdp.mdp.rewards)
    γ = Float64(ol_pomdp.mdp.discount)
    Ts = Matrix{Float64}[Matrix{Float64}(T) for T in ol_pomdp.mdp.transitions]
    stages = Vector{Tuple{Matrix{Float64}, Vector{Int}}}(undef, H)
    Γ = zeros(Float64, 1, ns)
    acts = Int[1]
    for stage in 1:H
        m_prev = size(Γ, 1)
        na * m_prev <= max_vectors || return nothing
        Γ_cand = Matrix{Float64}(undef, na * m_prev, ns)
        acts_cand = Vector{Int}(undef, na * m_prev)
        row = 0
        for a in 1:na
            prop = Γ * Ts[a]
            for k in 1:m_prev
                row += 1
                acts_cand[row] = a
                @inbounds for s in 1:ns
                    Γ_cand[row, s] = R[a, s] + γ * prop[k, s]
                end
            end
        end
        Γ, acts = prune_alpha_vectors(Γ_cand, acts_cand)
        stages[stage] = (Γ, acts)
    end
    lb = Float64(alpha_value(Γ, b0_f))
    return AlphaVectorPolicy{Float64}(
        state_labels(ol_pomdp), action_labels(ol_pomdp), Γ, acts,
        :finite_horizon_exact, lb, lb, 0.0, nothing, stages, H, true
    )
end

# Exact memoised evaluation of a fixed-action belief policy over a finite horizon H.
function _eval_policy_finite!(
        memo::Dict{Tuple{Int, Vector{Float64}}, Float64},
        R::Matrix{Float64}, kernels, γ::Float64,
        pol::AlphaVectorPolicy{Float64}, n::Int, b::Vector{Float64}
    )
    n == 0 && return 0.0
    key = (n, round.(b; sigdigits = 10))
    found = get(memo, key, nothing)
    found === nothing || return found
    rem = pol.stage_vectors === nothing ? nothing : min(n, length(pol.stage_vectors))
    a = _alpha_best_action_index(pol, b; remaining = rem)
    v = dot(view(R, a, :), b)
    if n > 1
        for K in kernels[a]
            b_next, p = _fast_belief_update(K, b)
            p <= 1.0e-14 && continue
            v += γ * p * _eval_policy_finite!(memo, R, kernels, γ, pol, n - 1, b_next)
        end
    end
    memo[key] = v
    return v
end

# Budgeted deterministic evaluation for long horizons H > 15: evaluates the exact belief
# recursion deterministically whenever the reachable memo stays within `max_nodes`, and
# returns `nothing` if the observation tree exceeds the budget.
function _eval_policy_finite_budgeted!(
        memo::Dict{Tuple{Int, Vector{Float64}}, Float64},
        R::Matrix{Float64}, kernels, γ::Float64,
        pol::AlphaVectorPolicy{Float64}, n::Int, b::Vector{Float64},
        max_nodes::Int
    )::Union{Nothing, Float64}
    n == 0 && return 0.0
    key = (n, round.(b; sigdigits = 10))
    found = get(memo, key, nothing)
    found === nothing || return found
    length(memo) >= max_nodes && return nothing
    rem = pol.stage_vectors === nothing ? nothing : min(n, length(pol.stage_vectors))
    a = _alpha_best_action_index(pol, b; remaining = rem)
    v = dot(view(R, a, :), b)
    if n > 1
        for K in kernels[a]
            b_next, p = _fast_belief_update(K, b)
            p <= 1.0e-14 && continue
            sub = _eval_policy_finite_budgeted!(
                memo, R, kernels, γ, pol, n - 1, b_next, max_nodes
            )
            sub === nothing && return nothing
            v += γ * p * sub
        end
    end
    memo[key] = v
    return v
end

# Infinite-horizon evaluation of a passive α-vector policy π_OL using Bellman policy iteration
# on a reachable belief set B (with α-vector backup locked to action π_OL(b) at each b ∈ B,
# initialized at Γ_OL so V_passive(b) >= V_OL(b) monotonically by Jensen's inequality!).
function _eval_passive_infinite(
        pomdp::EcologicalPOMDP, ol_pol::AlphaVectorPolicy{Float64},
        b0::Vector{Float64}, tol::Float64, rng::AbstractRNG
    )
    R = Matrix{Float64}(pomdp.mdp.rewards)
    γ = Float64(pomdp.mdp.discount)
    kernels = _ao_kernels_float(pomdp)
    ns = n_states(pomdp)
    B = _seed_beliefs(ns, b0)
    _expand_beliefs_ssea!(B, kernels, max(64, 4 * ns), rng)
    # Determine the passive action at each belief b ∈ B
    passive_acts = Int[_alpha_best_action_index(ol_pol, b) for b in B]
    Γ = copy(ol_pol.vectors)
    acts = copy(ol_pol.vector_actions)
    for _ in 1:250
        prods = _precompute_ao_products(Γ, kernels)
        nb = length(B)
        Γ_new = Matrix{Float64}(undef, nb, ns)
        no = length(kernels[1])
        for (j, b) in enumerate(B)
            a = passive_acts[j]
            vec = Float64[R[a, s] for s in 1:ns]
            for o in 1:no
                G = prods[a][o]
                bi = argmax(G * b)
                @inbounds for s in 1:ns
                    vec[s] += γ * G[bi, s]
                end
            end
            Γ_new[j, :] = vec
        end
        old_v = alpha_value(Γ, b0)
        Γ, acts = prune_alpha_vectors(vcat(Γ, Γ_new), vcat(acts, passive_acts))
        new_v = alpha_value(Γ, b0)
        abs(new_v - old_v) <= tol * 0.1 && break
    end
    return alpha_value(Γ, b0), Γ, acts
end

"""
    adaptive_value_decomposition(pomdp::EcologicalPOMDP, b0::AbstractVector{<:Real};
                                 horizon = pomdp.mdp.horizon, tol = 1e-3,
                                 solver = :sarsop, n_beliefs = 64,
                                 rng = Xoshiro(1)) -> AdaptiveValueDecomposition

Decompose the value of managing `pomdp` from initial belief `b0` into four regimes:
`fixed_plan ≤ passive ≤ active ≤ active_upper ≤ perfect`, together with `value_of_learning`,
`value_of_probing`, and `evpi`.

- For finite horizons (`horizon::Integer`), computes exact values for 2-state problems and
  certified PBVI lower/upper bounds for larger state spaces.
- For infinite horizons (`horizon === nothing`, `discount < 1`), solves the open-loop
  (no-observation) problem for `fixed_plan`, evaluates the open-loop policy under passive
  Bayesian belief updating for `passive`, and solves the active POMDP with `solver`
  (`:sarsop`, `:pbvi`, or `:perseus`) together with FIB and QMDP upper bounds.
"""
function adaptive_value_decomposition(
        pomdp::EcologicalPOMDP, b0::AbstractVector{<:Real};
        horizon::Union{Nothing, Integer} = pomdp.mdp.horizon,
        tol::Real = 1.0e-3, solver::Symbol = :sarsop,
        n_beliefs::Integer = 64, rng::AbstractRNG = Xoshiro(1)
    )
    ns = n_states(pomdp)
    _check_probability_vector(b0, ns, "b0", POMDPDomainError)
    b0_f = Float64[Float64(x) for x in b0]
    γ = Float64(pomdp.mdp.discount)
    ol_pomdp = _open_loop_pomdp(pomdp)

    if horizon !== nothing
        H = Int(horizon)
        mdp_fh = finite_horizon_mdp(pomdp.mdp; horizon = H)
        perfect = dot(b0_f, Float64.(view(mdp_fh.values, 1, :)))
        ol_exact = _solve_open_loop_finite_exact(ol_pomdp, H, b0_f)
        ol_pol = ol_exact === nothing ?
            solve_pbvi(
                ol_pomdp; b0 = b0_f, horizon = H, n_beliefs = n_beliefs,
                exact_2d = true,
                rng
            ) : ol_exact
        fixed_plan = Float64(alpha_value(ol_pol, b0_f; remaining = H))
        act_pol = solve_pbvi(
            pomdp; b0 = b0_f, horizon = H, n_beliefs = n_beliefs, exact_2d = true,
            rng
        )
        active = Float64(alpha_value(act_pol, b0_f; remaining = H))
        active_upper = act_pol.upper_bound === nothing ? perfect : act_pol.upper_bound
        R = Matrix{Float64}(pomdp.mdp.rewards)
        kernels = _ao_kernels_float(pomdp)
        passive = if H <= 15
            memo = Dict{Tuple{Int, Vector{Float64}}, Float64}()
            _eval_policy_finite!(memo, R, kernels, γ, ol_pol, H, b0_f)
        else
            memo = Dict{Tuple{Int, Vector{Float64}}, Float64}()
            exact_p = _eval_policy_finite_budgeted!(
                memo, R, kernels, γ, ol_pol, H, b0_f, 50_000
            )
            if exact_p !== nothing
                exact_p
            else
                # Monte Carlo expectation under passive policy clamped within [fixed_plan, active]
                n_mc = 400
                acc = 0.0
                for _ in 1:n_mc
                    sim = simulate_pomdp(pomdp, ol_pol, b0_f; horizon = H, rng)
                    acc += sim.discounted_return
                end
                clamp(acc / n_mc, fixed_plan, active)
            end
        end
        active = max(active, passive)
        return AdaptiveValueDecomposition(
            fixed_plan, passive, active,
            max(active, active_upper), nothing, nothing,
            perfect, active - fixed_plan, active - passive,
            perfect - fixed_plan, H, γ, act_pol, ol_pol
        )
    end

    γ < 1.0 ||
        throw(POMDPDomainError("infinite-horizon adaptive_value_decomposition requires discount < 1"))
    mdp_pol = value_iteration(pomdp.mdp; tol = min(Float64(tol) * 1.0e-4, 1.0e-10))
    perfect = dot(b0_f, Float64.(mdp_pol.values))
    qmdp = solve_qmdp(pomdp; b0 = b0_f)
    fib = solve_fib(pomdp; b0 = b0_f)
    ol_pol = solve_sarsop(ol_pomdp, b0_f; tol = min(Float64(tol), 1.0e-4), max_iter = 300, rng)
    fixed_plan = Float64(alpha_value(ol_pol, b0_f))
    passive_val, passive_Γ, passive_acts = _eval_passive_infinite(
        pomdp, ol_pol, b0_f,
        Float64(tol), rng
    )
    passive = max(fixed_plan, passive_val)

    act_pol = if solver === :sarsop
        solve_sarsop(pomdp, b0_f; tol = Float64(tol), rng)
    elseif solver === :pbvi
        solve_pbvi(pomdp; b0 = b0_f, n_beliefs = n_beliefs, tol = Float64(tol), rng)
    elseif solver === :perseus
        solve_perseus(pomdp; b0 = b0_f, n_beliefs = n_beliefs, tol = Float64(tol), rng)
    else
        throw(ArgumentError("solver must be :sarsop, :pbvi, or :perseus, got :$solver"))
    end
    # Ensure active α-vector set dominates passive α-vectors (valid lower bound union)
    merged_Γ, merged_acts = prune_alpha_vectors(
        vcat(act_pol.vectors, passive_Γ),
        vcat(act_pol.vector_actions, passive_acts)
    )
    active = max(passive, alpha_value(merged_Γ, b0_f))
    fib_ub_raw = fib.upper_bound
    fib_ub = fib_ub_raw === nothing ? Float64(alpha_value(fib, b0_f)) : Float64(fib_ub_raw)
    qmdp_ub_raw = qmdp.upper_bound
    qmdp_ub = qmdp_ub_raw === nothing ? Float64(alpha_value(qmdp, b0_f)) :
        Float64(qmdp_ub_raw)
    act_ub = act_pol.upper_bound
    ub = act_ub === nothing ? fib_ub : min(Float64(act_ub), fib_ub)
    ub = max(active, ub)
    merged_pol = AlphaVectorPolicy{Float64}(
        copy(act_pol.states), copy(act_pol.actions),
        merged_Γ, merged_acts, act_pol.method, active,
        ub,
        max(0.0, ub - active), act_pol.belief_points,
        nothing, act_pol.iterations, act_pol.converged
    )
    return AdaptiveValueDecomposition(
        fixed_plan, passive, active, ub,
        fib_ub, qmdp_ub,
        perfect, active - fixed_plan, active - passive,
        perfect - fixed_plan, nothing, γ, merged_pol, ol_pol
    )
end

# ------------------------------------------------------------------------------
# Dual-Control Multi-Model Ecological Adaptive Management
# (Williams 2011; Nichols et al. 2007; Chadès et al. 2012)
# ------------------------------------------------------------------------------

"""
    AdaptiveModelPOMDP(model_names, models; observation_kernels = nothing,
                       observations = nothing, signal_of = :next)
    AdaptiveModelPOMDP(named_models; ...)

Construct a dual-control ecological adaptive management POMDP over competing structural
models `M_1, …, M_K` (Williams 2011; Nichols et al. 2007; Chadès et al. 2012).

Automatically lifts `K` competing [`EcologicalMDP`](@ref)s sharing physical states `X` and
actions `A` into a joint [`EcologicalPOMDP`](@ref) over `X × M` (where the hidden model
hypothesis `m ∈ M` is stationary and physical state `x` evolves under `T^{(m)}_a`).

- By default (`observation_kernels === nothing`), the physical state `x′` is observed
  perfectly after each transition (`O[a][o, (x′, m)] = 1` iff `o == x′`, `signal_of = :next`),
  so Bayes' rule updates the posterior model weights directly from the observed ecological
  transition likelihood `P(x′ | x, a, m)`.
- Optionally supply `observation_kernels` (shared across models or per-model) to handle
  simultaneous structural uncertainty and partial observability of the physical state.
"""
struct AdaptiveModelPOMDP{T <: Real}
    model_names::Vector{Symbol}
    models::Vector{EcologicalMDP{T}}
    physical_states::Vector{Symbol}
    actions::Vector{Symbol}
    pomdp::EcologicalPOMDP{T}
end

function AdaptiveModelPOMDP(
        model_names::AbstractVector,
        models::AbstractVector{<:EcologicalMDP};
        observation_kernels = nothing,
        observations::Union{Nothing, AbstractVector} = nothing,
        signal_of::Symbol = :next
    )
    mnames = _check_unique_labels(model_names, "model_names", POMDPDomainError)
    length(mnames) == length(models) ||
        throw(POMDPDomainError("number of model_names ($(length(mnames))) != number of models ($(length(models)))"))
    length(models) >= 2 ||
        throw(POMDPDomainError("AdaptiveModelPOMDP requires at least 2 competing models, got $(length(models))"))
    ref = first(models)
    nx, na = n_states(ref), n_actions(ref)
    for (k, m) in enumerate(models)
        m.states == ref.states ||
            throw(POMDPDomainError("model :$(mnames[k]) has states $(m.states), expected $(ref.states)"))
        m.actions == ref.actions ||
            throw(POMDPDomainError("model :$(mnames[k]) has actions $(m.actions), expected $(ref.actions)"))
        m.discount == ref.discount ||
            throw(POMDPDomainError("model :$(mnames[k]) has discount $(m.discount), expected $(ref.discount)"))
    end
    nm = length(models)
    T = float(promote_type((typeof(m.discount) for m in models)...))
    # Joint state order: index (m - 1) * nx + x
    joint_states = Symbol[Symbol(ref.states[x], "_", mnames[m]) for m in 1:nm for x in 1:nx]
    ns_joint = nx * nm
    joint_T = Vector{Matrix{T}}(undef, na)
    for a in 1:na
        M = zeros(T, ns_joint, ns_joint)
        for m in 1:nm
            off = (m - 1) * nx
            Tm = models[m].transitions[a]
            for x in 1:nx, x2 in 1:nx
                M[off + x2, off + x] = T(Tm[x2, x])
            end
        end
        joint_T[a] = M
    end
    joint_R = Matrix{T}(undef, na, ns_joint)
    for m in 1:nm
        off = (m - 1) * nx
        Rm = models[m].rewards
        for x in 1:nx, a in 1:na
            joint_R[a, off + x] = T(Rm[a, x])
        end
    end
    obs_labels, joint_O = if observation_kernels === nothing
        ol = copy(ref.states)
        O_id = zeros(T, nx, ns_joint)
        for m in 1:nm, x in 1:nx
            O_id[x, (m - 1) * nx + x] = one(T)
        end
        ol, Matrix{T}[copy(O_id) for _ in 1:na]
    else
        observations === nothing &&
            throw(POMDPDomainError("observations must be provided when observation_kernels is specified"))
        ol = _check_unique_labels(observations, "observations", POMDPDomainError)
        no = length(ol)
        raw_O = _resolve_observation_matrices(ref.actions, nx, no, observation_kernels)
        jO = Vector{Matrix{T}}(undef, na)
        for a in 1:na
            Oa = raw_O[a]
            size(Oa) == (no, nx) ||
                throw(POMDPDomainError("observation matrix for :$(ref.actions[a]) must be $no × $nx"))
            O_rep = Matrix{T}(undef, no, ns_joint)
            for m in 1:nm
                off = (m - 1) * nx
                for x in 1:nx, o in 1:no
                    O_rep[o, off + x] = T(Oa[o, x])
                end
            end
            jO[a] = O_rep
        end
        ol, jO
    end
    models_t = EcologicalMDP{T}[
        EcologicalMDP{T}(
            copy(m.states), copy(m.actions),
            Matrix{T}[
                Matrix{T}(Tm)
                    for Tm in m.transitions
            ],
            Matrix{T}(m.rewards), T(m.discount),
            m.horizon, m.baseline
        ) for m in models
    ]
    pomdp = EcologicalPOMDP(
        joint_states, copy(ref.actions), obs_labels, joint_T, joint_O,
        joint_R; discount = T(ref.discount), horizon = ref.horizon,
        baseline = ref.baseline, signal_of
    )
    return AdaptiveModelPOMDP{T}(
        mnames, models_t, copy(ref.states), copy(ref.actions),
        pomdp
    )
end

function AdaptiveModelPOMDP(
        named_models::Union{
            NamedTuple, AbstractDict,
            AbstractVector{<:Pair},
        }; kwargs...
    )
    mnames = Symbol[Symbol(k) for (k, _) in _named_pairs(named_models)]
    ms = EcologicalMDP[v for (_, v) in _named_pairs(named_models)]
    return AdaptiveModelPOMDP(mnames, ms; kwargs...)
end

n_states(am::AdaptiveModelPOMDP) = n_states(am.pomdp)
n_actions(am::AdaptiveModelPOMDP) = n_actions(am.pomdp)
state_labels(am::AdaptiveModelPOMDP) = state_labels(am.pomdp)
action_labels(am::AdaptiveModelPOMDP) = action_labels(am.pomdp)

"""
    joint_belief(am::AdaptiveModelPOMDP, physical_state, model_weights) -> Vector{Float64}

Construct the joint belief vector over `X × M` from a physical state (index, `Symbol`, or
distribution over physical states) and a probability vector `model_weights` over models.
"""
function joint_belief(
        am::AdaptiveModelPOMDP, physical_state,
        model_weights::AbstractVector{<:Real}
    )
    nx = length(am.physical_states)
    nm = length(am.models)
    _check_probability_vector(model_weights, nm, "model_weights", POMDPDomainError)
    px = if physical_state isa Union{Integer, Symbol}
        xi = _resolve_index(
            am.physical_states, physical_state, "physical state",
            POMDPDomainError
        )
        v = zeros(Float64, nx)
        v[xi] = 1.0
        v
    else
        _check_probability_vector(physical_state, nx, "physical_state", POMDPDomainError)
        Float64[Float64(v) for v in physical_state]
    end
    b = Vector{Float64}(undef, nx * nm)
    for m in 1:nm
        wm = Float64(model_weights[m])
        off = (m - 1) * nx
        for x in 1:nx
            b[off + x] = px[x] * wm
        end
    end
    return b
end

"""
    belief_over_models(am::AdaptiveModelPOMDP, b::AbstractVector{<:Real}) -> Vector{Float64}

Marginalise a joint belief `b` over `X × M` to obtain the posterior probability distribution
over competing ecological models `M`.
"""
function belief_over_models(am::AdaptiveModelPOMDP, b::AbstractVector{<:Real})
    nx = length(am.physical_states)
    nm = length(am.models)
    length(b) == nx * nm ||
        throw(POMDPDomainError("joint belief length $(length(b)) != $(nx * nm)"))
    w = Vector{Float64}(undef, nm)
    for m in 1:nm
        off = (m - 1) * nx
        acc = 0.0
        for x in 1:nx
            acc += Float64(b[off + x])
        end
        w[m] = acc
    end
    s = sum(w)
    return s > 0.0 ? w ./ s : w
end

"""
    belief_over_physical_states(am::AdaptiveModelPOMDP, b::AbstractVector{<:Real}) -> Vector{Float64}

Marginalise a joint belief `b` over `X × M` to obtain the probability distribution over
physical ecological states `X`.
"""
function belief_over_physical_states(am::AdaptiveModelPOMDP, b::AbstractVector{<:Real})
    nx = length(am.physical_states)
    nm = length(am.models)
    length(b) == nx * nm ||
        throw(POMDPDomainError("joint belief length $(length(b)) != $(nx * nm)"))
    px = zeros(Float64, nx)
    for m in 1:nm
        off = (m - 1) * nx
        for x in 1:nx
            px[x] += Float64(b[off + x])
        end
    end
    s = sum(px)
    return s > 0.0 ? px ./ s : px
end

"""
    PassiveAdaptivePolicy

Williams (2011) / Nichols et al. (2007) passive adaptive management controller for an
[`AdaptiveModelPOMDP`](@ref).

Given a current joint belief `b` over `X × M`, extracts model weights `w = belief_over_models(am, b)`,
solves the model-averaged MDP `(∑ w_m T^{(m)}, ∑ w_m R^{(m)})` treating `w` as fixed for the
future, and returns the action optimal at the current physical state (or expected Q-optimal
action under uncertain physical state). Callable directly as `pol(b, t)` and accepted by
[`simulate_pomdp`](@ref).
"""
struct PassiveAdaptivePolicy{T <: Real}
    am::AdaptiveModelPOMDP{T}
    tol::Float64
    max_iter::Int
    model_policies::Vector{MDPPolicy{Float64}}
end

function _averaged_mdp(am::AdaptiveModelPOMDP{T}, w::Vector{Float64}) where {T}
    nx, na = length(am.physical_states), length(am.actions)
    nm = length(am.models)
    Ts = [zeros(Float64, nx, nx) for _ in 1:na]
    R = zeros(Float64, na, nx)
    for m in 1:nm
        wm = w[m]
        wm <= 0.0 && continue
        Rm = am.models[m].rewards
        R .+= wm .* Rm
        for a in 1:na
            Ts[a] .+= wm .* am.models[m].transitions[a]
        end
    end
    return EcologicalMDP(
        am.physical_states, am.actions, Ts, R;
        discount = Float64(am.models[1].discount),
        horizon = am.models[1].horizon, baseline = am.models[1].baseline
    )
end

function (pol::PassiveAdaptivePolicy)(b::AbstractVector{<:Real}, t::Integer = 1)
    w = belief_over_models(pol.am, b)
    px = belief_over_physical_states(pol.am, b)
    avg_mdp = _averaged_mdp(pol.am, w)
    sol = value_iteration(avg_mdp; tol = pol.tol, max_iter = pol.max_iter)
    scores = sol.q_values * px
    return pol.am.actions[argmax(scores)]
end

"""
    passive_adaptive_policy(am::AdaptiveModelPOMDP; tol = 1e-8,
                            max_iter = 5_000) -> PassiveAdaptivePolicy

Build the Williams (2011) passive adaptive management controller for `am`. The returned
object is callable as `policy(b, t) -> Symbol` and plugs directly into
[`simulate_pomdp`](@ref).
"""
function passive_adaptive_policy(
        am::AdaptiveModelPOMDP{T}; tol::Real = 1.0e-8,
        max_iter::Integer = 5_000
    ) where {T}
    mpols = MDPPolicy{Float64}[value_iteration(m; tol, max_iter) for m in am.models]
    return PassiveAdaptivePolicy{T}(am, Float64(tol), Int(max_iter), mpols)
end

"""
    active_adaptive_policy(am::AdaptiveModelPOMDP; b0 = nothing, solver = :pbvi,
                           n_beliefs = 96, tol = 1e-3, max_iter = 250,
                           rng = Xoshiro(1)) -> AlphaVectorPolicy

Compute an active (dual-control) adaptive policy for `am` by solving its lifted joint POMDP
over `X × M` with `solver` (`:pbvi`, `:perseus`, or `:sarsop`).
"""
function active_adaptive_policy(
        am::AdaptiveModelPOMDP;
        b0::Union{Nothing, AbstractVector{<:Real}} = nothing,
        solver::Symbol = :pbvi, n_beliefs::Integer = 96, tol::Real = 1.0e-3,
        max_iter::Integer = 250, rng::AbstractRNG = Xoshiro(1)
    )
    if solver === :pbvi
        return solve_pbvi(am.pomdp; b0, n_beliefs, max_iter, tol, rng)
    elseif solver === :perseus
        return solve_perseus(am.pomdp; b0, n_beliefs, max_iter, tol, rng)
    elseif solver === :sarsop
        b0 === nothing &&
            throw(ArgumentError("solver = :sarsop requires an initial joint belief `b0`"))
        return solve_sarsop(am.pomdp, b0; tol, max_iter, rng)
    else
        throw(ArgumentError("solver must be :pbvi, :perseus, or :sarsop, got :$solver"))
    end
end

function _eval_policy_vec(mdp::EcologicalMDP, pol_vec::AbstractVector{Int})
    ns = n_states(mdp)
    P = zeros(Float64, ns, ns)
    r = zeros(Float64, ns)
    @inbounds for s in 1:ns
        a = pol_vec[s]
        r[s] = Float64(mdp.rewards[a, s])
        T_a = mdp.transitions[a]
        for sp in 1:ns
            P[sp, s] = Float64(T_a[sp, s])
        end
    end
    A = Matrix{Float64}(I, ns, ns) .- Float64(mdp.discount) .* transpose(P)
    return A \ r
end

function _mixture_policy_value(
        am::AdaptiveModelPOMDP, px::Vector{Float64}, w::Vector{Float64},
        pol_vec::AbstractVector{Int}
    )
    nm = length(am.models)
    vals = Vector{Float64}(undef, nm)
    total = 0.0
    @inbounds for m in 1:nm
        vm = dot(px, _eval_policy_vec(am.models[m], pol_vec))
        vals[m] = vm
        total += w[m] * vm
    end
    return total, vals
end

"""
    evpi_structural_uncertainty(am::AdaptiveModelPOMDP, physical_state,
                                model_weights; tol = 1e-10,
                                max_enumerate = 4096) -> NamedTuple

Compute the Expected Value of Perfect Information (EVPI) of resolving structural model
uncertainty in `am` at `physical_state` (index, `Symbol`, or distribution) under prior
`model_weights`:

- `perfect_value`: `∑_m w_m V^{(m)*}(x_0)`, expected value when the true model is known.
- `no_learning_value`: `max_π ∑_m w_m V^{(m), π}(x_0)`, expected value of the optimal
  stationary deterministic policy `π` applied across the prior model mixture without
  learning. When `n_actions^n_states ≤ max_enumerate` this maximum is found by exact
  enumeration over all stationary deterministic policies; for larger MDPs it is found by
  multi-start policy coordinate ascent seeded from the model-averaged and per-model optimal
  policies.
- `evpi = perfect_value - no_learning_value ≥ 0`.
- `model_values`: vector of optimal values `[V^{(m)*}(x_0)]` per model.
- `fixed_policy_values`: vector `[V^{(m), π*}(x_0)]` per model.
- `fixed_policy`: the optimal no-learning stationary [`MDPPolicy`](@ref).
"""
function evpi_structural_uncertainty(
        am::AdaptiveModelPOMDP, physical_state,
        model_weights::AbstractVector{<:Real};
        tol::Real = 1.0e-10, max_enumerate::Int = 4096
    )
    nx = length(am.physical_states)
    na = length(am.actions)
    nm = length(am.models)
    _check_probability_vector(model_weights, nm, "model_weights", POMDPDomainError)
    w = Float64[Float64(v) for v in model_weights]
    px = if physical_state isa Union{Integer, Symbol}
        xi = _resolve_index(
            am.physical_states, physical_state, "physical state",
            POMDPDomainError
        )
        v = zeros(Float64, nx)
        v[xi] = 1.0
        v
    else
        _check_probability_vector(physical_state, nx, "physical_state", POMDPDomainError)
        Float64[Float64(v) for v in physical_state]
    end
    model_pols = [value_iteration(m; tol) for m in am.models]
    model_values = Float64[dot(px, Float64.(p.values)) for p in model_pols]
    perfect_value = dot(w, model_values)

    avg_mdp = _averaged_mdp(am, w)
    avg_policy = value_iteration(avg_mdp; tol)

    # Optimize the true prior-mixture objective ∑_m w_m V^(m),π(x0) over stationary policies.
    n_policies_f = Float64(na)^nx
    best_pol = copy(avg_policy.policy)
    best_val, best_mvals = _mixture_policy_value(am, px, w, best_pol)

    if n_policies_f <= max_enumerate
        n_policies = Int(round(n_policies_f))
        cand = Vector{Int}(undef, nx)
        for idx in 0:(n_policies - 1)
            rem = idx
            @inbounds for s in 1:nx
                cand[s] = (rem % na) + 1
                rem ÷= na
            end
            val, mvals = _mixture_policy_value(am, px, w, cand)
            if val > best_val + 1.0e-12
                best_val = val
                best_mvals = mvals
                copyto!(best_pol, cand)
            end
        end
    else
        # Multi-start coordinate ascent seeded from model-averaged and per-model optimal policies
        seeds = Vector{Vector{Int}}()
        push!(seeds, copy(avg_policy.policy))
        for mp in model_pols
            push!(seeds, copy(mp.policy))
        end
        for seed_pol in seeds
            cur = copy(seed_pol)
            cur_val, cur_mvals = _mixture_policy_value(am, px, w, cur)
            improved = true
            while improved
                improved = false
                for s in 1:nx
                    orig_a = cur[s]
                    best_a = orig_a
                    for a in 1:na
                        a == orig_a && continue
                        cur[s] = a
                        val, mvals = _mixture_policy_value(am, px, w, cur)
                        if val > cur_val + 1.0e-12
                            cur_val = val
                            cur_mvals = mvals
                            best_a = a
                            improved = true
                        end
                    end
                    cur[s] = best_a
                end
            end
            if cur_val > best_val + 1.0e-12
                best_val = cur_val
                best_mvals = cur_mvals
                copyto!(best_pol, cur)
            end
        end
    end

    # Construct an MDPPolicy representing the optimal stationary no-learning policy
    mix_values = zeros(Float64, nx)
    for m in 1:nm
        mix_values .+= w[m] .* _eval_policy_vec(am.models[m], best_pol)
    end
    fixed_policy = MDPPolicy{Float64}(
        copy(am.physical_states),
        copy(am.actions),
        best_pol,
        nothing,
        mix_values,
        copy(avg_policy.q_values),
        n_policies_f <= max_enumerate ? :mixture_exact : :mixture_coordinate_ascent,
        1,
        0.0,
        true,
        false,
    )
    fixed_policy_values = best_mvals
    no_learning_value = best_val
    evpi_val = max(0.0, perfect_value - no_learning_value)
    return (;
        evpi = evpi_val, perfect_value, no_learning_value, model_values,
        fixed_policy_values, model_names = copy(am.model_names), model_weights = w,
        fixed_policy,
    )
end
