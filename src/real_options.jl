# Conservation Real Options & Optimal Stopping (Dixit & Pindyck 1994; Regan et al. 2006;
# McDonald-Madden et al. 2010): finite Markov/binomial-lattice and continuous-state Bellman
# optimal stopping for irreversible conservation investments.

"""
    OptimalStoppingProblem

Irreversible optimal-stopping problem (conservation real options):

    V*(s) = max( stop_payoff(s),  continue_payoff(s) + γ E[V*(s′) | s] )

Construct via either:
- **Discrete Markov / lattice form:**
  `OptimalStoppingProblem(states, transition, stop_payoff, continue_payoff; discount = 0.95, horizon = nothing, state_values = nothing)`
  where `transition[s′, s] = P(s′ | s)` is column-stochastic.
- **Continuous 1D state form:**
  `OptimalStoppingProblem(; state_bounds, transition, noise_dist, stop_payoff, continue_payoff = x -> 0.0, discount = 0.95, horizon = nothing)`
  where `transition(x, ε) -> x_next`.

See also [`geometric_binomial_stopping`](@ref), [`solve_optimal_stopping`](@ref), and
[`option_value_of_waiting`](@ref).
"""
struct OptimalStoppingProblem{M,T,N,SP,CP}
    mode::M # Val{:discrete} or Val{:continuous}
    states::Union{Nothing,Vector{Symbol}}
    state_values::Union{Nothing,Vector{Float64}}
    state_bounds::Union{Nothing,Tuple{Float64,Float64}}
    transition::T
    noise_dist::N
    stop_payoff::SP
    continue_payoff::CP
    discount::Float64
    horizon::Union{Nothing,Int}
end

function OptimalStoppingProblem(states::AbstractVector,
                                transition::AbstractMatrix{<:Real},
                                stop_payoff::AbstractVector{<:Real},
                                continue_payoff::AbstractVector{<:Real}=zeros(Float64,
                                                                              length(states));
                                discount::Real=0.95,
                                horizon::Union{Nothing,Integer}=nothing,
                                state_values::Union{Nothing,AbstractVector{<:Real}}=nothing)
    st = _check_unique_labels(states, "states", MDPDomainError)
    ns = length(st)
    size(transition) == (ns, ns) ||
        throw(MDPDomainError("transition must be $ns × $ns, got $(size(transition))"))
    _check_stochastic_columns(transition, "stopping transition matrix", MDPDomainError)
    length(stop_payoff) == ns ||
        throw(MDPDomainError("stop_payoff length $(length(stop_payoff)) != $ns"))
    length(continue_payoff) == ns ||
        throw(MDPDomainError("continue_payoff length $(length(continue_payoff)) != $ns"))
    all(isfinite, stop_payoff) ||
        throw(MDPDomainError("stop_payoff has non-finite entries"))
    all(isfinite, continue_payoff) ||
        throw(MDPDomainError("continue_payoff has non-finite entries"))
    (isfinite(discount) && 0.0 <= discount <= 1.0) ||
        throw(MDPDomainError("discount must lie in [0, 1], got $discount"))
    h = if horizon === nothing
        discount < 1.0 ||
            throw(MDPDomainError("infinite-horizon OptimalStoppingProblem requires discount < 1"))
        nothing
    else
        horizon >= 1 || throw(ArgumentError("horizon must be at least 1, got $horizon"))
        Int(horizon)
    end
    sv = if state_values === nothing
        nothing
    else
        length(state_values) == ns ||
            throw(ArgumentError("state_values length $(length(state_values)) != $ns"))
        Float64.(state_values)
    end
    return OptimalStoppingProblem(Val(:discrete), st, sv, nothing,
                                  Matrix{Float64}(transition),
                                  nothing, Float64.(stop_payoff), Float64.(continue_payoff),
                                  Float64(discount), h)
end

function OptimalStoppingProblem(; state_bounds::Tuple{Real,Real}, transition, noise_dist,
                                stop_payoff, continue_payoff=x -> 0.0, discount::Real=0.95,
                                horizon::Union{Nothing,Integer}=nothing)
    lo, hi = Float64(state_bounds[1]), Float64(state_bounds[2])
    (isfinite(lo) && isfinite(hi) && lo < hi) ||
        throw(ArgumentError("state_bounds must satisfy lo < hi and be finite"))
    (isfinite(discount) && 0.0 <= discount <= 1.0) ||
        throw(ArgumentError("discount must lie in [0, 1], got $discount"))
    h = if horizon === nothing
        discount < 1.0 ||
            throw(ArgumentError("infinite-horizon OptimalStoppingProblem requires discount < 1"))
        nothing
    else
        horizon >= 1 || throw(ArgumentError("horizon must be at least 1, got $horizon"))
        Int(horizon)
    end
    return OptimalStoppingProblem(Val(:continuous), nothing, nothing, (lo, hi), transition,
                                  noise_dist, stop_payoff, continue_payoff,
                                  Float64(discount),
                                  h)
end

"""
    geometric_binomial_stopping(; x0, drift, volatility, dt = 1.0, horizon,
                                  stop_payoff, continue_payoff = x -> 0.0,
                                  discount = 0.95) -> NamedTuple

Exact Cox–Ross–Rubinstein binomial-lattice real-options optimal stopping solver for a
geometric Brownian motion conservation state `X_{t+1} = X_t exp((μ - σ²/2) dt ± σ √dt)` over
`horizon` steps.

Returns `(; total_value, immediate_npv, continue_value, option_value, action,
terminal_states, lattice_values, stop_region)` where `total_value = immediate_npv + option_value`
and `option_value ≥ 0` is the exact real-option value of waiting at `x0`.
"""
function geometric_binomial_stopping(; x0::Real, drift::Real, volatility::Real,
                                     dt::Real=1.0,
                                     horizon::Integer, stop_payoff,
                                     continue_payoff=x -> 0.0, discount::Real=0.95)
    x0 > 0 || throw(ArgumentError("x0 must be positive, got $x0"))
    volatility >= 0 ||
        throw(ArgumentError("volatility must be nonnegative, got $volatility"))
    dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
    horizon >= 1 || throw(ArgumentError("horizon must be at least 1, got $horizon"))
    (isfinite(discount) && 0.0 < discount <= 1.0) ||
        throw(ArgumentError("discount must lie in (0, 1], got $discount"))
    H = Int(horizon)
    σ = Float64(volatility)
    μ = Float64(drift)
    Δ = Float64(dt)
    γ = Float64(discount)
    u = σ == 0.0 ? exp(μ * Δ) : exp(σ * sqrt(Δ))
    d = σ == 0.0 ? exp(μ * Δ) : exp(-σ * sqrt(Δ))
    p = if σ == 0.0
        1.0
    else
        clamp((exp(μ * Δ) - d) / (u - d), 0.0, 1.0)
    end
    q = 1.0 - p
    # Backward induction on recombining lattice: at step t ∈ 0:H, node j ∈ 0:t has state x0 * u^j * d^(t-j)
    V = Float64[max(0.0, Float64(stop_payoff(Float64(x0) * u^j * d^(H - j)))) for j in 0:H]
    terminal_states = Float64[Float64(x0) * u^j * d^(H - j) for j in 0:H]
    lattice_values = Vector{Vector{Float64}}(undef, H + 1)
    stop_region = Vector{BitVector}(undef, H + 1)
    lattice_values[H + 1] = copy(V)
    stop_region[H + 1] = BitVector([Float64(stop_payoff(x)) >= 0.0 for x in terminal_states])
    cont0 = 0.0
    for t in (H - 1):-1:0
        V_prev = Vector{Float64}(undef, t + 1)
        sr = BitVector(undef, t + 1)
        for j in 0:t
            x = Float64(x0) * u^j * d^(t - j)
            sp = Float64(stop_payoff(x))
            cv = Float64(continue_payoff(x)) + γ * (p * V[j + 2] + q * V[j + 1])
            if t == 0
                cont0 = cv
            end
            if sp >= cv
                V_prev[j + 1] = sp
                sr[j + 1] = true
            else
                V_prev[j + 1] = cv
                sr[j + 1] = false
            end
        end
        V = V_prev
        lattice_values[t + 1] = copy(V)
        stop_region[t + 1] = sr
    end
    imm = Float64(stop_payoff(Float64(x0)))
    tot = V[1]
    opt = max(0.0, tot - imm)
    act = imm >= cont0 ? :act_now : :wait
    return (; total_value=tot, immediate_npv=imm, continue_value=cont0, option_value=opt,
            action=act, terminal_states, lattice_values, stop_region)
end

"""
    OptimalStoppingResult

Solution of an [`OptimalStoppingProblem`](@ref) returned by
[`solve_optimal_stopping`](@ref).

Fields:
- `values::Vector{Float64}`: total optimal value `V*(s)` at each state or grid node.
- `stop_values::Vector{Float64}`: immediate NPV `S(s)` of acting irreversibly now.
- `continue_values::Vector{Float64}`: continuation value `C(s) = c(s) + γ E[V*(s′) | s]`.
- `option_values::Vector{Float64}`: real-option value of waiting `V*(s) - S(s) ≥ 0`.
- `stop_now::BitVector`: `true` where immediate action is optimal (`S(s) ≥ C(s)`).
- `stopping_threshold::Union{Nothing,Float64}`: interpolated boundary where `S(x) = C(x)`
  for ordered 1D states/grids (or `nothing` if no unique sign crossing).
- `state_grid::Union{Nothing,Vector{Float64}}`: state coordinates (for continuous/ordered problems).
- `states::Union{Nothing,Vector{Symbol}}`: discrete state labels (for Markov problems).
- `iterations::Int`, `residual::Float64`, `converged::Bool`.
"""
struct OptimalStoppingResult
    values::Vector{Float64}
    stop_values::Vector{Float64}
    continue_values::Vector{Float64}
    option_values::Vector{Float64}
    stop_now::BitVector
    stopping_threshold::Union{Nothing,Float64}
    state_grid::Union{Nothing,Vector{Float64}}
    states::Union{Nothing,Vector{Symbol}}
    iterations::Int
    residual::Float64
    converged::Bool
end

function _find_stopping_threshold(grid::Union{Nothing,Vector{Float64}},
                                  diff::Vector{Float64})
    grid === nothing && return nothing
    length(grid) < 2 && return nothing
    for i in 1:(length(grid) - 1)
        d0, d1 = diff[i], diff[i + 1]
        if (d0 <= 0.0 && d1 >= 0.0) || (d0 >= 0.0 && d1 <= 0.0)
            denom = d1 - d0
            abs(denom) <= 1e-15 && return grid[i]
            return grid[i] - d0 * (grid[i + 1] - grid[i]) / denom
        end
    end
    return nothing
end

"""
    solve_optimal_stopping(prob::OptimalStoppingProblem; tol = 1e-10, max_iter = 10_000,
                           n_grid = 81, n_quad = 11, strict = false) -> OptimalStoppingResult

Solve an [`OptimalStoppingProblem`](@ref) (either finite Markov or continuous 1D state) by
Bellman dynamic programming, decomposing total value into immediate stopping NPV plus the
nonnegative real-option value of waiting.
"""
function solve_optimal_stopping(prob::OptimalStoppingProblem{Val{:discrete}};
                                tol::Real=1e-10,
                                max_iter::Integer=10_000, n_grid::Integer=81,
                                n_quad::Integer=11, strict::Bool=false)
    T = prob.transition::Matrix{Float64}
    Pt = permutedims(T)
    S = prob.stop_payoff::Vector{Float64}
    c = prob.continue_payoff::Vector{Float64}
    γ = prob.discount
    V = copy(S)
    C = copy(c)
    residual = 0.0
    iters = 0
    converged = true
    if prob.horizon !== nothing
        H = prob.horizon
        for k in 1:H
            iters = k
            C = c .+ γ .* (Pt * V)
            V = max.(S, C)
        end
    else
        converged = false
        for k in 1:max_iter
            iters = k
            C = c .+ γ .* (Pt * V)
            V_new = max.(S, C)
            residual = maximum(abs, V_new .- V)
            V = V_new
            if residual <= tol
                converged = true
                break
            end
        end
        if !converged && strict
            throw(ConvergenceError(:solve_optimal_stopping, iters, residual, Float64(tol),
                                   "optimal stopping did not converge within $max_iter iterations"))
        end
        C = c .+ γ .* (Pt * V)
    end
    opt = max.(0.0, V .- S)
    stop_now = BitVector(S .>= C .- 1e-12)
    thresh = _find_stopping_threshold(prob.state_values, S .- C)
    return OptimalStoppingResult(V, copy(S), C, opt, stop_now, thresh,
                                 prob.state_values === nothing ? nothing :
                                 copy(prob.state_values), copy(prob.states::Vector{Symbol}),
                                 iters, residual, converged)
end

function solve_optimal_stopping(prob::OptimalStoppingProblem{Val{:continuous}};
                                tol::Real=1e-8, max_iter::Integer=2_000,
                                n_grid::Integer=81, n_quad::Integer=11, strict::Bool=false)
    n_grid >= 5 || throw(ArgumentError("n_grid must be at least 5, got $n_grid"))
    lo, hi = prob.state_bounds::Tuple{Float64,Float64}
    grid = collect(range(lo, hi; length=Int(n_grid)))
    qnodes, qweights = quadrature_rule(prob.noise_dist, Int(n_quad))
    S = Float64[Float64(prob.stop_payoff(x)) for x in grid]
    c = Float64[Float64(prob.continue_payoff(x)) for x in grid]
    γ = prob.discount
    V = copy(S)
    C = copy(c)
    ng = length(grid)
    # Precompute linear interpolation operator matrix for next states (exact, fast!)
    Pt = zeros(Float64, ng, ng)
    for i in 1:ng
        x = grid[i]
        for q in eachindex(qnodes)
            x_next = clamp(Float64(prob.transition(x, qnodes[q])), lo, hi)
            idx = min(max(searchsortedlast(grid, x_next), 1), ng - 1)
            w = (x_next - grid[idx]) / (grid[idx + 1] - grid[idx])
            Pt[i, idx] += qweights[q] * (1.0 - w)
            Pt[i, idx + 1] += qweights[q] * w
        end
    end
    residual = 0.0
    iters = 0
    converged = true
    if prob.horizon !== nothing
        H = prob.horizon
        for k in 1:H
            iters = k
            C = c .+ γ .* (Pt * V)
            V = max.(S, C)
        end
    else
        converged = false
        for k in 1:max_iter
            iters = k
            C = c .+ γ .* (Pt * V)
            V_new = max.(S, C)
            residual = maximum(abs, V_new .- V)
            V = V_new
            if residual <= tol
                converged = true
                break
            end
        end
        if !converged && strict
            throw(ConvergenceError(:solve_optimal_stopping, iters, residual, Float64(tol),
                                   "continuous optimal stopping did not converge"))
        end
        C = c .+ γ .* (Pt * V)
    end
    opt = max.(0.0, V .- S)
    stop_now = BitVector(S .>= C .- 1e-12)
    thresh = _find_stopping_threshold(grid, S .- C)
    return OptimalStoppingResult(V, S, C, opt, stop_now, thresh, grid, nothing, iters,
                                 residual, converged)
end

"""
    option_value_of_waiting(res::OptimalStoppingResult, s) -> NamedTuple
    option_value_of_waiting(prob::OptimalStoppingProblem, s; kwargs...) -> NamedTuple

Decompose the total real-options value at state `s` (state label/index for discrete problems,
or real coordinate for continuous problems) into immediate NPV and the nonnegative
real-option value of waiting:

    total_value == immediate_npv + option_value    (option_value ≥ 0)

Returns `(; total_value, immediate_npv, continue_value, option_value, action)` where
`action` is `:act_now` or `:wait`.
"""
function option_value_of_waiting(res::OptimalStoppingResult, s::Symbol)
    res.states === nothing &&
        throw(ArgumentError("Symbol state lookup requires a discrete OptimalStoppingResult"))
    idx = _resolve_index(res.states, s, "state", MDPDomainError)
    return option_value_of_waiting(res, idx)
end

function option_value_of_waiting(res::OptimalStoppingResult, idx::Integer)
    if res.states !== nothing
        1 <= idx <= length(res.values) ||
            throw(ArgumentError("state index $idx out of bounds 1:$(length(res.values))"))
        tot = res.values[idx]
        imm = res.stop_values[idx]
        cv = res.continue_values[idx]
        opt = res.option_values[idx]
        act = res.stop_now[idx] ? :act_now : :wait
        return (; total_value=tot, immediate_npv=imm, continue_value=cv, option_value=opt,
                action=act)
    end
    return option_value_of_waiting(res, Float64(idx))
end

function option_value_of_waiting(res::OptimalStoppingResult, x::AbstractFloat)
    res.state_grid === nothing &&
        throw(ArgumentError("continuous state evaluation requires a state_grid"))
    grid = res.state_grid
    imm = _linear_eval_1d(grid, res.stop_values, Float64(x))
    cv = _linear_eval_1d(grid, res.continue_values, Float64(x))
    tot = max(imm, cv)
    opt = max(0.0, tot - imm)
    act = imm >= cv - 1e-12 ? :act_now : :wait
    return (; total_value=tot, immediate_npv=imm, continue_value=cv, option_value=opt,
            action=act)
end

function option_value_of_waiting(prob::OptimalStoppingProblem, s; kwargs...)
    res = solve_optimal_stopping(prob; kwargs...)
    return option_value_of_waiting(res, s)
end
