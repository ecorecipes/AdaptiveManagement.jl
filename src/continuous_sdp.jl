# Continuous-State Stochastic Dynamic Programming (1D & 2D) with Gauss–Hermite and
# Gauss–Legendre quadrature, linear/bilinear and Chebyshev polynomial fitted value iteration,
# and exact Reed (1979) / Clark (1990) analytical optimal-escapement verification.

# ------------------------------------------------------------------------------
# Pure-Julia Golub–Welsch Quadrature (Gauss–Legendre & Probabilists' Gauss–Hermite)
# ------------------------------------------------------------------------------

function _gauss_legendre(n::Int)
    n >= 1 || throw(ArgumentError("quadrature order n must be at least 1, got $n"))
    n == 1 && return [0.0], [2.0]
    β = Float64[k / sqrt(4.0 * k^2 - 1.0) for k in 1:(n - 1)]
    J = SymTridiagonal(zeros(Float64, n), β)
    F = eigen(J)
    nodes = Vector{Float64}(F.values)
    weights = Float64[2.0 * F.vectors[1, i]^2 for i in 1:n]
    return nodes, weights
end

function _gauss_hermite_probabilist(n::Int)
    n >= 1 || throw(ArgumentError("quadrature order n must be at least 1, got $n"))
    n == 1 && return [0.0], [1.0]
    β = Float64[sqrt(Float64(k)) for k in 1:(n - 1)]
    J = SymTridiagonal(zeros(Float64, n), β)
    F = eigen(J)
    nodes = Vector{Float64}(F.values)
    weights = Float64[F.vectors[1, i]^2 for i in 1:n]
    return nodes, weights
end

"""
    quadrature_rule(dist, n::Integer) -> (nodes::Vector{Float64}, weights::Vector{Float64})

Compute an `n`-point quadrature rule `(nodes, weights)` (`∑ weights == 1`) for the
expectation `E[g(ε)]` with `ε ~ dist`:

- `Normal(μ, σ)` and `LogNormal(μ, σ)`: exact probabilists' Gauss–Hermite quadrature.
- `Uniform(a, b)`: exact Gauss–Legendre quadrature mapped to `[a, b]`.
- `Dirac(c)`: single-point exact rule `([c], [1.0])`.
- General continuous `Distributions.UnivariateDistribution`: Gauss–Legendre quadrature over
  the quantile transform `quantile(dist, (x + 1) / 2)`.
- Explicit `(nodes, weights)` tuple: validated and returned directly.
"""
function quadrature_rule(dist::Distributions.Normal, n::Integer)
    z, w = _gauss_hermite_probabilist(Int(n))
    μ, σ = Distributions.params(dist)
    return Float64[μ + σ * zi for zi in z], w
end

function quadrature_rule(dist::Distributions.LogNormal, n::Integer)
    z, w = _gauss_hermite_probabilist(Int(n))
    μ, σ = Distributions.params(dist)
    return Float64[exp(μ + σ * zi) for zi in z], w
end

function quadrature_rule(dist::Distributions.Uniform, n::Integer)
    x, w = _gauss_legendre(Int(n))
    a, b = Distributions.params(dist)
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    return Float64[mid + half * xi for xi in x], Float64[0.5 * wi for wi in w]
end

function quadrature_rule(dist::Distributions.Dirac, ::Integer)
    return [Float64(dist.value)], [1.0]
end

function quadrature_rule(dist::Distributions.UnivariateDistribution, n::Integer)
    x, w = _gauss_legendre(Int(n))
    nodes = Float64[Float64(Distributions.quantile(dist,
                                                   clamp(0.5 * (xi + 1.0), 1e-12,
                                                         1.0 - 1e-12))) for xi in x]
    return nodes, Float64[0.5 * wi for wi in w]
end

function quadrature_rule(rule::Tuple{AbstractVector{<:Real},AbstractVector{<:Real}},
                         ::Integer)
    nodes, weights = Float64.(rule[1]), Float64.(rule[2])
    length(nodes) == length(weights) && !isempty(nodes) ||
        throw(ArgumentError("quadrature tuple must have non-empty equal-length (nodes, weights)"))
    all(isfinite, nodes) && all(w -> isfinite(w) && w >= 0.0, weights) &&
    isapprox(sum(weights), 1.0; atol=1e-8) ||
        throw(ArgumentError("quadrature weights must be nonnegative and sum to 1"))
    return nodes, weights
end

# ------------------------------------------------------------------------------
# Chebyshev & Multilinear Interpolation (1D & 2D)
# ------------------------------------------------------------------------------

function _chebyshev_lobatto_nodes(a::Float64, b::Float64, n::Int)
    n >= 2 || throw(ArgumentError("Chebyshev grid needs at least 2 nodes, got $n"))
    mid = 0.5 * (a + b)
    half = 0.5 * (b - a)
    return Float64[mid + half * (-cos(pi * (k - 1) / (n - 1))) for k in 1:n]
end

function _chebyshev_coeffs_1d(vals::AbstractVector{Float64})
    n = length(vals)
    c = zeros(Float64, n)
    nm1 = n - 1
    inv_nm1 = 2.0 / nm1
    for j in 0:nm1
        s = 0.0
        for k in 1:n
            wk = (k == 1 || k == n) ? 0.5 : 1.0
            s += wk * vals[k] * cos(pi * j * (k - 1) / nm1)
        end
        wj = (j == 0 || j == nm1) ? 0.5 : 1.0
        sgn = iseven(j) ? 1.0 : -1.0
        c[j + 1] = inv_nm1 * wj * sgn * s
    end
    return c
end

function _chebyshev_eval_1d(coeffs::AbstractVector{Float64}, a::Float64, b::Float64,
                            x::Float64)
    t = clamp(2.0 * (x - a) / (b - a) - 1.0, -1.0, 1.0)
    n = length(coeffs)
    n == 1 && return coeffs[1]
    b_k1 = 0.0
    b_k2 = 0.0
    two_t = 2.0 * t
    @inbounds for k in n:-1:2
        b_k = two_t * b_k1 - b_k2 + coeffs[k]
        b_k2 = b_k1
        b_k1 = b_k
    end
    return t * b_k1 - b_k2 + coeffs[1]
end

function _chebyshev_coeffs_2d(vals::Matrix{Float64})
    n1, n2 = size(vals)
    tmp = Matrix{Float64}(undef, n1, n2)
    for j in 1:n2
        tmp[:, j] = _chebyshev_coeffs_1d(view(vals, :, j))
    end
    out = Matrix{Float64}(undef, n1, n2)
    for i in 1:n1
        out[i, :] = _chebyshev_coeffs_1d(view(tmp, i, :))
    end
    return out
end

function _chebyshev_eval_2d(coeffs::Matrix{Float64}, b1::Tuple{Float64,Float64},
                            b2::Tuple{Float64,Float64}, x1::Float64, x2::Float64)
    n1, n2 = size(coeffs)
    t2 = clamp(2.0 * (x2 - b2[1]) / (b2[2] - b2[1]) - 1.0, -1.0, 1.0)
    two_t2 = 2.0 * t2
    # Evaluate inner Clenshaw along dimension 2 for each row i, then Clenshaw along dim 1
    row_vals = Vector{Float64}(undef, n1)
    @inbounds for i in 1:n1
        bk1 = 0.0
        bk2 = 0.0
        for k in n2:-1:2
            bk = two_t2 * bk1 - bk2 + coeffs[i, k]
            bk2 = bk1
            bk1 = bk
        end
        row_vals[i] = t2 * bk1 - bk2 + coeffs[i, 1]
    end
    return _chebyshev_eval_1d(row_vals, b1[1], b1[2], x1)
end

function _linear_eval_1d(grid::Vector{Float64}, vals::Vector{Float64}, x::Float64)
    n = length(grid)
    x <= grid[1] && return vals[1]
    x >= grid[n] && return vals[n]
    idx = searchsortedlast(grid, x)
    idx == n && return vals[n]
    x0, x1 = grid[idx], grid[idx + 1]
    w = (x - x0) / (x1 - x0)
    return (1.0 - w) * vals[idx] + w * vals[idx + 1]
end

function _linear_eval_2d(g1::Vector{Float64}, g2::Vector{Float64}, vals::Matrix{Float64},
                         x1::Float64, x2::Float64)
    n1, n2 = length(g1), length(g2)
    c1 = clamp(x1, g1[1], g1[n1])
    c2 = clamp(x2, g2[1], g2[n2])
    i1 = min(max(searchsortedlast(g1, c1), 1), n1 - 1)
    i2 = min(max(searchsortedlast(g2, c2), 1), n2 - 1)
    w1 = (c1 - g1[i1]) / (g1[i1 + 1] - g1[i1])
    w2 = (c2 - g2[i2]) / (g2[i2 + 1] - g2[i2])
    v00 = vals[i1, i2]
    v10 = vals[i1 + 1, i2]
    v01 = vals[i1, i2 + 1]
    v11 = vals[i1 + 1, i2 + 1]
    return (1.0 - w1) * (1.0 - w2) * v00 +
           w1 * (1.0 - w2) * v10 +
           (1.0 - w1) * w2 * v01 +
           w1 * w2 * v11
end

# ------------------------------------------------------------------------------
# Continuous-State SDP Definition & Solver
# ------------------------------------------------------------------------------

"""
    ContinuousSDP(; state_bounds, transition, reward, noise_dist, discount = 0.95,
                    action_bounds = nothing, action_feasible = nothing,
                    action_grid = nothing, state_names = nothing, action_name = :action)

An immutable 1D or 2D continuous-state stochastic dynamic programming problem:

    V(s) = max_{a ∈ A(s)} [ r(s, a) + γ E_ε[ V(f(s, a, ε)) ] ]

- `state_bounds`: a tuple `(s_min, s_max)` for 1D state spaces, or a vector of two tuples
  `[(s1_min, s1_max), (s2_min, s2_max)]` for 2D state spaces.
- `transition`: `f(s, a, ε) -> s_next` (scalar for 1D; 2-tuple or 2-vector for 2D).
- `reward`: `r(s, a) -> Real`.
- `noise_dist`: a `Distributions.UnivariateDistribution` (e.g. `LogNormal`, `Normal`,
  `Uniform`, `Dirac`) or an explicit `(nodes, weights)` quadrature tuple.
- `discount`: discount factor `γ ∈ (0, 1)`.
- Feasible actions: supply at least one of `action_bounds = (a_min, a_max)`,
  `action_feasible = s -> (a_min(s), a_max(s))` (e.g. `s -> (0.0, s)` for harvest), or
  `action_grid::AbstractVector{<:Real}`.
"""
struct ContinuousSDP{F,R,N,AF}
    state_bounds::Vector{Tuple{Float64,Float64}}
    transition::F
    reward::R
    noise_dist::N
    discount::Float64
    action_bounds::Union{Nothing,Tuple{Float64,Float64}}
    action_feasible::AF
    action_grid::Union{Nothing,Vector{Float64}}
    state_names::Vector{Symbol}
    action_name::Symbol
end

function ContinuousSDP(; state_bounds, transition, reward, noise_dist, discount::Real=0.95,
                       action_bounds=nothing, action_feasible=nothing, action_grid=nothing,
                       state_names=nothing, action_name::Symbol=:action)
    sb = if state_bounds isa Tuple{Real,Real}
        [(Float64(state_bounds[1]), Float64(state_bounds[2]))]
    elseif state_bounds isa AbstractVector
        [(Float64(b[1]), Float64(b[2])) for b in state_bounds]
    else
        throw(ArgumentError("state_bounds must be a (min, max) tuple or vector of 1 or 2 tuples"))
    end
    1 <= length(sb) <= 2 ||
        throw(ArgumentError("ContinuousSDP supports 1D or 2D state spaces, got $(length(sb))D"))
    for (d, (lo, hi)) in enumerate(sb)
        (isfinite(lo) && isfinite(hi) && lo < hi) ||
            throw(ArgumentError("state_bounds[$d] must satisfy min < max and be finite, got ($lo, $hi)"))
    end
    (isfinite(discount) && 0.0 <= discount < 1.0) ||
        throw(ArgumentError("discount must lie in [0, 1), got $discount"))
    ab = if action_bounds === nothing
        nothing
    else
        lo, hi = Float64(action_bounds[1]), Float64(action_bounds[2])
        (isfinite(lo) && isfinite(hi) && lo <= hi) ||
            throw(ArgumentError("action_bounds must satisfy a_min <= a_max, got ($lo, $hi)"))
        (lo, hi)
    end
    ag = if action_grid === nothing
        nothing
    else
        isempty(action_grid) && throw(ArgumentError("action_grid must not be empty"))
        Float64[Float64(a) for a in action_grid]
    end
    (ab !== nothing || action_feasible !== nothing || ag !== nothing) ||
        throw(ArgumentError("provide at least one of action_bounds, action_feasible, or action_grid"))
    snames = if state_names === nothing
        Symbol[Symbol(:s, i) for i in eachindex(sb)]
    else
        length(state_names) == length(sb) ||
            throw(ArgumentError("state_names length must match state dimension $(length(sb))"))
        Symbol[Symbol(x) for x in state_names]
    end
    return ContinuousSDP(sb, transition, reward, noise_dist, Float64(discount), ab,
                         action_feasible, ag, snames, action_name)
end

"""
    ContinuousSDPResult

Converged value function and optimal feedback policy returned by
[`solve_continuous_sdp`](@ref).

Fields:
- `sdp::ContinuousSDP`
- `nodes::Vector{Vector{Float64}}`: collocation grid coordinates per state dimension.
- `values::Array{Float64}`: converged value function on the collocation grid (1D vector or
  2D matrix).
- `policy_actions::Array{Float64}`: optimal action at each collocation node.
- `interpolation::Symbol`: `:linear` or `:chebyshev`.
- `chebyshev_coeffs::Union{Nothing,Array{Float64}}`: Chebyshev coefficients when
  `interpolation === :chebyshev`.
- `quadrature_nodes::Vector{Float64}`, `quadrature_weights::Vector{Float64}`.
- `iterations::Int`, `residual::Float64`, `converged::Bool`.
"""
struct ContinuousSDPResult{S<:ContinuousSDP,N}
    sdp::S
    nodes::Vector{Vector{Float64}}
    values::Array{Float64,N}
    policy_actions::Array{Float64,N}
    interpolation::Symbol
    chebyshev_coeffs::Union{Nothing,Array{Float64,N}}
    quadrature_nodes::Vector{Float64}
    quadrature_weights::Vector{Float64}
    iterations::Int
    residual::Float64
    converged::Bool
end

function _action_interval(sdp::ContinuousSDP, s)
    if sdp.action_feasible !== nothing
        lo, hi = sdp.action_feasible(s)
        return Float64(lo), Float64(hi)
    elseif sdp.action_bounds !== nothing
        return sdp.action_bounds
    else
        return minimum(sdp.action_grid), maximum(sdp.action_grid)
    end
end

function _eval_v_1d(interp::Symbol, grid::Vector{Float64}, vals::Vector{Float64},
                    coeffs::Union{Nothing,Vector{Float64}}, bounds::Tuple{Float64,Float64},
                    x::Float64)
    if interp === :chebyshev
        return _chebyshev_eval_1d(coeffs::Vector{Float64}, bounds[1], bounds[2], x)
    end
    return _linear_eval_1d(grid, vals, x)
end

function _eval_v_2d(interp::Symbol, g1::Vector{Float64}, g2::Vector{Float64},
                    vals::Matrix{Float64}, coeffs::Union{Nothing,Matrix{Float64}},
                    b1::Tuple{Float64,Float64}, b2::Tuple{Float64,Float64}, x1::Float64,
                    x2::Float64)
    if interp === :chebyshev
        return _chebyshev_eval_2d(coeffs::Matrix{Float64}, b1, b2, x1, x2)
    end
    return _linear_eval_2d(g1, g2, vals, x1, x2)
end

function _bellman_q_1d(sdp::ContinuousSDP, s::Float64, a::Float64, qnodes::Vector{Float64},
                       qweights::Vector{Float64}, interp::Symbol, grid::Vector{Float64},
                       vals::Vector{Float64}, coeffs::Union{Nothing,Vector{Float64}})
    r = Float64(sdp.reward(s, a))
    ev = 0.0
    b = sdp.state_bounds[1]
    @inbounds for q in eachindex(qnodes)
        s_next = Float64(sdp.transition(s, a, qnodes[q]))
        ev += qweights[q] * _eval_v_1d(interp, grid, vals, coeffs, b, s_next)
    end
    return r + sdp.discount * ev
end

function _bellman_q_2d(sdp::ContinuousSDP, s::Tuple{Float64,Float64}, a::Float64,
                       qnodes::Vector{Float64}, qweights::Vector{Float64}, interp::Symbol,
                       g1::Vector{Float64}, g2::Vector{Float64}, vals::Matrix{Float64},
                       coeffs::Union{Nothing,Matrix{Float64}})
    r = Float64(sdp.reward(s, a))
    ev = 0.0
    b1, b2 = sdp.state_bounds[1], sdp.state_bounds[2]
    @inbounds for q in eachindex(qnodes)
        sn = sdp.transition(s, a, qnodes[q])
        ev += qweights[q] *
              _eval_v_2d(interp, g1, g2, vals, coeffs, b1, b2, Float64(sn[1]),
                         Float64(sn[2]))
    end
    return r + sdp.discount * ev
end

# Bounded 1D maximization via coarse grid bracket + golden-section search (robust to kinks!).
function _maximize_1d_action(eval_fn, lo::Float64, hi::Float64, n_coarse::Int,
                             action_grid::Union{Nothing,Vector{Float64}},
                             action_opt::Symbol)
    if hi <= lo + 1e-14
        return lo, eval_fn(lo)
    end
    if action_grid !== nothing && action_opt !== :continuous
        best_a = action_grid[1]
        best_v = -Inf
        found = false
        for a in action_grid
            (a < lo - 1e-12 || a > hi + 1e-12) && continue
            v = eval_fn(a)
            if !found || v > best_v
                best_v = v
                best_a = a
                found = true
            end
        end
        found && return best_a, best_v
    end
    # Coarse grid search to locate global bracket cleanly
    nc = max(5, n_coarse)
    step = (hi - lo) / (nc - 1)
    best_i = 1
    best_v = -Inf
    for i in 1:nc
        a = lo + (i - 1) * step
        v = eval_fn(a)
        if v > best_v
            best_v = v
            best_i = i
        end
    end
    if action_opt === :grid
        return lo + (best_i - 1) * step, best_v
    end
    # Golden-section refinement on bracket [max(lo, a_best - step), min(hi, a_best + step)]
    left = max(lo, lo + (best_i - 2) * step)
    right = min(hi, lo + best_i * step)
    invphi = (sqrt(5.0) - 1.0) / 2.0
    invphi2 = (3.0 - sqrt(5.0)) / 2.0
    h = right - left
    c = left + invphi2 * h
    d = left + invphi * h
    fc = eval_fn(c)
    fd = eval_fn(d)
    for _ in 1:40
        h <= 1e-10 * max(1.0, abs(left) + abs(right)) && break
        if fc > fd
            right = d
            d = c
            fd = fc
            h = invphi * h
            c = left + invphi2 * h
            fc = eval_fn(c)
        else
            left = c
            c = d
            fc = fd
            h = invphi * h
            d = left + invphi * h
            fd = eval_fn(d)
        end
    end
    a_mid = 0.5 * (left + right)
    v_mid = eval_fn(a_mid)
    # Also compare exact endpoints lo and hi in case optimum lies on boundary
    v_lo = eval_fn(lo)
    v_hi = eval_fn(hi)
    best_a, best_val = a_mid, v_mid
    if v_lo > best_val
        best_a, best_val = lo, v_lo
    end
    if v_hi > best_val
        best_a, best_val = hi, v_hi
    end
    return best_a, best_val
end

function _optimize_node_1d(sdp::ContinuousSDP, s::Float64, qnodes::Vector{Float64},
                           qweights::Vector{Float64}, interp::Symbol, grid::Vector{Float64},
                           vals::Vector{Float64}, coeffs::Union{Nothing,Vector{Float64}},
                           n_coarse::Int, action_opt::Symbol)
    lo, hi = _action_interval(sdp, s)
    return _maximize_1d_action(a -> _bellman_q_1d(sdp, s, a, qnodes, qweights, interp, grid,
                                                  vals, coeffs), lo, hi, n_coarse,
                               sdp.action_grid, action_opt)
end

function _optimize_node_2d(sdp::ContinuousSDP, s::Tuple{Float64,Float64},
                           qnodes::Vector{Float64}, qweights::Vector{Float64},
                           interp::Symbol, g1::Vector{Float64}, g2::Vector{Float64},
                           vals::Matrix{Float64}, coeffs::Union{Nothing,Matrix{Float64}},
                           n_coarse::Int, action_opt::Symbol)
    lo, hi = _action_interval(sdp, s)
    return _maximize_1d_action(a -> _bellman_q_2d(sdp, s, a, qnodes, qweights, interp, g1,
                                                  g2,
                                                  vals, coeffs), lo, hi, n_coarse,
                               sdp.action_grid, action_opt)
end

"""
    solve_continuous_sdp(sdp::ContinuousSDP; n_grid = 51, n_quad = 11, n_actions = 25,
                         interpolation = :linear, action_opt = :continuous,
                         tol = 1e-6, max_iter = 400, strict = false) -> ContinuousSDPResult

Solve a 1D or 2D [`ContinuousSDP`](@ref) by Fitted Value Iteration with Gauss quadrature.

- `n_grid`: number of collocation nodes per state dimension (integer or 2-tuple for 2D).
- `n_quad`: number of Gauss–Hermite / Gauss–Legendre quadrature nodes for stochastic
  transitions.
- `interpolation`: `:linear` (unconditionally contractive piecewise linear / bilinear
  interpolation on a uniform grid, recommended whenever `V(s)` has kinks or absorbing
  boundary jumps such as extinction at `s = 0`) or `:chebyshev` (Chebyshev–Lobatto nodes
  with exact Chebyshev polynomial collocation, offering spectral accuracy on smooth domains).
- `action_opt`: `:continuous` (coarse bracket + golden-section search, default) or `:grid`.
- Throws [`ConvergenceError`](@ref) if `strict = true` and Bellman residual exceeds `tol`.
"""
function solve_continuous_sdp(sdp::ContinuousSDP;
                              n_grid::Union{Integer,Tuple{Integer,Integer}}=51,
                              n_quad::Integer=11, n_actions::Integer=25,
                              interpolation::Symbol=:linear, action_opt::Symbol=:continuous,
                              tol::Real=1e-6, max_iter::Integer=400, strict::Bool=false)
    interpolation in (:linear, :chebyshev) ||
        throw(ArgumentError("interpolation must be :linear or :chebyshev, got :$interpolation"))
    action_opt in (:continuous, :grid) ||
        throw(ArgumentError("action_opt must be :continuous or :grid, got :$action_opt"))
    (isfinite(tol) && tol > 0) || throw(ArgumentError("tol must be positive, got $tol"))
    max_iter >= 1 || throw(ArgumentError("max_iter must be at least 1, got $max_iter"))
    qnodes, qweights = quadrature_rule(sdp.noise_dist, Int(n_quad))
    ndim = length(sdp.state_bounds)
    if ndim == 1
        ng = n_grid isa Integer ? Int(n_grid) : Int(n_grid[1])
        ng >= 3 || throw(ArgumentError("n_grid must be at least 3, got $ng"))
        lo, hi = sdp.state_bounds[1]
        grid = interpolation === :chebyshev ? _chebyshev_lobatto_nodes(lo, hi, ng) :
               collect(range(lo, hi; length=ng))
        V = zeros(Float64, ng)
        V_new = zeros(Float64, ng)
        A_opt = zeros(Float64, ng)
        coeffs = interpolation === :chebyshev ? zeros(Float64, ng) : nothing
        residual = Inf
        iters = 0
        converged = false
        for k in 1:max_iter
            iters = k
            if interpolation === :chebyshev
                coeffs = _chebyshev_coeffs_1d(V)
            end
            for i in 1:ng
                a_star, v_star = _optimize_node_1d(sdp, grid[i], qnodes, qweights,
                                                   interpolation, grid, V, coeffs,
                                                   Int(n_actions), action_opt)
                V_new[i] = v_star
                A_opt[i] = a_star
            end
            residual = maximum(abs, V_new .- V)
            copyto!(V, V_new)
            if residual <= tol
                converged = true
                break
            end
        end
        final_coeffs = interpolation === :chebyshev ? _chebyshev_coeffs_1d(V) : nothing
        if !converged && strict
            throw(ConvergenceError(:solve_continuous_sdp, iters, residual, Float64(tol),
                                   "continuous SDP did not converge within $max_iter iterations"))
        end
        return ContinuousSDPResult(sdp, [grid], V, A_opt, interpolation, final_coeffs,
                                   qnodes, qweights, iters, residual, converged)
    else
        ng1, ng2 = n_grid isa Integer ? (Int(n_grid), Int(n_grid)) :
                   (Int(n_grid[1]), Int(n_grid[2]))
        (ng1 >= 3 && ng2 >= 3) ||
            throw(ArgumentError("n_grid must be at least 3 per dimension, got ($ng1, $ng2)"))
        b1, b2 = sdp.state_bounds[1], sdp.state_bounds[2]
        g1 = interpolation === :chebyshev ? _chebyshev_lobatto_nodes(b1[1], b1[2], ng1) :
             collect(range(b1[1], b1[2]; length=ng1))
        g2 = interpolation === :chebyshev ? _chebyshev_lobatto_nodes(b2[1], b2[2], ng2) :
             collect(range(b2[1], b2[2]; length=ng2))
        V = zeros(Float64, ng1, ng2)
        V_new = zeros(Float64, ng1, ng2)
        A_opt = zeros(Float64, ng1, ng2)
        coeffs = interpolation === :chebyshev ? zeros(Float64, ng1, ng2) : nothing
        residual = Inf
        iters = 0
        converged = false
        for k in 1:max_iter
            iters = k
            if interpolation === :chebyshev
                coeffs = _chebyshev_coeffs_2d(V)
            end
            for j in 1:ng2, i in 1:ng1
                a_star, v_star = _optimize_node_2d(sdp, (g1[i], g2[j]), qnodes, qweights,
                                                   interpolation, g1, g2, V, coeffs,
                                                   Int(n_actions), action_opt)
                V_new[i, j] = v_star
                A_opt[i, j] = a_star
            end
            residual = maximum(abs, V_new .- V)
            copyto!(V, V_new)
            if residual <= tol
                converged = true
                break
            end
        end
        final_coeffs = interpolation === :chebyshev ? _chebyshev_coeffs_2d(V) : nothing
        if !converged && strict
            throw(ConvergenceError(:solve_continuous_sdp, iters, residual, Float64(tol),
                                   "2D continuous SDP did not converge within $max_iter iterations"))
        end
        return ContinuousSDPResult(sdp, [g1, g2], V, A_opt, interpolation, final_coeffs,
                                   qnodes, qweights, iters, residual, converged)
    end
end

"""
    evaluate_continuous_policy(res::ContinuousSDPResult, s; greedy = false) -> NamedTuple

Evaluate the converged value function and optimal action of `res` at continuous state `s`
(scalar for 1D, 2-tuple or 2-vector for 2D).

When `greedy = false` (default), interpolates the stored grid policy (and clamps to feasible
action bounds); when `greedy = true`, performs a one-step Bellman lookahead against the
interpolated value function for maximum accuracy. Returns `(; value, action)`.
"""
function evaluate_continuous_policy(res::ContinuousSDPResult{<:ContinuousSDP,1}, s::Real;
                                    greedy::Bool=false)
    sf = Float64(s)
    grid = res.nodes[1]
    val = _eval_v_1d(res.interpolation, grid, res.values, res.chebyshev_coeffs,
                     res.sdp.state_bounds[1], sf)
    if greedy
        a_star, v_star = _optimize_node_1d(res.sdp, sf, res.quadrature_nodes,
                                           res.quadrature_weights, res.interpolation, grid,
                                           res.values, res.chebyshev_coeffs, 25,
                                           :continuous)
        return (; value=v_star, action=a_star)
    end
    lo, hi = _action_interval(res.sdp, sf)
    act = clamp(_linear_eval_1d(grid, res.policy_actions, sf), lo, hi)
    return (; value=val, action=act)
end

function evaluate_continuous_policy(res::ContinuousSDPResult{<:ContinuousSDP,2}, s;
                                    greedy::Bool=false)
    st = (Float64(s[1]), Float64(s[2]))
    g1, g2 = res.nodes[1], res.nodes[2]
    b1, b2 = res.sdp.state_bounds[1], res.sdp.state_bounds[2]
    val = _eval_v_2d(res.interpolation, g1, g2, res.values, res.chebyshev_coeffs, b1, b2,
                     st[1], st[2])
    if greedy
        a_star, v_star = _optimize_node_2d(res.sdp, st, res.quadrature_nodes,
                                           res.quadrature_weights, res.interpolation, g1,
                                           g2,
                                           res.values, res.chebyshev_coeffs, 25,
                                           :continuous)
        return (; value=v_star, action=a_star)
    end
    lo, hi = _action_interval(res.sdp, st)
    act = clamp(_linear_eval_2d(g1, g2, res.policy_actions, st[1], st[2]), lo, hi)
    return (; value=val, action=act)
end

function _sample_noise(dist::Distributions.UnivariateDistribution, rng::AbstractRNG)
    return Float64(rand(rng, dist))
end
function _sample_noise(rule::Tuple{AbstractVector{<:Real},AbstractVector{<:Real}},
                       rng::AbstractRNG)
    idx = _sample_categorical(rule[2], rng)
    return Float64(rule[1][idx])
end

"""
    simulate_continuous_sdp(res::ContinuousSDPResult, s0;
                            horizon, greedy = false, rng = Xoshiro(1)) -> NamedTuple

Simulate a stochastic trajectory of `res.sdp` under its converged continuous policy for
`horizon` steps starting at `s0`. Returns `(; states, actions, rewards, discounted_return,
total_return)`.
"""
function simulate_continuous_sdp(res::ContinuousSDPResult{<:ContinuousSDP,1}, s0::Real;
                                 horizon::Integer, greedy::Bool=false,
                                 rng::AbstractRNG=Xoshiro(1))
    horizon >= 1 || throw(ArgumentError("horizon must be at least 1, got $horizon"))
    H = Int(horizon)
    states = Vector{Float64}(undef, H + 1)
    actions = Vector{Float64}(undef, H)
    rewards = Vector{Float64}(undef, H)
    s = Float64(s0)
    states[1] = s
    γ = res.sdp.discount
    disc = 1.0
    disc_ret = 0.0
    tot_ret = 0.0
    for t in 1:H
        a = evaluate_continuous_policy(res, s; greedy).action
        r = Float64(res.sdp.reward(s, a))
        actions[t] = a
        rewards[t] = r
        disc_ret += disc * r
        tot_ret += r
        disc *= γ
        ε = _sample_noise(res.sdp.noise_dist, rng)
        s = Float64(res.sdp.transition(s, a, ε))
        states[t + 1] = s
    end
    return (; states, actions, rewards, discounted_return=disc_ret, total_return=tot_ret)
end

function simulate_continuous_sdp(res::ContinuousSDPResult{<:ContinuousSDP,2}, s0;
                                 horizon::Integer, greedy::Bool=false,
                                 rng::AbstractRNG=Xoshiro(1))
    horizon >= 1 || throw(ArgumentError("horizon must be at least 1, got $horizon"))
    H = Int(horizon)
    states = Vector{Tuple{Float64,Float64}}(undef, H + 1)
    actions = Vector{Float64}(undef, H)
    rewards = Vector{Float64}(undef, H)
    s = (Float64(s0[1]), Float64(s0[2]))
    states[1] = s
    γ = res.sdp.discount
    disc = 1.0
    disc_ret = 0.0
    tot_ret = 0.0
    for t in 1:H
        a = evaluate_continuous_policy(res, s; greedy).action
        r = Float64(res.sdp.reward(s, a))
        actions[t] = a
        rewards[t] = r
        disc_ret += disc * r
        tot_ret += r
        disc *= γ
        ε = _sample_noise(res.sdp.noise_dist, rng)
        sn = res.sdp.transition(s, a, ε)
        s = (Float64(sn[1]), Float64(sn[2]))
        states[t + 1] = s
    end
    return (; states, actions, rewards, discounted_return=disc_ret, total_return=tot_ret)
end

"""
    reed_optimal_escapement(f, df, γ; bracket = (1e-6, 1e6), tol = 1e-12) -> Float64

Compute the exact analytical optimal constant escapement `S*` of Reed (1979, *JEEM*
6:350–363) and Clark (1990) for a concave stock-recruitment function `f(S)` with derivative
`df(S)` and discount factor `γ ∈ (0, 1)`:

    f′(S*) = 1 / γ

Under multiplicative recruitment noise `X_{t+1} = Z_t f(S_t)` with `E[Z_t] = 1` and linear
harvest revenue (satisfying Reed's self-sustaining condition `P(Z f(S*) ≥ S*) = 1`), the
optimal harvest policy is `h*(X) = max(0, X - S*)`.

Returns `0.0` if `df(bracket[1]) ≤ 1 / γ` (immediate depletion is optimal) and solves
`df(S) - 1 / γ = 0` by exact bisection on `bracket` otherwise.
"""
function reed_optimal_escapement(f, df, γ::Real; bracket::Tuple{Real,Real}=(1e-6, 1e6),
                                 tol::Real=1e-12)
    (isfinite(γ) && 0.0 < γ < 1.0) ||
        throw(ArgumentError("discount γ must lie in (0, 1), got $γ"))
    lo, hi = Float64(bracket[1]), Float64(bracket[2])
    lo < hi || throw(ArgumentError("bracket must satisfy lo < hi, got ($lo, $hi)"))
    target = 1.0 / Float64(γ)
    flo = Float64(df(lo)) - target
    flo <= 0.0 && return 0.0
    # Expand upper bracket if needed
    fhi = Float64(df(hi)) - target
    expands = 0
    while fhi > 0.0 && expands < 40
        hi *= 2.0
        fhi = Float64(df(hi)) - target
        expands += 1
    end
    fhi <= 0.0 ||
        throw(ArgumentError("df(S) remains above 1/γ = $target across bracket up to $hi"))
    for _ in 1:100
        mid = 0.5 * (lo + hi)
        fmid = Float64(df(mid)) - target
        if fmid == 0.0 || (hi - lo) <= max(Float64(tol), 4.0 * eps(mid))
            return mid
        end
        if fmid > 0.0
            lo = mid
        else
            hi = mid
        end
    end
    return 0.5 * (lo + hi)
end
