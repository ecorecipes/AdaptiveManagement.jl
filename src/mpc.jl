# Ecological Model Predictive Control (MPC) and Sequential Importance Resampling (SIR)
# Particle Belief Filtering for nonlinear ecological dynamics with viability state-floor
# constraints (safe minimum standards).

# ------------------------------------------------------------------------------
# Particle Belief Filter (SIR with Systematic Resampling)
# ------------------------------------------------------------------------------

"""
    ParticleBeliefFilter(transition, obs_logpdf; n_particles = 400, ess_threshold = 0.5,
                         rng = Xoshiro(1))

Sequential Importance Resampling (SIR) particle filter for nonlinear, non-Gaussian
ecological state estimation under imperfect observations.

- `transition(x, u, rng) -> x_next`: stochastic state transition for a single particle
  (`x` is a `Vector{Float64}`, `u` is the applied control).
- `obs_logpdf(y, x, u) -> Float64`: observation log-likelihood `log p(y | x, u)`. Returning
  `-Inf` assigns exact zero posterior weight to that particle; if all particles receive
  `-Inf` log-weight (impossible evidence) or any particle receives `NaN` or `+Inf`,
  [`update_particle_filter`](@ref) throws a [`POMDPDomainError`](@ref).
- `n_particles`: number of particles (default `400`).
- `ess_threshold`: systematic resampling fires when `ESS < ess_threshold * n_particles`.
- `rng`: internal `AbstractRNG` stream (default `Xoshiro(1)`) used whenever callers omit
  an explicit `rng` keyword in [`init_particle_filter`](@ref) or
  [`update_particle_filter`](@ref), ensuring sequential filter steps advance the RNG stream
  rather than repeating identical draws. Pass an explicit `rng` to those functions to
  override the filter's internal stream.
"""
struct ParticleBeliefFilter{F, L, R <: AbstractRNG}
    transition::F
    obs_logpdf::L
    n_particles::Int
    ess_threshold::Float64
    rng::R
end

function ParticleBeliefFilter(
        transition, obs_logpdf, n_particles::Int, ess_threshold::Float64
    )
    return ParticleBeliefFilter(transition, obs_logpdf, n_particles, ess_threshold, Xoshiro(1))
end

function ParticleBeliefFilter(
        transition, obs_logpdf; n_particles::Integer = 400,
        ess_threshold::Real = 0.5, rng::AbstractRNG = Xoshiro(1)
    )
    n_particles >= 10 ||
        throw(ArgumentError("n_particles must be at least 10, got $n_particles"))
    (isfinite(ess_threshold) && 0.0 <= ess_threshold <= 1.0) ||
        throw(ArgumentError("ess_threshold must lie in [0, 1], got $ess_threshold"))
    return ParticleBeliefFilter(
        transition, obs_logpdf, Int(n_particles),
        Float64(ess_threshold), rng
    )
end

"""
    ParticleState

Immutable weighted particle approximation to the Bayesian posterior state distribution.

Fields:
- `particles::Matrix{Float64}`: size `(state_dim, n_particles)`, column `i` is active
  particle `i` propagated into the next filter step (equally weighted after resampling).
- `weights::Vector{Float64}`: normalised nonnegative active particle weights summing to 1.
- `ess::Float64`: active effective sample size `1 / ∑ weights[i]^2`.
- `pre_resample_particles::Matrix{Float64}`: weighted particles at the current step prior
  to systematic resampling (aliased to `particles` when resampling did not fire). Used by
  [`particle_mean`](@ref) and [`particle_quantile`](@ref) to eliminate resampling Monte
  Carlo noise (Rao–Blackwellised posterior summaries).
- `pre_resample_weights::Vector{Float64}`: normalised weights prior to resampling (aliased
  to `weights` when resampling did not fire).
- `pre_resample_ess::Float64`: effective sample size `1 / ∑ pre_resample_weights[i]^2`
  measured prior to resampling.
- `resampled::Bool`: `true` if systematic resampling fired during the update producing this
  state.
- `loglik_increment::Float64`: exact SMC marginal log-likelihood increment
  `log(∑_i w_{t-1, i} L(y_t | x_{t, i}, u_t))` for this update step (`0.0` at
  initialisation).
- `loglik::Float64`: cumulative marginal log-likelihood `∑_{s=1}^t loglik_increment_s`
  (`0.0` at initialisation); see also [`particle_loglikelihood`](@ref).
"""
struct ParticleState
    particles::Matrix{Float64}
    weights::Vector{Float64}
    ess::Float64
    pre_resample_particles::Matrix{Float64}
    pre_resample_weights::Vector{Float64}
    pre_resample_ess::Float64
    resampled::Bool
    loglik_increment::Float64
    loglik::Float64
end

function ParticleState(
        particles::Matrix{Float64},
        weights::Vector{Float64},
        ess::Float64
    )
    return ParticleState(
        particles, weights, ess, particles, weights, ess, false, 0.0, 0.0
    )
end

_as_state_vec(x::Real) = Float64[Float64(x)]
_as_state_vec(x::AbstractVector{<:Real}) = Float64[Float64(v) for v in x]
_as_state_vec(x::Tuple) = Float64[Float64(v) for v in x]

"""
    init_particle_filter(pf::ParticleBeliefFilter, prior_sampler;
                         rng = pf.rng) -> ParticleState

Initialise a [`ParticleState`](@ref) by drawing `pf.n_particles` independent samples from
`prior_sampler(rng)` with uniform weights and `loglik = 0.0`. Defaults to advancing
`pf.rng` so sequential calls do not silently reuse a fixed RNG seed.
"""
function init_particle_filter(
        pf::ParticleBeliefFilter, prior_sampler;
        rng::AbstractRNG = pf.rng
    )
    first_x = _as_state_vec(prior_sampler(rng))
    d = length(first_x)
    n = pf.n_particles
    P = Matrix{Float64}(undef, d, n)
    P[:, 1] = first_x
    for i in 2:n
        P[:, i] = _as_state_vec(prior_sampler(rng))
    end
    w = fill(1.0 / n, n)
    return ParticleState(P, w, Float64(n))
end

function _systematic_resample(
        P::Matrix{Float64}, weights::Vector{Float64},
        rng::AbstractRNG
    )
    d, n = size(P)
    P_new = Matrix{Float64}(undef, d, n)
    u0 = rand(rng) / n
    cdf = weights[1]
    j = 1
    @inbounds for i in 1:n
        u = u0 + (i - 1) / n
        while u > cdf && j < n
            j += 1
            cdf += weights[j]
        end
        for r in 1:d
            P_new[r, i] = P[r, j]
        end
    end
    return P_new, fill(1.0 / n, n)
end

"""
    update_particle_filter(pf::ParticleBeliefFilter, state::ParticleState, u, y;
                           rng = pf.rng) -> ParticleState

Advance `state` by one step under control `u` and new observation `y`: propagates each
particle through `pf.transition`, weights by `pf.obs_logpdf(y, x_next, u)`, computes the
exact SMC marginal log-likelihood increment `log(∑_i w_{t-1,i} L(y | x_{t,i}, u))`,
normalises in log-space, retains the weighted pre-resampling ensemble for
Rao–Blackwellised posterior summaries ([`particle_mean`](@ref),
[`particle_quantile`](@ref)), and performs low-variance systematic resampling when
`pre_resample_ess < ess_threshold * N`.

Individual particles with `obs_logpdf == -Inf` receive exact weight `0.0`. Throws
[`POMDPDomainError`](@ref) if all particles have zero observation likelihood (impossible
evidence) or if `obs_logpdf` returns `NaN` or `+Inf`. Defaults to advancing `pf.rng`.
"""
function update_particle_filter(
        pf::ParticleBeliefFilter, state::ParticleState, u, y;
        rng::AbstractRNG = pf.rng
    )
    d, n = size(state.particles)
    length(state.weights) == n ||
        throw(POMDPDomainError("particle weight length ($(length(state.weights))) != n_particles ($n)"))
    n >= 1 || throw(POMDPDomainError("ParticleState must contain at least one particle"))
    P_next = Matrix{Float64}(undef, d, n)
    logw = Vector{Float64}(undef, n)
    for i in 1:n
        xi = view(state.particles, :, i)
        x_next = _as_state_vec(pf.transition(xi, u, rng))
        P_next[:, i] = x_next
        ll = Float64(pf.obs_logpdf(y, x_next, u))
        if isnan(ll) || (isinf(ll) && ll > 0.0)
            throw(
                POMDPDomainError(
                    "obs_logpdf returned invalid log-likelihood $ll for particle $i; expected a finite value or -Inf"
                )
            )
        end
        wi_prev = state.weights[i]
        lw_prev = wi_prev > 0.0 ? log(wi_prev) : -Inf
        logw[i] = (isinf(lw_prev) || isinf(ll)) ? -Inf : lw_prev + ll
    end
    m = maximum(logw)
    isfinite(m) || throw(
        POMDPDomainError(
            "all particles received zero observation likelihood (maximum log-weight is -Inf); cannot update particle belief under impossible evidence"
        )
    )
    w_pre = Vector{Float64}(undef, n)
    s = 0.0
    @inbounds for i in 1:n
        lwi = logw[i]
        wi = lwi == -Inf ? 0.0 : exp(lwi - m)
        w_pre[i] = wi
        s += wi
    end
    ll_inc = m + log(s)
    cum_ll = state.loglik + ll_inc
    inv_s = 1.0 / s
    @inbounds for i in 1:n
        w_pre[i] *= inv_s
    end
    ess_pre = 1.0 / sum(abs2, w_pre)
    if ess_pre < pf.ess_threshold * n
        P_post, w_post = _systematic_resample(P_next, w_pre, rng)
        return ParticleState(
            P_post, w_post, Float64(n), P_next, w_pre, ess_pre, true, ll_inc, cum_ll
        )
    end
    return ParticleState(
        P_next, w_pre, ess_pre, P_next, w_pre, ess_pre, false, ll_inc, cum_ll
    )
end

"""
    particle_mean(ps::ParticleState) -> Vector{Float64}

Weighted posterior mean state estimate of `ps`, computed from the weighted pre-resampling
ensemble (`ps.pre_resample_particles * ps.pre_resample_weights`) to eliminate resampling
noise.
"""
function particle_mean(ps::ParticleState)
    return ps.pre_resample_particles * ps.pre_resample_weights
end

"""
    particle_quantile(ps::ParticleState, q::Real; dim::Integer = 1) -> Float64

Weighted posterior `q`-quantile (`0 ≤ q ≤ 1`) of state component `dim` in `ps`, computed
from the weighted pre-resampling ensemble (`ps.pre_resample_particles`,
`ps.pre_resample_weights`) while excluding zero-weight particles.
"""
function particle_quantile(ps::ParticleState, q::Real; dim::Integer = 1)
    (isfinite(q) && 0.0 <= q <= 1.0) ||
        throw(ArgumentError("quantile q must lie in [0, 1], got $q"))
    1 <= dim <= size(ps.pre_resample_particles, 1) ||
        throw(
        ArgumentError(
            "dim $dim out of bounds 1:$(size(ps.pre_resample_particles, 1))"
        )
    )
    vals = view(ps.pre_resample_particles, dim, :)
    weights = ps.pre_resample_weights
    order = sortperm(vals)
    acc = 0.0
    last_pos = last(order)
    for idx in order
        wi = weights[idx]
        wi > 0.0 || continue
        last_pos = idx
        acc += wi
        acc >= q && return vals[idx]
    end
    return vals[last_pos]
end

"""
    particle_loglikelihood(ps::ParticleState) -> Float64

Return the cumulative SMC marginal log-likelihood estimate `ps.loglik = ∑_t log p̂(y_t | y_{1:t-1}, u_{1:t})`
accumulated across [`update_particle_filter`](@ref) calls. Inspect `ps.loglik_increment`
for the most recent step's exact marginal log-likelihood increment.
"""
function particle_loglikelihood(ps::ParticleState)::Float64
    return ps.loglik
end

# ------------------------------------------------------------------------------
# Ecological Model Predictive Control (Receding-Horizon Optimisation)
# ------------------------------------------------------------------------------

"""
    EcologicalMPC(; dynamics, stage_reward, horizon, control_bounds,
                    terminal_value = x -> 0.0, discount = 0.95,
                    state_floor = nothing, state_ceiling = nothing,
                    floor_penalty = 1e4, action_rate_limit = nothing,
                    feasible_control = nothing)

Receding-horizon Ecological Model Predictive Control (MPC) over discrete-time ecological
dynamics `x_{t+1} = g(x_t, u_t)`:

- `dynamics(x, u) -> x_next`: deterministic forecast model (accepts scalar or vector `x`,
  scalar `u`).
- `stage_reward(x, u) -> Real`: per-period objective (higher is better).
- `terminal_value(x) -> Real`: terminal value function `V_N(x_N)` at the end of the
  prediction horizon.
- `horizon::Int`: receding prediction horizon `N ≥ 1`.
- `control_bounds`: `(u_min, u_max)` control limits.
- `state_floor`: optional sustainability / safe-minimum-standard viability floor `x_t ≥ x_min`
  (scalar or vector). Enforced via exact feasibility checking and a steep exterior barrier
  penalty `floor_penalty` when no strictly feasible sequence exists from a depleted state.
- `state_ceiling`: optional upper state constraint `x_t ≤ x_max`.
- `action_rate_limit`: optional maximum step-to-step change `|u_t - u_{t-1}| ≤ Δu_max`.
- `feasible_control`: optional state-dependent upper/lower control clamp
  `feasible_control(x, u) -> u_clamped` (for example capping catch at `0.95 * x`).
"""
struct EcologicalMPC{G, R, V, FC}
    dynamics::G
    stage_reward::R
    terminal_value::V
    horizon::Int
    discount::Float64
    control_bounds::Tuple{Float64, Float64}
    state_floor::Union{Nothing, Vector{Float64}}
    state_ceiling::Union{Nothing, Vector{Float64}}
    floor_penalty::Float64
    action_rate_limit::Union{Nothing, Float64}
    feasible_control::FC
end

function EcologicalMPC(;
        dynamics, stage_reward, horizon::Integer, control_bounds,
        terminal_value = x -> 0.0, discount::Real = 0.95, state_floor = nothing,
        state_ceiling = nothing, floor_penalty::Real = 1.0e4,
        action_rate_limit = nothing, feasible_control = nothing
    )
    horizon >= 1 || throw(ArgumentError("horizon must be at least 1, got $horizon"))
    (isfinite(discount) && 0.0 < discount <= 1.0) ||
        throw(ArgumentError("discount must lie in (0, 1], got $discount"))
    ulo, uhi = Float64(control_bounds[1]), Float64(control_bounds[2])
    (isfinite(ulo) && isfinite(uhi) && ulo <= uhi) ||
        throw(ArgumentError("control_bounds must satisfy u_min <= u_max, got ($ulo, $uhi)"))
    sf = state_floor === nothing ? nothing : _as_state_vec(state_floor)
    sc = state_ceiling === nothing ? nothing : _as_state_vec(state_ceiling)
    (isfinite(floor_penalty) && floor_penalty >= 0.0) ||
        throw(ArgumentError("floor_penalty must be nonnegative, got $floor_penalty"))
    arl = action_rate_limit === nothing ? nothing : Float64(action_rate_limit)
    arl !== nothing && (arl < 0.0 || !isfinite(arl)) &&
        throw(ArgumentError("action_rate_limit must be nonnegative and finite"))
    return EcologicalMPC(
        dynamics, stage_reward, terminal_value, Int(horizon),
        Float64(discount), (ulo, uhi), sf, sc, Float64(floor_penalty), arl,
        feasible_control
    )
end

function _mpc_rollout_score(
        mpc::EcologicalMPC, x0, u_seq::Vector{Float64},
        u_prev::Union{Nothing, Float64}
    )
    N = mpc.horizon
    is_scalar = x0 isa Real
    x = is_scalar ? Float64(x0) : Float64.(x0)
    states = Vector{typeof(x)}(undef, N + 1)
    states[1] = x
    obj = 0.0
    penalty = 0.0
    min_margin = Inf
    disc = 1.0
    prev_u = u_prev
    ulo, uhi = mpc.control_bounds
    for t in 1:N
        u = clamp(u_seq[t], ulo, uhi)
        if prev_u !== nothing && mpc.action_rate_limit !== nothing
            u = clamp(u, prev_u - mpc.action_rate_limit, prev_u + mpc.action_rate_limit)
        end
        if mpc.feasible_control !== nothing
            u = clamp(Float64(mpc.feasible_control(x, u)), ulo, uhi)
        end
        obj += disc * Float64(mpc.stage_reward(x, u))
        x_raw = mpc.dynamics(x, u)
        x = is_scalar ? Float64(x_raw) : Float64.(x_raw)
        states[t + 1] = x
        xv = _as_state_vec(x)
        if mpc.state_floor !== nothing
            for i in eachindex(mpc.state_floor)
                margin = xv[i] - mpc.state_floor[i]
                margin < min_margin && (min_margin = margin)
                if margin < 0.0
                    viol = -margin
                    penalty += mpc.floor_penalty * (viol + viol^2)
                end
            end
        end
        if mpc.state_ceiling !== nothing
            for i in eachindex(mpc.state_ceiling)
                excess = xv[i] - mpc.state_ceiling[i]
                if excess > 0.0
                    penalty += mpc.floor_penalty * (excess + excess^2)
                end
            end
        end
        disc *= mpc.discount
        prev_u = u
    end
    obj += disc * Float64(mpc.terminal_value(x))
    feasible = min_margin >= -1.0e-9 && penalty <= 1.0e-9
    return obj - penalty, obj, states, feasible, min_margin
end

function _mpc_coordinate_refine!(
        u_seq::Vector{Float64}, mpc::EcologicalMPC, x0,
        u_prev::Union{Nothing, Float64}, n_passes::Int
    )
    N = mpc.horizon
    ulo, uhi = mpc.control_bounds
    best_score, _, _, _, _ = _mpc_rollout_score(mpc, x0, u_seq, u_prev)
    invphi = (sqrt(5.0) - 1.0) / 2.0
    invphi2 = (3.0 - sqrt(5.0)) / 2.0
    for pass in 1:n_passes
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
            # Coarse bracket along coordinate t
            orig = u_seq[t]
            nc = 9
            step = (hi - lo) / (nc - 1)
            best_u = orig
            best_s = best_score
            for k in 1:nc
                cand = lo + (k - 1) * step
                u_seq[t] = cand
                sc, _, _, _, _ = _mpc_rollout_score(mpc, x0, u_seq, u_prev)
                if sc > best_s
                    best_s = sc
                    best_u = cand
                end
            end
            # Golden-section refinement around best_u
            left = max(lo, best_u - step)
            right = min(hi, best_u + step)
            h = right - left
            c = left + invphi2 * h
            d = left + invphi * h
            u_seq[t] = c
            fc, _, _, _, _ = _mpc_rollout_score(mpc, x0, u_seq, u_prev)
            u_seq[t] = d
            fd, _, _, _, _ = _mpc_rollout_score(mpc, x0, u_seq, u_prev)
            for _ in 1:18
                h <= 1.0e-7 * max(1.0, abs(left) + abs(right)) && break
                if fc > fd
                    right = d
                    d = c
                    fd = fc
                    h = invphi * h
                    c = left + invphi2 * h
                    u_seq[t] = c
                    fc, _, _, _, _ = _mpc_rollout_score(mpc, x0, u_seq, u_prev)
                else
                    left = c
                    c = d
                    fc = fd
                    h = invphi * h
                    d = left + invphi * h
                    u_seq[t] = d
                    fd, _, _, _, _ = _mpc_rollout_score(mpc, x0, u_seq, u_prev)
                end
            end
            mid = 0.5 * (left + right)
            u_seq[t] = mid
            fmid, _, _, _, _ = _mpc_rollout_score(mpc, x0, u_seq, u_prev)
            if fmid > best_s
                best_s = fmid
                best_u = mid
            end
            u_seq[t] = best_u
            if best_s > best_score + 1.0e-9
                best_score = best_s
                improved = true
            end
        end
        improved || break
    end
    return u_seq, best_score
end

"""
    mpc_action(mpc::EcologicalMPC, x0; u_prev = nothing, n_starts = 5,
               max_passes = 8, state_summary = :mean,
               quantile_level = 0.25) -> NamedTuple

Solve the receding-horizon optimal control problem of `mpc` from current state `x0` (a
scalar, state vector, or [`ParticleState`](@ref)) and return the first-period optimal
control together with the full predicted plan.

When `x0` is a [`ParticleState`](@ref), `state_summary = :mean` uses the posterior mean and
`state_summary = :quantile` uses the precautionary `quantile_level` posterior quantile.

Returns `(; action, control_sequence, predicted_states, objective, penalized_objective,
feasible, min_state_margin)`.
"""
function mpc_action(
        mpc::EcologicalMPC, x0; u_prev::Union{Nothing, Real} = nothing,
        n_starts::Integer = 5, max_passes::Integer = 8, state_summary::Symbol = :mean,
        quantile_level::Real = 0.25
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
    N = mpc.horizon
    ulo, uhi = mpc.control_bounds
    up = u_prev === nothing ? nothing : Float64(u_prev)
    ns = max(2, Int(n_starts))
    best_u = fill(ulo, N)
    best_score = -Inf
    # Multi-start over constant control profiles spanning [u_min, u_max]
    for s in 1:ns
        frac = (s - 1) / (ns - 1)
        u0 = ulo + frac * (uhi - ulo)
        cand = fill(u0, N)
        cand, sc = _mpc_coordinate_refine!(cand, mpc, x_init, up, Int(max_passes))
        if sc > best_score
            best_score = sc
            best_u = copy(cand)
        end
    end
    pen_obj, raw_obj, pred_states, feasible, min_margin = _mpc_rollout_score(
        mpc, x_init,
        best_u, up
    )
    act = clamp(best_u[1], ulo, uhi)
    if up !== nothing && mpc.action_rate_limit !== nothing
        act = clamp(act, up - mpc.action_rate_limit, up + mpc.action_rate_limit)
    end
    if mpc.feasible_control !== nothing
        act = clamp(Float64(mpc.feasible_control(x_init, act)), ulo, uhi)
    end
    return (;
        action = act, control_sequence = best_u, predicted_states = pred_states,
        objective = raw_obj, penalized_objective = pen_obj, feasible,
        min_state_margin = min_margin,
    )
end

struct _ConstPriorSampler
    x0::Vector{Float64}
end
(s::_ConstPriorSampler)(::AbstractRNG) = copy(s.x0)

"""
    simulate_mpc(mpc::EcologicalMPC, x0; steps, true_dynamics = nothing,
                 obs_model = nothing, filter = nothing, prior_sampler = nothing,
                 state_summary = :mean, quantile_level = 0.25,
                 rng = Xoshiro(1)) -> NamedTuple

Run a closed-loop receding-horizon MPC simulation for `steps` periods starting from true
initial state `x0`.

- If `true_dynamics` is omitted, uses `mpc.dynamics(x, u)` deterministically; otherwise
  calls `true_dynamics(x, u, rng)`.
- If `filter::ParticleBeliefFilter` and `obs_model` (`obs_model(x, rng) -> y`) are supplied,
  maintains an online [`ParticleState`](@ref) updated at every step and feeds it to
  [`mpc_action`](@ref).

Returns `(; states, estimates, observations, actions, rewards, discounted_return,
total_return, floor_violations)`.
"""
function simulate_mpc(
        mpc::EcologicalMPC, x0; steps::Integer, true_dynamics = nothing,
        obs_model = nothing,
        filter::Union{Nothing, ParticleBeliefFilter} = nothing,
        prior_sampler = nothing, state_summary::Symbol = :mean,
        quantile_level::Real = 0.25, rng::AbstractRNG = Xoshiro(1)
    )
    steps >= 1 || throw(ArgumentError("steps must be at least 1, got $steps"))
    H = Int(steps)
    is_scalar = x0 isa Real
    x = is_scalar ? Float64(x0) : Float64.(x0)
    states = Vector{typeof(x)}(undef, H + 1)
    estimates = Vector{typeof(x)}(undef, H + 1)
    observations = Vector{Any}(undef, H)
    actions = Vector{Float64}(undef, H)
    rewards = Vector{Float64}(undef, H)
    states[1] = x
    pstate = if filter !== nothing
        sampler = prior_sampler === nothing ? _ConstPriorSampler(_as_state_vec(x)) :
            prior_sampler
        init_particle_filter(filter, sampler; rng)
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
    for t in 1:H
        x_in = pstate === nothing ? x : pstate
        res = mpc_action(mpc, x_in; u_prev, state_summary, quantile_level)
        u = res.action
        actions[t] = u
        r = Float64(mpc.stage_reward(x, u))
        rewards[t] = r
        disc_ret += disc * r
        tot_ret += r
        disc *= mpc.discount
        x_raw = true_dynamics === nothing ? mpc.dynamics(x, u) : true_dynamics(x, u, rng)
        x = is_scalar ? Float64(x_raw) : Float64.(x_raw)
        states[t + 1] = x
        if mpc.state_floor !== nothing
            xv = _as_state_vec(x)
            if any(i -> xv[i] < mpc.state_floor[i] - 1.0e-9, eachindex(mpc.state_floor))
                violations += 1
            end
        end
        if filter !== nothing && pstate !== nothing
            y = obs_model === nothing ? x : obs_model(x, rng)
            observations[t] = y
            ps_next = update_particle_filter(filter, pstate, u, y; rng)
            pstate = ps_next
            m = particle_mean(ps_next)
            estimates[t + 1] = is_scalar ? m[1] : m
        else
            observations[t] = obs_model === nothing ? x : obs_model(x, rng)
            estimates[t + 1] = x
        end
        u_prev = u
    end
    return (;
        states, estimates, observations, actions, rewards,
        discounted_return = disc_ret, total_return = tot_ret, floor_violations = violations,
    )
end
