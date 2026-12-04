# Harvest Control Rules (HCR) and Closed-Loop Management Strategy Evaluation (MSE)
# following Punt et al. (2016, Fish and Fisheries 17:303–334).

# ------------------------------------------------------------------------------
# Harvest Control Rules
# ------------------------------------------------------------------------------

"""
    AbstractHCR

Abstract supertype for ecological and fisheries feedback harvest control rules. Subtypes
implement [`apply_hcr`](@ref): [`ConstantEscapementHCR`](@ref), [`ConstantRateHCR`](@ref),
[`HockeyStickHCR`](@ref), and [`ThresholdTriggerHCR`](@ref).
"""
abstract type AbstractHCR end

"""
    ConstantEscapementHCR(escapement; max_rate = 1.0, min_biomass = 0.0)

Reed (1979) constant-escapement feedback harvest control rule:

    h(B) = min(max_rate ⋅ B, max(0, B - escapement))   if B ≥ min_biomass, else 0.
"""
struct ConstantEscapementHCR <: AbstractHCR
    escapement::Float64
    max_rate::Float64
    min_biomass::Float64
    function ConstantEscapementHCR(
            escapement::Real; max_rate::Real = 1.0,
            min_biomass::Real = 0.0
        )
        (isfinite(escapement) && escapement >= 0.0) ||
            throw(ArgumentError("escapement must be nonnegative and finite, got $escapement"))
        (isfinite(max_rate) && 0.0 <= max_rate <= 1.0) ||
            throw(ArgumentError("max_rate must lie in [0, 1], got $max_rate"))
        (isfinite(min_biomass) && min_biomass >= 0.0) ||
            throw(ArgumentError("min_biomass must be nonnegative, got $min_biomass"))
        return new(Float64(escapement), Float64(max_rate), Float64(min_biomass))
    end
end

"""
    ConstantRateHCR(rate)

Constant exploitation-rate harvest control rule `h(B) = rate ⋅ B` (`0 ≤ rate ≤ 1`), such as
a fixed `F_MSY` fishing mortality rule.
"""
struct ConstantRateHCR <: AbstractHCR
    rate::Float64
    function ConstantRateHCR(rate::Real)
        (isfinite(rate) && 0.0 <= rate <= 1.0) ||
            throw(ArgumentError("rate must lie in [0, 1], got $rate"))
        return new(Float64(rate))
    end
end

"""
    HockeyStickHCR(b_lim, b_pa, f_target; f_min = 0.0)

Canonical ICES / NOAA precautionary hockey-stick harvest control rule:

- `B ≤ b_lim`: exploitation rate `f_min` (typically `0.0`, fishery closure).
- `b_lim < B < b_pa`: linear ramp `f_min + (f_target - f_min) * (B - b_lim) / (b_pa - b_lim)`.
- `B ≥ b_pa`: target exploitation rate `f_target`.

Target catch is `h(B) = F(B) ⋅ B`.
"""
struct HockeyStickHCR <: AbstractHCR
    b_lim::Float64
    b_pa::Float64
    f_target::Float64
    f_min::Float64
    function HockeyStickHCR(b_lim::Real, b_pa::Real, f_target::Real; f_min::Real = 0.0)
        (isfinite(b_lim) && isfinite(b_pa) && 0.0 <= b_lim < b_pa) ||
            throw(ArgumentError("must satisfy 0 <= b_lim < b_pa, got ($b_lim, $b_pa)"))
        (isfinite(f_min) && isfinite(f_target) && 0.0 <= f_min <= f_target <= 1.0) ||
            throw(ArgumentError("must satisfy 0 <= f_min <= f_target <= 1, got ($f_min, $f_target)"))
        return new(Float64(b_lim), Float64(b_pa), Float64(f_target), Float64(f_min))
    end
end

"""
    ThresholdTriggerHCR(threshold, below_action, above_action; mode = :harvest)

Two-regime threshold trigger rule (e.g. conservation culling, emergency moratorium, or
invasive-species suppression):

- When `B < threshold`, prescribes `below_action`; when `B ≥ threshold`, prescribes
  `above_action`.
- `mode = :harvest`: returns absolute removal clamped to `[0, B]`.
- `mode = :rate`: interprets `below_action` and `above_action` as fractions of `B`.
"""
struct ThresholdTriggerHCR <: AbstractHCR
    threshold::Float64
    below_action::Float64
    above_action::Float64
    mode::Symbol
    function ThresholdTriggerHCR(
            threshold::Real, below_action::Real, above_action::Real;
            mode::Symbol = :harvest
        )
        (isfinite(threshold) && threshold >= 0.0) ||
            throw(ArgumentError("threshold must be nonnegative, got $threshold"))
        (isfinite(below_action) && below_action >= 0.0) ||
            throw(ArgumentError("below_action must be nonnegative, got $below_action"))
        (isfinite(above_action) && above_action >= 0.0) ||
            throw(ArgumentError("above_action must be nonnegative, got $above_action"))
        mode in (:harvest, :rate) ||
            throw(ArgumentError("mode must be :harvest or :rate, got :$mode"))
        if mode === :rate && (below_action > 1.0 || above_action > 1.0)
            throw(ArgumentError("with mode = :rate, actions must lie in [0, 1]"))
        end
        return new(Float64(threshold), Float64(below_action), Float64(above_action), mode)
    end
end

"""
    apply_hcr(hcr::AbstractHCR, biomass::Real) -> Float64

Evaluate harvest control rule `hcr` at estimated stock abundance/biomass `biomass`,
returning target catch/removal in `[0, max(0, biomass)]`.
"""
function apply_hcr(hcr::ConstantEscapementHCR, B::Real)
    bf = max(0.0, Float64(B))
    bf < hcr.min_biomass && return 0.0
    return min(hcr.max_rate * bf, max(0.0, bf - hcr.escapement))
end

function apply_hcr(hcr::ConstantRateHCR, B::Real)
    bf = max(0.0, Float64(B))
    return hcr.rate * bf
end

function apply_hcr(hcr::HockeyStickHCR, B::Real)
    bf = max(0.0, Float64(B))
    rate = if bf <= hcr.b_lim
        hcr.f_min
    elseif bf >= hcr.b_pa
        hcr.f_target
    else
        hcr.f_min + (hcr.f_target - hcr.f_min) * (bf - hcr.b_lim) / (hcr.b_pa - hcr.b_lim)
    end
    return rate * bf
end

function apply_hcr(hcr::ThresholdTriggerHCR, B::Real)
    bf = max(0.0, Float64(B))
    val = bf < hcr.threshold ? hcr.below_action : hcr.above_action
    return hcr.mode === :rate ? val * bf : min(bf, val)
end

# ------------------------------------------------------------------------------
# Closed-Loop Management Strategy Evaluation (MSE)
# ------------------------------------------------------------------------------

_default_biomass(x::Real) = Float64(x)
_default_biomass(x::AbstractArray{<:Real}) = Float64(sum(x))
_default_biomass(x::Tuple) = Float64(sum(Float64(v) for v in x))

"""
    OperatingModel(; name = :operating_model, step, initial_state, params = (;),
                     model_weights = nothing, b_msy = 1.0, b_lim = 0.2,
                     collapse_threshold = 0.1 * b_msy, biomass_fn = nothing)

True biological and fishery operating model for closed-loop Management Strategy Evaluation
(Punt et al. 2016).

- `step(state, realized_catch, params, rng) -> next_state`: advances the true ecological
  state by one management period under realized removal `realized_catch`.
- `initial_state`: initial true state (scalar, vector, or callable `rng -> state`).
- `params`: a single parameter container (e.g. `NamedTuple`) OR a vector of competing
  parameter sets representing structural uncertainty, weighted by `model_weights` (default
  uniform).
- `b_msy`, `b_lim`, `collapse_threshold`: biological reference points used for Kobe and
  conservation risk metrics (`p_above_bmsy`, `p_below_blim`, `collapse_probability`).
- `biomass_fn(state) -> Float64`: extracts scalar stock biomass from `state` (defaults to
  identity for scalars and `sum` for vectors/arrays).
"""
struct OperatingModel{F, I, P, B}
    name::Symbol
    step::F
    initial_state::I
    params::P
    model_weights::Vector{Float64}
    b_msy::Float64
    b_lim::Float64
    collapse_threshold::Float64
    biomass_fn::B
end

function OperatingModel(;
        name::Symbol = :operating_model, step, initial_state, params = (;),
        model_weights::Union{Nothing, AbstractVector{<:Real}} = nothing,
        b_msy::Real = 1.0, b_lim::Real = 0.2,
        collapse_threshold::Real = 0.1 * Float64(b_msy), biomass_fn = nothing
    )
    (isfinite(b_msy) && b_msy > 0.0) ||
        throw(ArgumentError("b_msy must be positive and finite, got $b_msy"))
    (isfinite(b_lim) && b_lim >= 0.0) ||
        throw(ArgumentError("b_lim must be nonnegative and finite, got $b_lim"))
    (isfinite(collapse_threshold) && collapse_threshold >= 0.0) ||
        throw(ArgumentError("collapse_threshold must be nonnegative, got $collapse_threshold"))
    n_models = params isa AbstractVector ? length(params) : 1
    n_models >= 1 || throw(ArgumentError("params vector must not be empty"))
    w = if model_weights === nothing
        fill(1.0 / n_models, n_models)
    else
        length(model_weights) == n_models ||
            throw(ArgumentError("model_weights length $(length(model_weights)) != $n_models"))
        all(x -> isfinite(x) && x >= 0.0, model_weights) && sum(model_weights) > 0.0 ||
            throw(ArgumentError("model_weights must be nonnegative with positive sum"))
        Float64.(model_weights) ./ sum(Float64, model_weights)
    end
    bf = biomass_fn === nothing ? _default_biomass : biomass_fn
    return OperatingModel(
        name, step, initial_state, params, w, Float64(b_msy),
        Float64(b_lim), Float64(collapse_threshold), bf
    )
end

struct _LognormalObs
    sigma::Float64
    bias::Float64
    min_obs::Float64
end
function (o::_LognormalObs)(biomass::Float64, rng::AbstractRNG)
    if o.sigma <= 0.0
        return max(o.min_obs, o.bias * biomass)
    end
    z = randn(rng)
    return max(o.min_obs, o.bias * biomass * exp(o.sigma * z - 0.5 * o.sigma^2))
end

"""
    ObservationErrorModel(observe)
    ObservationErrorModel(; cv = 0.2, bias = 1.0, min_obs = 1e-6)

Imperfect ecological survey / stock-assessment observation model mapping true biomass
`B_true` to observed estimate `B_obs`.

The keyword constructor applies multiplicative mean-corrected lognormal noise with
coefficient of variation `cv` and multiplicative systematic bias `bias`:
`B_obs = max(min_obs, bias ⋅ B_true ⋅ exp(σ Z - σ²/2))` where `σ = √log(1 + cv²)`.
"""
struct ObservationErrorModel{F}
    observe::F
    cv::Float64
    bias::Float64
end

function ObservationErrorModel(observe::F) where {F}
    return ObservationErrorModel{F}(observe, NaN, NaN)
end

function ObservationErrorModel(; cv::Real = 0.2, bias::Real = 1.0, min_obs::Real = 1.0e-6)
    (isfinite(cv) && cv >= 0.0) || throw(ArgumentError("cv must be nonnegative, got $cv"))
    (isfinite(bias) && bias > 0.0) ||
        throw(ArgumentError("bias must be positive, got $bias"))
    (isfinite(min_obs) && min_obs >= 0.0) ||
        throw(ArgumentError("min_obs must be nonnegative, got $min_obs"))
    sigma = cv == 0.0 ? 0.0 : sqrt(log(1.0 + Float64(cv)^2))
    fn = _LognormalObs(sigma, Float64(bias), Float64(min_obs))
    return ObservationErrorModel(fn, Float64(cv), Float64(bias))
end

struct _LognormalImpl
    sigma::Float64
    bias::Float64
    max_fraction::Float64
end
function (im::_LognormalImpl)(
        target_catch::Float64, true_biomass::Float64,
        rng::AbstractRNG
    )
    tc = max(0.0, target_catch)
    tb = max(0.0, true_biomass)
    raw = if im.sigma <= 0.0
        im.bias * tc
    else
        z = randn(rng)
        im.bias * tc * exp(im.sigma * z - 0.5 * im.sigma^2)
    end
    return clamp(raw, 0.0, im.max_fraction * tb)
end

"""
    ImplementationErrorModel(implement)
    ImplementationErrorModel(; cv = 0.1, bias = 1.0, max_fraction = 0.95)

Implementation error model mapping advised catch `C_target` and true biomass `B_true` to
realised catch `C_real` (accounting for quota overages, discards, or compliance noise).

The keyword constructor applies multiplicative lognormal error clamped to
`[0, max_fraction ⋅ B_true]`.
"""
struct ImplementationErrorModel{F}
    implement::F
    cv::Float64
    bias::Float64
    max_fraction::Float64
end

function ImplementationErrorModel(implement::F) where {F}
    return ImplementationErrorModel{F}(implement, NaN, NaN, 1.0)
end

function ImplementationErrorModel(; cv::Real = 0.1, bias::Real = 1.0, max_fraction::Real = 0.95)
    (isfinite(cv) && cv >= 0.0) || throw(ArgumentError("cv must be nonnegative, got $cv"))
    (isfinite(bias) && bias > 0.0) ||
        throw(ArgumentError("bias must be positive, got $bias"))
    (isfinite(max_fraction) && 0.0 <= max_fraction <= 1.0) ||
        throw(ArgumentError("max_fraction must lie in [0, 1], got $max_fraction"))
    sigma = cv == 0.0 ? 0.0 : sqrt(log(1.0 + Float64(cv)^2))
    fn = _LognormalImpl(sigma, Float64(bias), Float64(max_fraction))
    return ImplementationErrorModel(fn, Float64(cv), Float64(bias), Float64(max_fraction))
end

"""
    MPCProcedure(mpc; filter = nothing, prior_sampler = nothing,
                 state_summary = :mean, quantile_level = 0.25,
                 action_to_catch = nothing)

Management procedure wrapper coupling an [`EcologicalMPC`](@ref) controller (and optional
online [`ParticleBeliefFilter`](@ref)) into closed-loop [`run_mse`](@ref) evaluation.

By default, `mpc_action`'s control `u` is interpreted directly as target catch (or supply
`action_to_catch(u, obs_or_est) -> catch`, e.g. `(F, B) -> F * B` when MPC optimises
exploitation rate `F`).
"""
struct MPCProcedure{M <: EcologicalMPC, PF, PS, AC}
    mpc::M
    filter::PF
    prior_sampler::PS
    state_summary::Symbol
    quantile_level::Float64
    action_to_catch::AC
end

function MPCProcedure(
        mpc::EcologicalMPC;
        filter::Union{Nothing, ParticleBeliefFilter} = nothing,
        prior_sampler = nothing, state_summary::Symbol = :mean,
        quantile_level::Real = 0.25, action_to_catch = nothing
    )
    state_summary in (:mean, :quantile) ||
        throw(ArgumentError("state_summary must be :mean or :quantile"))
    return MPCProcedure(
        mpc, filter, prior_sampler, state_summary, Float64(quantile_level),
        action_to_catch
    )
end

"""
    POMDPProcedure(pomdp, policy, b0, obs_discretizer, action_to_catch)

Management procedure wrapper coupling a discrete [`EcologicalPOMDP`](@ref) and
[`AlphaVectorPolicy`](@ref) into continuous closed-loop [`run_mse`](@ref) evaluation.

- `obs_discretizer(obs) -> Symbol` (or `Int`): maps continuous MSE observation to a discrete
  POMDP observation label/index.
- `action_to_catch(action_symbol, obs) -> Float64`: maps chosen POMDP action label to target
  catch.
"""
struct POMDPProcedure{P <: EcologicalPOMDP, Pol <: AlphaVectorPolicy, OD, AC}
    pomdp::P
    policy::Pol
    b0::Vector{Float64}
    obs_discretizer::OD
    action_to_catch::AC
end

function POMDPProcedure(
        pomdp::EcologicalPOMDP, policy::AlphaVectorPolicy,
        b0::AbstractVector{<:Real}, obs_discretizer, action_to_catch
    )
    _check_probability_vector(b0, n_states(pomdp), "b0", POMDPDomainError)
    return POMDPProcedure(pomdp, policy, Float64.(b0), obs_discretizer, action_to_catch)
end

"""
    MSEResult

Closed-loop Management Strategy Evaluation results returned by [`run_mse`](@ref).

Fields:
- `procedure_name::Symbol`, `om_name::Symbol`
- `horizon::Int`, `n_replicates::Int`
- `biomass::Matrix{Float64}`: `(n_replicates, horizon + 1)` true biomass trajectories.
- `catches::Matrix{Float64}`: `(n_replicates, horizon)` realised catches.
- `observations::Matrix{Float64}`: `(n_replicates, horizon)` observed abundance indices.
- `mean_yield::Float64`, `yield_se::Float64`: mean annual catch and Monte Carlo SE across
  replicates (kept separate, never folded together).
- `aav::Float64`: Average Annual Variability of catch (Punt et al. 2016).
- `p_above_bmsy::Float64`: proportion of replicate-years with `B_t ≥ b_msy`.
- `p_below_blim::Float64`: proportion of replicate-years with `B_t < b_lim`.
- `collapse_probability::Float64`: proportion of replicates ever falling below
  `collapse_threshold`.
- `terminal_biomass::Float64`, `terminal_biomass_se::Float64`: mean terminal biomass `B_H`
  and its Monte Carlo SE.
- `resilience_trajectories::Union{Nothing, Matrix{Float64}}`: `(n_replicates, horizon)`
  latent resilience trajectories when `resilience_fn` is passed to [`run_mse`](@ref), or
  `nothing` otherwise.
- `guardrail_threshold::Float64`, `guardrail_min_prob::Float64`: Safe Minimum Standard
  threshold and minimum required satisfaction probability.
- `guardrail_satisfaction_prob::Union{Nothing, Float64}`: empirical fraction of
  replicate-periods meeting `resilience ≥ guardrail_threshold`, or `nothing` when
  `resilience_fn === nothing`.
- `coerced_resilience_flag::Bool`: `true` iff `resilience_fn` was supplied and
  `guardrail_satisfaction_prob < guardrail_min_prob`.
"""
struct MSEResult
    procedure_name::Symbol
    om_name::Symbol
    horizon::Int
    n_replicates::Int
    biomass::Matrix{Float64}
    catches::Matrix{Float64}
    observations::Matrix{Float64}
    mean_yield::Float64
    yield_se::Float64
    aav::Float64
    p_above_bmsy::Float64
    p_below_blim::Float64
    collapse_probability::Float64
    terminal_biomass::Float64
    terminal_biomass_se::Float64
    replicate_yields::Vector{Float64}
    replicate_aavs::Vector{Float64}
    replicate_p_above_bmsy::Vector{Float64}
    replicate_p_below_blim::Vector{Float64}
    replicate_collapsed::BitVector
    replicate_terminal_biomass::Vector{Float64}
    replicate_model_index::Vector{Int}
    resilience_trajectories::Union{Nothing, Matrix{Float64}}
    guardrail_threshold::Float64
    guardrail_min_prob::Float64
    guardrail_satisfaction_prob::Union{Nothing, Float64}
    coerced_resilience_flag::Bool
end

function MSEResult(
        procedure_name::Symbol, om_name::Symbol, horizon::Int, n_replicates::Int,
        biomass::Matrix{Float64}, catches::Matrix{Float64}, observations::Matrix{Float64},
        mean_yield::Float64, yield_se::Float64, aav::Float64,
        p_above_bmsy::Float64, p_below_blim::Float64, collapse_probability::Float64,
        terminal_biomass::Float64, terminal_biomass_se::Float64,
        replicate_yields::Vector{Float64}, replicate_aavs::Vector{Float64},
        replicate_p_above_bmsy::Vector{Float64}, replicate_p_below_blim::Vector{Float64},
        replicate_collapsed::BitVector, replicate_terminal_biomass::Vector{Float64},
        replicate_model_index::Vector{Int}
    )
    return MSEResult(
        procedure_name, om_name, horizon, n_replicates,
        biomass, catches, observations,
        mean_yield, yield_se, aav,
        p_above_bmsy, p_below_blim, collapse_probability,
        terminal_biomass, terminal_biomass_se,
        replicate_yields, replicate_aavs,
        replicate_p_above_bmsy, replicate_p_below_blim,
        replicate_collapsed, replicate_terminal_biomass,
        replicate_model_index,
        nothing, 0.0, 0.8, nothing, false
    )
end

"""
    mse_resilience_summary(r::MSEResult) -> NamedTuple

Summarise latent-resilience guardrail tracking for an [`MSEResult`](@ref).

When `r` was produced without `resilience_fn`, returns `(; tracked = false, ...)` with
`nothing` for trajectory metrics and `coerced_resilience_flag = false`. When
`resilience_fn` was provided to [`run_mse`](@ref), returns `(; tracked = true,
procedure_name, om_name, guardrail_threshold, guardrail_min_prob,
guardrail_satisfaction_prob, guardrail_breach_prob, coerced_resilience_flag,
mean_resilience, min_resilience, terminal_resilience, mean_resilience_trajectory,
step_satisfaction_probs, replicate_satisfaction_probs, replicate_any_breach_prob)`.
"""
function mse_resilience_summary(r::MSEResult)
    R = r.resilience_trajectories
    if R === nothing
        return (;
            tracked = false,
            procedure_name = r.procedure_name,
            om_name = r.om_name,
            guardrail_threshold = r.guardrail_threshold,
            guardrail_min_prob = r.guardrail_min_prob,
            guardrail_satisfaction_prob = nothing,
            guardrail_breach_prob = nothing,
            coerced_resilience_flag = false,
            mean_resilience = nothing,
            min_resilience = nothing,
            terminal_resilience = nothing,
            mean_resilience_trajectory = nothing,
            step_satisfaction_probs = nothing,
            replicate_satisfaction_probs = nothing,
            replicate_any_breach_prob = nothing,
        )
    end
    τ = r.guardrail_threshold
    sat = r.guardrail_satisfaction_prob === nothing ?
        Float64(mean(v -> v >= τ, R)) : r.guardrail_satisfaction_prob
    nr, nt = size(R)
    step_sat = Vector{Float64}(undef, nt)
    for t in 1:nt
        cnt = 0
        for i in 1:nr
            R[i, t] >= τ && (cnt += 1)
        end
        step_sat[t] = cnt / nr
    end
    rep_sat = Vector{Float64}(undef, nr)
    any_breach_cnt = 0
    for i in 1:nr
        cnt = 0
        breached = false
        for t in 1:nt
            if R[i, t] >= τ
                cnt += 1
            else
                breached = true
            end
        end
        rep_sat[i] = cnt / nt
        breached && (any_breach_cnt += 1)
    end
    return (;
        tracked = true,
        procedure_name = r.procedure_name,
        om_name = r.om_name,
        guardrail_threshold = τ,
        guardrail_min_prob = r.guardrail_min_prob,
        guardrail_satisfaction_prob = sat,
        guardrail_breach_prob = 1.0 - sat,
        coerced_resilience_flag = r.coerced_resilience_flag,
        mean_resilience = Float64(mean(R)),
        min_resilience = Float64(minimum(R)),
        terminal_resilience = Float64(mean(view(R, :, nt))),
        mean_resilience_trajectory = vec(mean(R; dims = 1)),
        step_satisfaction_probs = step_sat,
        replicate_satisfaction_probs = rep_sat,
        replicate_any_breach_prob = any_breach_cnt / nr,
    )
end

"""
    mean_biomass_trajectory(r::MSEResult) -> Vector{Float64}

Return the length-`(r.horizon + 1)` mean true biomass trajectory across all MSE replicates
for time steps `t = 0, 1, …, r.horizon` (averaging `r.biomass` across replicates, `dims = 1`).
"""
function mean_biomass_trajectory(r::MSEResult)
    return vec(mean(r.biomass; dims = 1))
end

"""
    mean_catch_trajectory(r::MSEResult) -> Vector{Float64}

Return the length-`r.horizon` mean realised catch trajectory across all MSE replicates for
periods `t = 1, …, r.horizon` (averaging `r.catches` across replicates, `dims = 1`).
"""
function mean_catch_trajectory(r::MSEResult)
    return vec(mean(r.catches; dims = 1))
end

"""
    biomass_quantiles(r::MSEResult, qs::AbstractVector{<:Real}) -> Matrix{Float64}

Compute empirical biomass quantiles across all MSE replicates at every time step
`t = 0, 1, …, r.horizon`.

Returns a `(length(qs), r.horizon + 1)` matrix `Q` whose row `k` (`Q[k, :]`) is the
`qs[k]`-quantile trajectory over time (matching the column time axis of `r.biomass`).
Throws `ArgumentError` if `qs` is empty or any entry lies outside `[0, 1]`.
"""
function biomass_quantiles(r::MSEResult, qs::AbstractVector{<:Real})
    isempty(qs) && throw(ArgumentError("qs must be non-empty"))
    qvec = Vector{Float64}(undef, length(qs))
    for (k, q) in enumerate(qs)
        qf = Float64(q)
        (isfinite(qf) && 0.0 <= qf <= 1.0) ||
            throw(ArgumentError("quantiles must lie in [0, 1], got $q"))
        qvec[k] = qf
    end
    T = size(r.biomass, 2)
    out = Matrix{Float64}(undef, length(qvec), T)
    for t in 1:T
        col = view(r.biomass, :, t)
        for k in eachindex(qvec)
            out[k, t] = Float64(quantile(col, qvec[k]))
        end
    end
    return out
end

"""
    MSEComparison

Side-by-side comparison of multiple management procedures evaluated on the same
[`OperatingModel`](@ref) under Common Random Numbers (CRN), returned by
[`compare_procedures`](@ref). Implements the `Tables.jl` row interface.
"""
struct MSEComparison
    om_name::Symbol
    horizon::Int
    n_replicates::Int
    results::Vector{MSEResult}
end

struct _MPState
    pstate::Union{Nothing, ParticleState}
    belief::Union{Nothing, Vector{Float64}}
    u_prev::Union{Nothing, Float64}
    last_action::Union{Nothing, Symbol}
end

function _init_mp_state(proc, first_obs::Float64, rng::AbstractRNG)
    if proc isa MPCProcedure && proc.filter !== nothing
        sampler = proc.prior_sampler === nothing ?
            (r -> Float64[max(1.0e-6, first_obs * exp(0.15 * randn(r)))]) :
            proc.prior_sampler
        ps = init_particle_filter(proc.filter, sampler; rng)
        return _MPState(ps, nothing, nothing, nothing)
    elseif proc isa POMDPProcedure
        return _MPState(nothing, copy(proc.b0), nothing, nothing)
    end
    return _MPState(nothing, nothing, nothing, nothing)
end

function _step_procedure(
        proc::AbstractHCR, obs::Float64, ::Int, st::_MPState,
        ::AbstractRNG
    )
    return apply_hcr(proc, obs), st
end

function _step_procedure(
        proc::EcologicalMPC, obs::Float64, ::Int, st::_MPState,
        ::AbstractRNG
    )
    res = mpc_action(proc, obs; u_prev = st.u_prev)
    return max(0.0, res.action), _MPState(nothing, nothing, res.action, nothing)
end

function _step_procedure(
        proc::MPCProcedure, obs::Float64, t::Int, st::_MPState,
        rng::AbstractRNG
    )
    ps = st.pstate
    if proc.filter !== nothing
        if t > 1 && ps !== nothing && st.u_prev !== nothing
            ps = update_particle_filter(proc.filter, ps, st.u_prev, obs; rng)
        end
    end
    x_in = ps === nothing ? obs : ps
    res = mpc_action(
        proc.mpc, x_in; u_prev = st.u_prev, state_summary = proc.state_summary,
        quantile_level = proc.quantile_level
    )
    est = ps === nothing ? obs : particle_mean(ps)[1]
    catch_target = proc.action_to_catch === nothing ? max(0.0, res.action) :
        max(0.0, Float64(proc.action_to_catch(res.action, est)))
    return catch_target, _MPState(ps, nothing, res.action, nothing)
end

function _step_procedure(
        proc::POMDPProcedure, obs::Float64, t::Int, st::_MPState,
        ::AbstractRNG
    )
    b = st.belief::Vector{Float64}
    if t > 1 && st.last_action !== nothing
        disc_o = proc.obs_discretizer(obs)
        b_next, p = belief_update(proc.pomdp, b, st.last_action, disc_o)
        b = p > 0.0 ? b_next : b
    end
    act = alpha_action(proc.policy, b)
    c = max(0.0, Float64(proc.action_to_catch(act, obs)))
    return c, _MPState(nothing, b, nothing, act)
end

function _step_procedure(
        proc::Function, obs::Float64, t::Int, st::_MPState,
        rng::AbstractRNG
    )
    c = Float64(proc(obs, t, rng))
    return max(0.0, c), st
end

function _default_proc_name(proc)
    proc isa ConstantEscapementHCR && return :ConstantEscapementHCR
    proc isa ConstantRateHCR && return :ConstantRateHCR
    proc isa HockeyStickHCR && return :HockeyStickHCR
    proc isa ThresholdTriggerHCR && return :ThresholdTriggerHCR
    proc isa EcologicalMPC && return :EcologicalMPC
    proc isa MPCProcedure && return :MPCProcedure
    proc isa POMDPProcedure && return :POMDPProcedure
    return :CustomProcedure
end

function _eval_mse_resilience(f, state_pre, state_post, real_catch::Float64, p)
    if applicable(f, state_pre, real_catch, p)
        return Float64(f(state_pre, real_catch, p))
    elseif applicable(f, state_pre, real_catch)
        return Float64(f(state_pre, real_catch))
    else
        return Float64(f(state_post))
    end
end

function _run_single_mse_replicate_core(
        om::OperatingModel, procedure,
        obs_model::ObservationErrorModel,
        impl_model::ImplementationErrorModel, horizon::Int,
        rep_seed::UInt64, resilience_fn
    )
    # Split independent RNG streams so OM process noise, obs noise, impl noise, and MP
    # stay CRN-aligned across procedures!
    rng_model = Xoshiro(rep_seed)
    rng_obs = Xoshiro(rep_seed ⊻ 0x9e3779b97f4a7c15)
    rng_impl = Xoshiro(rep_seed ⊻ 0xbf58476d1ce4e5b9)
    rng_mp = Xoshiro(rep_seed ⊻ 0x94d049bb133111eb)

    model_idx = om.params isa AbstractVector ?
        _sample_categorical(om.model_weights, rng_model) : 1
    p = om.params isa AbstractVector ? om.params[model_idx] : om.params
    state = om.initial_state isa Function ? om.initial_state(rng_model) :
        deepcopy(om.initial_state)

    B_traj = Vector{Float64}(undef, horizon + 1)
    C_traj = Vector{Float64}(undef, horizon)
    O_traj = Vector{Float64}(undef, horizon)
    R_traj = resilience_fn === nothing ? nothing : Vector{Float64}(undef, horizon)
    B_traj[1] = Float64(om.biomass_fn(state))

    obs1 = Float64(obs_model.observe(B_traj[1], rng_obs))
    mp_state = _init_mp_state(procedure, obs1, rng_mp)

    for t in 1:horizon
        obs = t == 1 ? obs1 : Float64(obs_model.observe(B_traj[t], rng_obs))
        O_traj[t] = obs
        target_catch, mp_state = _step_procedure(procedure, obs, t, mp_state, rng_mp)
        real_catch = Float64(impl_model.implement(target_catch, B_traj[t], rng_impl))
        C_traj[t] = real_catch
        state_prev = state
        state = om.step(state_prev, real_catch, p, rng_model)
        B_traj[t + 1] = max(0.0, Float64(om.biomass_fn(state)))
        if resilience_fn !== nothing && R_traj !== nothing
            R_traj[t] = _eval_mse_resilience(resilience_fn, state_prev, state, real_catch, p)
        end
    end
    return B_traj, C_traj, O_traj, model_idx, R_traj
end

function _run_single_mse_replicate(
        om::OperatingModel, procedure,
        obs_model::ObservationErrorModel,
        impl_model::ImplementationErrorModel, horizon::Int,
        rep_seed::UInt64
    )
    B_traj, C_traj, O_traj, model_idx, _ = _run_single_mse_replicate_core(
        om, procedure, obs_model, impl_model, horizon, rep_seed, nothing
    )
    return B_traj, C_traj, O_traj, model_idx
end

function _compute_aav(catches::AbstractVector{Float64})
    H = length(catches)
    H <= 1 && return 0.0
    m = mean(catches)
    m <= 1.0e-12 && return 0.0
    num = 0.0
    @inbounds for t in 2:H
        num += abs(catches[t] - catches[t - 1])
    end
    return (num / (H - 1)) / m
end

"""
    run_mse(om::OperatingModel, procedure;
            obs_model = ObservationErrorModel(; cv = 0.0),
            impl_model = ImplementationErrorModel(; cv = 0.0),
            horizon = 30, n_replicates = 100,
            procedure_name = nothing, seed = 1,
            resilience_fn = nothing, guardrail_threshold = 0.0,
            guardrail_min_prob = 0.8) -> MSEResult

Execute closed-loop Management Strategy Evaluation coupling `om` → `obs_model` → `procedure`
→ `impl_model` → `om` over `n_replicates` replicates of length `horizon` using seeded
`Random.Xoshiro` streams (Common Random Numbers per replicate).

`procedure` may be any [`AbstractHCR`](@ref), an [`EcologicalMPC`](@ref), an
[`MPCProcedure`](@ref), a [`POMDPProcedure`](@ref), or a callable `(obs, t, rng) -> catch`.

Optionally supply `resilience_fn` to track a latent ecological resilience metric alongside
closed-loop biomass and catch without altering the CRN simulation streams:
- `resilience_fn(state, realized_catch, params) -> Real` (or 2-arg `(state, realized_catch)`
  evaluated on pre-step state and realised catch, or 1-arg `(next_state,)` evaluated on the
  post-step state).
- `guardrail_threshold`: minimum acceptable resilience threshold `τ` (default `0.0`).
- `guardrail_min_prob`: minimum required empirical satisfaction probability `c ∈ [0, 1]`
  (default `0.8`); sets `coerced_resilience_flag = true` on the returned [`MSEResult`](@ref)
  whenever `guardrail_satisfaction_prob < guardrail_min_prob`.
"""
function run_mse(
        om::OperatingModel, procedure;
        obs_model::ObservationErrorModel = ObservationErrorModel(; cv = 0.0),
        impl_model::ImplementationErrorModel = ImplementationErrorModel(; cv = 0.0),
        horizon::Integer = 30, n_replicates::Integer = 100,
        procedure_name::Union{Nothing, Symbol} = nothing, seed::Integer = 1,
        resilience_fn = nothing,
        guardrail_threshold::Real = 0.0,
        guardrail_min_prob::Real = 0.8
    )
    horizon >= 1 || throw(ArgumentError("horizon must be at least 1, got $horizon"))
    n_replicates >= 1 ||
        throw(ArgumentError("n_replicates must be at least 1, got $n_replicates"))
    isfinite(guardrail_threshold) ||
        throw(ArgumentError("guardrail_threshold must be finite, got $guardrail_threshold"))
    (isfinite(guardrail_min_prob) && 0.0 <= guardrail_min_prob <= 1.0) ||
        throw(ArgumentError("guardrail_min_prob must lie in [0, 1], got $guardrail_min_prob"))
    H, R = Int(horizon), Int(n_replicates)
    τ = Float64(guardrail_threshold)
    c_min = Float64(guardrail_min_prob)
    pname = procedure_name === nothing ? _default_proc_name(procedure) : procedure_name
    B = Matrix{Float64}(undef, R, H + 1)
    C = Matrix{Float64}(undef, R, H)
    O = Matrix{Float64}(undef, R, H)
    R_mat = resilience_fn === nothing ? nothing : Matrix{Float64}(undef, R, H)
    rep_yields = Vector{Float64}(undef, R)
    rep_aavs = Vector{Float64}(undef, R)
    rep_above = Vector{Float64}(undef, R)
    rep_below = Vector{Float64}(undef, R)
    rep_coll = BitVector(undef, R)
    rep_term = Vector{Float64}(undef, R)
    rep_midx = Vector{Int}(undef, R)

    base_seed = UInt64(mod(seed, typemax(Int64)))
    for r in 1:R
        rep_seed = hash((base_seed, UInt64(r)))
        bt, ct, ot, midx, rt = _run_single_mse_replicate_core(
            om, procedure, obs_model, impl_model, H, rep_seed, resilience_fn
        )
        B[r, :] = bt
        C[r, :] = ct
        O[r, :] = ot
        if R_mat !== nothing && rt !== nothing
            R_mat[r, :] = rt
        end
        rep_yields[r] = mean(ct)
        rep_aavs[r] = _compute_aav(ct)
        b_post = view(bt, 2:(H + 1))
        rep_above[r] = mean(b -> b >= om.b_msy, b_post)
        rep_below[r] = mean(b -> b < om.b_lim, b_post)
        rep_coll[r] = any(b -> b < om.collapse_threshold, b_post)
        rep_term[r] = bt[H + 1]
        rep_midx[r] = midx
    end
    my = mean(rep_yields)
    yse = R > 1 ? std(rep_yields) / sqrt(R) : 0.0
    tb = mean(rep_term)
    tbse = R > 1 ? std(rep_term) / sqrt(R) : 0.0
    sat_prob = if R_mat === nothing
        nothing
    else
        ok_cnt = 0
        for v in R_mat
            v >= τ && (ok_cnt += 1)
        end
        ok_cnt / length(R_mat)
    end
    coerced = sat_prob !== nothing && sat_prob < c_min - 1.0e-12
    return MSEResult(
        pname, om.name, H, R, B, C, O, my, yse, mean(rep_aavs),
        mean(rep_above),
        mean(rep_below), mean(rep_coll), tb, tbse, rep_yields, rep_aavs,
        rep_above, rep_below, rep_coll, rep_term, rep_midx,
        R_mat, τ, c_min, sat_prob, coerced
    )
end

"""
    compare_procedures(om::OperatingModel, procedures; kwargs...) -> MSEComparison

Evaluate multiple management procedures side by side on `om` under identical Common Random
Numbers replicate seeds (`kwargs...` forwarded to [`run_mse`](@ref)).

`procedures` may be a vector of `name => procedure` pairs, a `NamedTuple`, an `AbstractDict`,
or a vector of procedures.
"""
function compare_procedures(
        om::OperatingModel, procedures; horizon::Integer = 30,
        n_replicates::Integer = 100, kwargs...
    )
    items = if procedures isa NamedTuple || procedures isa AbstractDict ||
            (
            procedures isa AbstractVector && !isempty(procedures) &&
                first(procedures) isa Pair
        )
        Pair{Symbol, Any}[Symbol(k) => v for (k, v) in _named_pairs(procedures)]
    elseif procedures isa AbstractVector
        Pair{Symbol, Any}[
            Symbol(_default_proc_name(p), :_, i) => p
                for (i, p) in enumerate(procedures)
        ]
    else
        throw(
            ArgumentError(
                "procedures must be a collection of name => procedure pairs, " *
                    "NamedTuple, or vector"
            )
        )
    end
    isempty(items) && throw(ArgumentError("procedures must not be empty"))
    results = MSEResult[
        run_mse(
            om, proc; horizon, n_replicates, procedure_name = name,
            kwargs...
        ) for (name, proc) in items
    ]
    return MSEComparison(om.name, Int(horizon), Int(n_replicates), results)
end
