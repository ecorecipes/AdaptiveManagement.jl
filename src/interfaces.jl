# Ecosystem interfaces: EcologicalInterfaces adapter verbs, Tables.jl row tables,
# extension stubs, and tabular plain/Markdown/HTML Base.show displays.

# ------------------------------------------------------------------------------
# EcologicalInterfaces Adapter Verbs
# ------------------------------------------------------------------------------

"""
    ManagedOperatingModel(om, procedure; obs_model, impl_model, horizon)

Immutable pairing of an [`OperatingModel`](@ref) with a management procedure produced by
[`apply_action`](@ref), ready for single-replicate execution via [`simulate`](@ref) and
metric extraction via [`outcome`](@ref).
"""
struct ManagedOperatingModel{
        OM <: OperatingModel, P, O <: ObservationErrorModel,
        I <: ImplementationErrorModel,
    }
    om::OM
    procedure::P
    obs_model::O
    impl_model::I
    horizon::Int
end

"""
    MSEReplicateTrajectory

Single-replicate closed-loop trajectory returned by [`simulate`](@ref) on a
[`ManagedOperatingModel`](@ref), consumed by [`outcome`](@ref).
"""
struct MSEReplicateTrajectory
    om_name::Symbol
    procedure_name::Symbol
    biomass::Vector{Float64}
    catches::Vector{Float64}
    observations::Vector{Float64}
    model_index::Int
    b_msy::Float64
    b_lim::Float64
    collapse_threshold::Float64
end

function _update_om_params(p::NamedTuple, nt::NamedTuple)
    return merge(p, nt)
end
function _update_om_params(p::AbstractDict, nt::NamedTuple)
    q = copy(p)
    for (k, v) in pairs(nt)
        q[keytype(q) === String ? string(k) : k] = v
    end
    return q
end
function _update_om_params(p::AbstractVector, nt::NamedTuple)
    if haskey(nt, :model_index)
        idx = Int(nt.model_index)
        1 <= idx <= length(p) ||
            throw(ArgumentError("model_index $idx out of bounds 1:$(length(p))"))
        return p[idx]
    end
    return [_update_om_params(elem, nt) for elem in p]
end
_update_om_params(::Any, nt::NamedTuple) = nt

function with_parameters(om::OperatingModel, θ)
    nt = NamedTuple(θ)
    new_params = _update_om_params(om.params, nt)
    n_models = new_params isa AbstractVector ? length(new_params) : 1
    weights = n_models == length(om.model_weights) ? copy(om.model_weights) :
        fill(1.0 / n_models, n_models)
    return OperatingModel(
        om.name, om.step, om.initial_state, new_params, weights,
        om.b_msy, om.b_lim, om.collapse_threshold, om.biomass_fn
    )
end

function with_parameters(mom::ManagedOperatingModel, θ)
    return ManagedOperatingModel(
        with_parameters(mom.om, θ), mom.procedure, mom.obs_model,
        mom.impl_model, mom.horizon
    )
end

function apply_action(om::OperatingModel, ::NoIntervention)
    return ManagedOperatingModel(
        om, ConstantRateHCR(0.0), ObservationErrorModel(; cv = 0.0),
        ImplementationErrorModel(; cv = 0.0), 30
    )
end

function apply_action(om::OperatingModel, action)
    if action isa NamedTuple
        proc = get(action, :procedure, ConstantRateHCR(0.0))
        obs = get(action, :obs_model, ObservationErrorModel(; cv = 0.0))
        impl = get(action, :impl_model, ImplementationErrorModel(; cv = 0.0))
        h = Int(get(action, :horizon, 30))
        return ManagedOperatingModel(om, proc, obs, impl, h)
    end
    return ManagedOperatingModel(
        om, action, ObservationErrorModel(; cv = 0.0),
        ImplementationErrorModel(; cv = 0.0), 30
    )
end

function apply_action(mom::ManagedOperatingModel, ::NoIntervention)
    return ManagedOperatingModel(
        mom.om, ConstantRateHCR(0.0), mom.obs_model,
        mom.impl_model, mom.horizon
    )
end

function apply_action(mom::ManagedOperatingModel, action)
    return ManagedOperatingModel(mom.om, action, mom.obs_model, mom.impl_model, mom.horizon)
end

function simulate(mom::ManagedOperatingModel; rng::AbstractRNG = Xoshiro(1))
    rep_seed = rand(rng, UInt64)
    bt, ct, ot, midx = _run_single_mse_replicate(
        mom.om, mom.procedure, mom.obs_model,
        mom.impl_model, mom.horizon, rep_seed
    )
    return MSEReplicateTrajectory(
        mom.om.name, _default_proc_name(mom.procedure), bt, ct,
        ot, midx, mom.om.b_msy, mom.om.b_lim,
        mom.om.collapse_threshold
    )
end

function outcome(traj::MSEReplicateTrajectory)
    b_post = view(traj.biomass, 2:length(traj.biomass))
    collapsed = any(b -> b < traj.collapse_threshold, b_post)
    return (;
        mean_yield = mean(traj.catches), total_yield = sum(traj.catches),
        terminal_biomass = traj.biomass[end], min_biomass = minimum(b_post),
        p_above_bmsy = mean(b -> b >= traj.b_msy, b_post),
        p_below_blim = mean(b -> b < traj.b_lim, b_post),
        collapsed = collapsed ? 1.0 : 0.0, survived = collapsed ? 0.0 : 1.0,
        aav = _compute_aav(traj.catches),
    )
end

outcome(::ManagedOperatingModel, traj::MSEReplicateTrajectory) = outcome(traj)

function _draws_from_nt_vec(params::AbstractVector)
    first_p = first(params)
    ks = keys(first_p)
    cols = ntuple(length(ks)) do i
        k = ks[i]
        return [getfield(p, k) for p in params]
    end
    return NamedTuple{ks}(cols)
end

function _draws_from_nt(params::NamedTuple)
    ks = keys(params)
    cols = ntuple(i -> [getfield(params, ks[i])], length(ks))
    return NamedTuple{ks}(cols)
end

function parameter_draws(om::OperatingModel)
    if om.params isa AbstractVector
        first(om.params) isa NamedTuple && return _draws_from_nt_vec(om.params)
        return (; model_index = collect(1:length(om.params)))
    elseif om.params isa NamedTuple
        return _draws_from_nt(om.params)
    end
    return (; model_index = [1])
end

draw_weights(om::OperatingModel) = copy(om.model_weights)

# ------------------------------------------------------------------------------
# Extension Stubs
# ------------------------------------------------------------------------------

"""
    DynamicVOIComparison

Side-by-side comparison of single-period myopic static Value of Information
(`DecisionAnalysis.evpi`) against multi-period adaptive management regimes (open-loop fixed
plan, passive adaptive, active dual-control probing, and multi-period dynamic EVPI) for an
[`AdaptiveModelPOMDP`](@ref), returned by [`static_vs_dynamic_voi`](@ref).

Fields:
- `static_evpi::Float64`: single-period myopic `DecisionAnalysis.evpi` on immediate rewards.
- `static_act_now::Float64`: single-period myopic `DecisionAnalysis.act_now_value`.
- `static_perfect::Float64`: `static_act_now + static_evpi`.
- `fixed_plan::Float64`: multi-period open-loop value ignoring observations.
- `passive_adaptive::Float64`: multi-period passive-adaptive value (Bayesian updating
  without active probing).
- `active_adaptive::Float64`: multi-period active-adaptive (dual-control) value.
- `active_upper::Float64`: certified upper bound on active-adaptive value.
- `perfect_dynamic::Float64`: multi-period fully observed value `b_0 ⋅ V*_MDP`.
- `dynamic_evpi::Float64`: multi-period EVPI (`perfect_dynamic - fixed_plan ≥ 0`).
- `structural_evpi::Float64`: multi-period structural-uncertainty EVPI assuming physical
  states are observed.
- `value_of_learning::Float64`: active adaptive gain over fixed plan
  (`active_adaptive - fixed_plan ≥ 0`).
- `value_of_probing::Float64`: pure dual-control probing premium
  (`active_adaptive - passive_adaptive ≥ 0`).
- `dynamic_vs_static_evpi_gap::Float64`: `dynamic_evpi - static_evpi`.
- `static_understates_learning::Bool`: `true` iff `value_of_learning > static_evpi + 1e-9`.
- `static_understates_evpi::Bool`: `true` iff `dynamic_evpi > static_evpi + 1e-9`.
- `horizon::Union{Nothing, Int}`, `discount::Float64`.
- `decomposition::AdaptiveValueDecomposition`: underlying four-way POMDP decomposition.
"""
struct DynamicVOIComparison
    static_evpi::Float64
    static_act_now::Float64
    static_perfect::Float64
    fixed_plan::Float64
    passive_adaptive::Float64
    active_adaptive::Float64
    active_upper::Float64
    perfect_dynamic::Float64
    dynamic_evpi::Float64
    structural_evpi::Float64
    value_of_learning::Float64
    value_of_probing::Float64
    dynamic_vs_static_evpi_gap::Float64
    static_understates_learning::Bool
    static_understates_evpi::Bool
    horizon::Union{Nothing, Int}
    discount::Float64
    decomposition::AdaptiveValueDecomposition
end

"""
    dynamic_evpi(am_pomdp::AdaptiveModelPOMDP, b0::AbstractVector{<:Real};
                 horizon = am_pomdp.pomdp.mdp.horizon, tol = 1e-3,
                 solver = :sarsop, n_beliefs = 64, rng = Xoshiro(1)) -> Float64

Compute the multi-period dynamic Expected Value of Perfect Information (`perfect - fixed_plan`)
for `am_pomdp` at joint initial belief `b0`.

Implemented by the `AdaptiveManagementDecisionAnalysisExt` weak-dependency extension when
`DecisionAnalysis` is loaded; throws [`MissingAdaptiveExtensionError`](@ref) otherwise.
"""
function dynamic_evpi(
        am_pomdp::AdaptiveModelPOMDP, b0::AbstractVector{<:Real};
        horizon::Union{Nothing, Integer} = am_pomdp.pomdp.mdp.horizon,
        tol::Real = 1.0e-3, solver::Symbol = :sarsop,
        n_beliefs::Integer = 64, rng::AbstractRNG = Xoshiro(1)
    )
    ext = Base.get_extension(AdaptiveManagement, :AdaptiveManagementDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingAdaptiveExtensionError(:dynamic_evpi, :DecisionAnalysis))
    return ext._dynamic_evpi(am_pomdp, b0; horizon, tol, solver, n_beliefs, rng)
end

"""
    value_of_probing(am_pomdp::AdaptiveModelPOMDP, b0::AbstractVector{<:Real};
                     horizon = am_pomdp.pomdp.mdp.horizon, tol = 1e-3,
                     solver = :sarsop, n_beliefs = 64, rng = Xoshiro(1)) -> Float64

Compute the active dual-control probing premium (`active_adaptive - passive_adaptive ≥ 0`)
for `am_pomdp` at joint initial belief `b0`.

Implemented by the `AdaptiveManagementDecisionAnalysisExt` weak-dependency extension when
`DecisionAnalysis` is loaded; throws [`MissingAdaptiveExtensionError`](@ref) otherwise.
"""
function value_of_probing(
        am_pomdp::AdaptiveModelPOMDP, b0::AbstractVector{<:Real};
        horizon::Union{Nothing, Integer} = am_pomdp.pomdp.mdp.horizon,
        tol::Real = 1.0e-3, solver::Symbol = :sarsop,
        n_beliefs::Integer = 64, rng::AbstractRNG = Xoshiro(1)
    )
    ext = Base.get_extension(AdaptiveManagement, :AdaptiveManagementDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingAdaptiveExtensionError(:value_of_probing, :DecisionAnalysis))
    return ext._value_of_probing(am_pomdp, b0; horizon, tol, solver, n_beliefs, rng)
end

"""
    static_vs_dynamic_voi(am_pomdp::AdaptiveModelPOMDP, b0::AbstractVector{<:Real};
                          horizon = am_pomdp.pomdp.mdp.horizon, tol = 1e-3,
                          solver = :sarsop, n_beliefs = 64,
                          rng = Xoshiro(1)) -> DynamicVOIComparison

Compare single-period myopic static `DecisionAnalysis.evpi` against multi-period
passive-adaptive, active-adaptive (dual-control probing), and dynamic-EVPI values for
`am_pomdp` at joint initial belief `b0`, highlighting when static VOI understates active
adaptive learning.

Implemented by the `AdaptiveManagementDecisionAnalysisExt` weak-dependency extension when
`DecisionAnalysis` is loaded; throws [`MissingAdaptiveExtensionError`](@ref) otherwise.
"""
function static_vs_dynamic_voi(
        am_pomdp::AdaptiveModelPOMDP, b0::AbstractVector{<:Real};
        horizon::Union{Nothing, Integer} = am_pomdp.pomdp.mdp.horizon,
        tol::Real = 1.0e-3, solver::Symbol = :sarsop,
        n_beliefs::Integer = 64, rng::AbstractRNG = Xoshiro(1)
    )
    ext = Base.get_extension(AdaptiveManagement, :AdaptiveManagementDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingAdaptiveExtensionError(:static_vs_dynamic_voi, :DecisionAnalysis))
    return ext._static_vs_dynamic_voi(am_pomdp, b0; horizon, tol, solver, n_beliefs, rng)
end

"""
    to_decision_analysis(pomdp::EcologicalPOMDP, b0::AbstractVector{<:Real}) -> NamedTuple

Convert `pomdp` and initial belief `b0` into a `(; problem, experiments, transitions,
signal_of)` bundle ready for `DecisionAnalysis.adaptive_management`.

Implemented by the `AdaptiveManagementDecisionAnalysisExt` extension when `DecisionAnalysis`
is loaded; throws [`MissingAdaptiveExtensionError`](@ref) otherwise.
"""
function to_decision_analysis(pomdp::EcologicalPOMDP, b0::AbstractVector{<:Real})
    ext = Base.get_extension(AdaptiveManagement, :AdaptiveManagementDecisionAnalysisExt)
    ext === nothing &&
        throw(MissingAdaptiveExtensionError(:to_decision_analysis, :DecisionAnalysis))
    return ext._to_decision_analysis(pomdp, b0)
end

"""
    as_pomdps_mdp(mdp::EcologicalMDP; initial_distribution = nothing,
                  terminal_states = Symbol[])

Wrap an [`EcologicalMDP`](@ref) as a `POMDPs.MDP{Symbol,Symbol}` implementing the full
`POMDPs.jl` discrete explicit interface (`states`, `actions`, `transition`, `reward`,
`discount`, `stateindex`, `actionindex`, `initialstate`, `isterminal`), enabling solvers
such as `DiscreteValueIteration.jl`.

Implemented by the `AdaptiveManagementPOMDPsExt` weak-dependency extension when both
`POMDPs` and `POMDPTools` are loaded; throws [`MissingAdaptiveExtensionError`](@ref)
otherwise.
"""
function as_pomdps_mdp(
        mdp::EcologicalMDP;
        initial_distribution::Union{Nothing, AbstractVector{<:Real}} = nothing,
        terminal_states = Symbol[]
    )
    ext = Base.get_extension(AdaptiveManagement, :AdaptiveManagementPOMDPsExt)
    ext === nothing && throw(MissingAdaptiveExtensionError(:as_pomdps_mdp, :POMDPs))
    return ext._as_pomdps_mdp(mdp; initial_distribution, terminal_states)
end

"""
    as_pomdps_pomdp(pomdp::EcologicalPOMDP; initial_belief = nothing,
                    terminal_states = Symbol[])
    as_pomdps_pomdp(am::AdaptiveModelPOMDP; initial_belief = nothing,
                    terminal_states = Symbol[])

Wrap an [`EcologicalPOMDP`](@ref) or [`AdaptiveModelPOMDP`](@ref) (with
`signal_of == :next`) as a `POMDPs.POMDP{Symbol,Symbol,Symbol}` implementing the full
`POMDPs.jl` discrete explicit interface (`states`, `actions`, `observations`, `transition`,
`observation`, `reward`, `discount`, `stateindex`, `actionindex`, `obsindex`,
`initialstate`, `isterminal`), enabling solvers such as `NativeSARSOP.jl`.

Implemented by the `AdaptiveManagementPOMDPsExt` weak-dependency extension when both
`POMDPs` and `POMDPTools` are loaded; throws [`MissingAdaptiveExtensionError`](@ref)
otherwise.
"""
function as_pomdps_pomdp(
        pomdp::EcologicalPOMDP;
        initial_belief::Union{Nothing, AbstractVector{<:Real}} = nothing,
        terminal_states = Symbol[]
    )
    ext = Base.get_extension(AdaptiveManagement, :AdaptiveManagementPOMDPsExt)
    ext === nothing && throw(MissingAdaptiveExtensionError(:as_pomdps_pomdp, :POMDPs))
    return ext._as_pomdps_pomdp(pomdp; initial_belief, terminal_states)
end

function as_pomdps_pomdp(
        am::AdaptiveModelPOMDP;
        initial_belief::Union{Nothing, AbstractVector{<:Real}} = nothing,
        terminal_states = Symbol[]
    )
    return as_pomdps_pomdp(am.pomdp; initial_belief, terminal_states)
end

# ------------------------------------------------------------------------------
# Tables.jl Row Interfaces
# ------------------------------------------------------------------------------

Tables.istable(::Type{<:MDPPolicy}) = true
Tables.rowaccess(::Type{<:MDPPolicy}) = true
function Tables.rows(pol::MDPPolicy)
    return [
        (; state = pol.states[s], action = pol.actions[pol.policy[s]], value = pol.values[s])
            for s in eachindex(pol.states)
    ]
end

Tables.istable(::Type{MSEResult}) = true
Tables.rowaccess(::Type{MSEResult}) = true
function Tables.rows(r::MSEResult)
    return [
        (;
            replicate = i, procedure = r.procedure_name,
            model_index = r.replicate_model_index[i],
            mean_yield = r.replicate_yields[i], aav = r.replicate_aavs[i],
            p_above_bmsy = r.replicate_p_above_bmsy[i],
            p_below_blim = r.replicate_p_below_blim[i],
            collapsed = r.replicate_collapsed[i],
            terminal_biomass = r.replicate_terminal_biomass[i],
        )
            for i in 1:(r.n_replicates)
    ]
end

Tables.istable(::Type{MSEComparison}) = true
Tables.rowaccess(::Type{MSEComparison}) = true
function Tables.rows(comp::MSEComparison)
    return [
        (;
            procedure = r.procedure_name, mean_yield = r.mean_yield, yield_se = r.yield_se,
            aav = r.aav, p_above_bmsy = r.p_above_bmsy, p_below_blim = r.p_below_blim,
            collapse_probability = r.collapse_probability,
            terminal_biomass = r.terminal_biomass,
            terminal_biomass_se = r.terminal_biomass_se,
        ) for r in comp.results
    ]
end

Tables.istable(::Type{AdaptiveValueDecomposition}) = true
Tables.rowaccess(::Type{AdaptiveValueDecomposition}) = true
function Tables.rows(d::AdaptiveValueDecomposition)
    out = NamedTuple{(:strategy, :value, :gain_over_fixed), Tuple{Symbol, Float64, Float64}}[
        (;
            strategy = :fixed_plan,
            value = d.fixed_plan,
            gain_over_fixed = 0.0,
        ),
        (;
            strategy = :passive,
            value = d.passive,
            gain_over_fixed = d.passive -
                d.fixed_plan,
        ),
        (;
            strategy = :active,
            value = d.active,
            gain_over_fixed = d.active -
                d.fixed_plan,
        ),
        (;
            strategy = :active_upper,
            value = d.active_upper,
            gain_over_fixed = d.active_upper -
                d.fixed_plan,
        ),
    ]
    d.fib_upper === nothing || push!(
        out,
        (;
            strategy = :fib_upper, value = d.fib_upper,
            gain_over_fixed = d.fib_upper - d.fixed_plan,
        )
    )
    d.qmdp_upper === nothing || push!(
        out,
        (;
            strategy = :qmdp_upper, value = d.qmdp_upper,
            gain_over_fixed = d.qmdp_upper - d.fixed_plan,
        )
    )
    push!(
        out,
        (;
            strategy = :perfect, value = d.perfect,
            gain_over_fixed = d.perfect - d.fixed_plan,
        )
    )
    return out
end

Tables.istable(::Type{DynamicVOIComparison}) = true
Tables.rowaccess(::Type{DynamicVOIComparison}) = true
function Tables.rows(c::DynamicVOIComparison)
    return NamedTuple{(:metric, :value), Tuple{Symbol, Float64}}[
        (; metric = :static_evpi, value = c.static_evpi),
        (; metric = :fixed_plan, value = c.fixed_plan),
        (; metric = :passive_adaptive, value = c.passive_adaptive),
        (; metric = :active_adaptive, value = c.active_adaptive),
        (; metric = :active_upper, value = c.active_upper),
        (; metric = :perfect_dynamic, value = c.perfect_dynamic),
        (; metric = :dynamic_evpi, value = c.dynamic_evpi),
        (; metric = :structural_evpi, value = c.structural_evpi),
        (; metric = :value_of_learning, value = c.value_of_learning),
        (; metric = :value_of_probing, value = c.value_of_probing),
        (; metric = :dynamic_vs_static_evpi_gap, value = c.dynamic_vs_static_evpi_gap),
    ]
end

# ------------------------------------------------------------------------------
# Tabular Display Helpers (Plain Text, Markdown, HTML)
# ------------------------------------------------------------------------------

_fmt_cell(x::Bool) = x ? "yes" : "-"
_fmt_cell(x::Integer) = string(x)
function _fmt_cell(x::AbstractFloat)
    isfinite(x) || return string(x)
    return string(round(x; sigdigits = 5))
end
function _fmt_cell(x::Rational)
    isone(denominator(x)) && return string(numerator(x))
    return string(round(Float64(x); sigdigits = 5))
end
_fmt_cell(x::Symbol) = String(x)
_fmt_cell(::Nothing) = "-"
_fmt_cell(x) = string(x)

function _print_plain_table(
        io::IO, title::AbstractString, header::Vector{String},
        rows::Vector{Vector{String}}
    )
    println(io, title)
    widths = [
        maximum(length, vcat(header[j], [r[j] for r in rows]))
            for j in eachindex(header)
    ]
    println(
        io, "  ",
        join(
            (
                j == 1 ? rpad(header[j], widths[j]) : lpad(header[j], widths[j])
                    for j in eachindex(header)
            ), "  "
        )
    )
    println(io, "  ", join(("-"^widths[j] for j in eachindex(header)), "  "))
    for r in rows
        println(
            io, "  ",
            join(
                (
                    j == 1 ? rpad(r[j], widths[j]) : lpad(r[j], widths[j])
                        for j in eachindex(header)
                ), "  "
            )
        )
    end
    return nothing
end

function _print_md_table(
        io::IO, title::AbstractString, header::Vector{String},
        rows::Vector{Vector{String}}
    )
    println(io, "**", title, "**\n")
    println(io, "| ", join(header, " | "), " |")
    println(io, "|:--", repeat("|--:", length(header) - 1), "|")
    for r in rows
        println(io, "| ", join(r, " | "), " |")
    end
    return nothing
end

function _print_html_table(
        io::IO, title::AbstractString, header::Vector{String},
        rows::Vector{Vector{String}}
    )
    println(io, "<p><strong>", title, "</strong></p>")
    println(
        io, "<table><thead><tr>",
        join(
            (
                "<th style=\"text-align:$(j == 1 ? "left" : "right");\">$(header[j])</th>"
                    for j in eachindex(header)
            )
        ), "</tr></thead><tbody>"
    )
    for r in rows
        println(
            io, "<tr>",
            join(
                (
                    "<td style=\"text-align:$(j == 1 ? "left" : "right");\">$(r[j])</td>"
                        for j in eachindex(header)
                )
            ), "</tr>"
        )
    end
    println(io, "</tbody></table>")
    return nothing
end

# Compact one-line show methods
function Base.show(io::IO, mdp::EcologicalMDP{T}) where {T}
    return print(
        io, "EcologicalMDP{", T, "}(", n_states(mdp), " states × ", n_actions(mdp),
        " actions, γ=", mdp.discount,
        mdp.horizon === nothing ? "" : ", H=$(mdp.horizon)", ")"
    )
end

function Base.show(io::IO, pomdp::EcologicalPOMDP{T}) where {T}
    return print(
        io, "EcologicalPOMDP{", T, "}(", n_states(pomdp), " states × ",
        n_actions(pomdp), " actions × ", n_observations(pomdp),
        " obs, γ=", pomdp.mdp.discount, ", signal_of=:", pomdp.signal_of, ")"
    )
end

function Base.show(io::IO, am::AdaptiveModelPOMDP{T}) where {T}
    return print(
        io, "AdaptiveModelPOMDP{", T, "}(", length(am.models), " models × ",
        length(am.physical_states), " physical states × ", length(am.actions),
        " actions)"
    )
end

function Base.show(io::IO, pol::MDPPolicy{T}) where {T}
    return print(
        io, "MDPPolicy{", T, "}(:", pol.method, ", ", length(pol.states),
        " states, ", pol.is_randomized ? "randomized" : "deterministic",
        ", converged=", pol.converged, ")"
    )
end

function Base.show(io::IO, pol::AlphaVectorPolicy{T}) where {T}
    print(
        io, "AlphaVectorPolicy{", T, "}(:", pol.method, ", ", size(pol.vectors, 1),
        " α-vectors × ", size(pol.vectors, 2), " states"
    )
    pol.bellman_gap === nothing ||
        print(io, ", gap=", _fmt_cell(pol.bellman_gap))
    return print(io, ")")
end

function Base.show(io::IO, res::ContinuousSDPResult)
    return print(
        io, "ContinuousSDPResult(", length(res.nodes), "D, :", res.interpolation,
        ", residual=", _fmt_cell(res.residual), ", converged=", res.converged, ")"
    )
end

function Base.show(io::IO, res::CMDPResult)
    return print(
        io, "CMDPResult(:", res.status, ", objective=", _fmt_cell(res.objective),
        ", ", length(res.budgets), " constraints)"
    )
end

function Base.show(io::IO, res::GuardrailedCMDPResult)
    return print(
        io, "GuardrailedCMDPResult(:", res.status, ", guardrailed=",
        _fmt_cell(res.guardrailed_value), ", shadow_cost=",
        _fmt_cell(res.shadow_cost), ", coerced=", res.coerced_detected, ")"
    )
end

function Base.show(io::IO, res::RiskSensitiveMDPResult)
    return print(
        io, "RiskSensitiveMDPResult(:", res.mode, ", ",
        res.mode === :entropic ? "θ=$(_fmt_cell(res.risk_param))" :
            "α=$(_fmt_cell(res.cvar_alpha))",
        ", ", length(res.values), " states, converged=", res.converged, ")"
    )
end

function Base.show(io::IO, c::DynamicVOIComparison)
    return print(
        io, "DynamicVOIComparison(static_evpi=", _fmt_cell(c.static_evpi),
        ", dynamic_evpi=", _fmt_cell(c.dynamic_evpi),
        ", value_of_probing=", _fmt_cell(c.value_of_probing),
        ", static_understates_learning=", c.static_understates_learning, ")"
    )
end

function Base.show(io::IO, res::OptimalStoppingResult)
    return print(
        io, "OptimalStoppingResult(", length(res.values), " states, stop=",
        count(res.stop_now), "/", length(res.stop_now),
        res.stopping_threshold === nothing ? "" :
            ", threshold=$(_fmt_cell(res.stopping_threshold))", ")"
    )
end

function Base.show(io::IO, r::MSEResult)
    return print(
        io, "MSEResult(:", r.procedure_name, " on :", r.om_name,
        ", yield=", _fmt_cell(r.mean_yield), "±", _fmt_cell(r.yield_se),
        ", P(<Blim)=", _fmt_cell(r.p_below_blim),
        ", collapse=", _fmt_cell(r.collapse_probability), ")"
    )
end

function Base.show(io::IO, c::MSEComparison)
    return print(
        io, "MSEComparison(:", c.om_name, ", ", length(c.results),
        " procedures, H=", c.horizon, ", R=", c.n_replicates, ")"
    )
end

function Base.show(io::IO, d::AdaptiveValueDecomposition)
    return print(
        io, "AdaptiveValueDecomposition(fixed=", _fmt_cell(d.fixed_plan),
        ", passive=", _fmt_cell(d.passive), ", active=", _fmt_cell(d.active),
        ", perfect=", _fmt_cell(d.perfect), ")"
    )
end

# Rich tabular displays for MSEComparison, AdaptiveValueDecomposition, and MDPPolicy
function _table_data(comp::MSEComparison)
    title = "MSEComparison (:$(comp.om_name), H=$(comp.horizon), R=$(comp.n_replicates))"
    header = [
        "procedure", "mean_yield", "yield_se", "aav", "p_above_bmsy", "p_below_blim",
        "collapse", "term_B",
    ]
    rows = Vector{String}[
        [
            String(r.procedure_name), _fmt_cell(r.mean_yield),
            _fmt_cell(r.yield_se), _fmt_cell(r.aav),
            _fmt_cell(r.p_above_bmsy), _fmt_cell(r.p_below_blim),
            _fmt_cell(r.collapse_probability),
            _fmt_cell(r.terminal_biomass),
        ] for r in comp.results
    ]
    return title, header, rows
end

function _table_data(d::AdaptiveValueDecomposition)
    title = "AdaptiveValueDecomposition (γ=$(_fmt_cell(d.discount))" *
        (d.horizon === nothing ? ", infinite horizon)" : ", H=$(d.horizon))")
    header = ["strategy", "value", "gain over fixed"]
    rows = Vector{String}[
        [
            String(r.strategy), _fmt_cell(r.value),
            _fmt_cell(r.gain_over_fixed),
        ] for r in Tables.rows(d)
    ]
    return title, header, rows
end

function _table_data(pol::MDPPolicy)
    title = "MDPPolicy (:$(pol.method), $(length(pol.states)) states)"
    header = ["state", "action", "value"]
    rows = Vector{String}[
        [
            String(pol.states[s]), String(pol.actions[pol.policy[s]]),
            _fmt_cell(pol.values[s]),
        ] for s in eachindex(pol.states)
    ]
    return title, header, rows
end

function _table_data(c::DynamicVOIComparison)
    title = "DynamicVOIComparison (γ=$(_fmt_cell(c.discount))" *
        (c.horizon === nothing ? ", infinite horizon)" : ", H=$(c.horizon))")
    header = ["metric", "value"]
    rows = Vector{String}[
        [String(r.metric), _fmt_cell(r.value)] for r in Tables.rows(c)
    ]
    return title, header, rows
end

for T in (:MSEComparison, :AdaptiveValueDecomposition, :MDPPolicy, :DynamicVOIComparison)
    @eval begin
        function Base.show(io::IO, ::MIME"text/plain", x::$T)
            t, h, r = _table_data(x)
            return _print_plain_table(io, t, h, r)
        end
        function Base.show(io::IO, ::MIME"text/markdown", x::$T)
            t, h, r = _table_data(x)
            return _print_md_table(io, t, h, r)
        end
        function Base.show(io::IO, ::MIME"text/html", x::$T)
            t, h, r = _table_data(x)
            return _print_html_table(io, t, h, r)
        end
    end
end
