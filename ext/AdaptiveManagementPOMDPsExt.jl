"""
    AdaptiveManagementPOMDPsExt

Weak-dependency bridge between `AdaptiveManagement.jl` and the `JuliaPOMDP` ecosystem
(`POMDPs.jl` + `POMDPTools.jl`):

- [`as_pomdps_mdp`](@ref) wraps any [`EcologicalMDP`](@ref) as an immutable
  `POMDPs.MDP{Symbol,Symbol}` implementing `states`, `actions`, `transition`, `reward`,
  `discount`, `stateindex`, `actionindex`, `initialstate`, and `isterminal`.
- [`as_pomdps_pomdp`](@ref) wraps any [`EcologicalPOMDP`](@ref) or
  [`AdaptiveModelPOMDP`](@ref) (`signal_of == :next`) as an immutable
  `POMDPs.POMDP{Symbol,Symbol,Symbol}` implementing the full discrete `POMDPs.jl`
  interface, directly compatible with `DiscreteValueIteration.jl` and `NativeSARSOP.jl`.
"""
module AdaptiveManagementPOMDPsExt

using AdaptiveManagement: AdaptiveManagement, EcologicalMDP, EcologicalPOMDP,
    MDPDomainError, POMDPDomainError, n_states
using POMDPs: POMDPs
using POMDPTools: SparseCat

struct EcologicalPOMDPsMDP{T <: Real} <: POMDPs.MDP{Symbol, Symbol}
    mdp::EcologicalMDP{T}
    initial_distribution::Vector{Float64}
    terminal_states::Set{Symbol}
    state_index::Dict{Symbol, Int}
    action_index::Dict{Symbol, Int}
end

struct EcologicalPOMDPsPOMDP{T <: Real} <: POMDPs.POMDP{Symbol, Symbol, Symbol}
    pomdp::EcologicalPOMDP{T}
    initial_belief::Vector{Float64}
    terminal_states::Set{Symbol}
    state_index::Dict{Symbol, Int}
    action_index::Dict{Symbol, Int}
    obs_index::Dict{Symbol, Int}
end

function _validate_simplex(v::AbstractVector{<:Real}, n::Int, name::AbstractString, ErrType)
    length(v) == n || throw(ErrType("$name must have length $n, got $(length(v))"))
    vf = Float64[Float64(x) for x in v]
    all(x -> isfinite(x) && x >= -1.0e-12, vf) ||
        throw(ErrType("$name must have finite nonnegative entries"))
    vf = max.(vf, 0.0)
    s = sum(vf)
    isapprox(s, 1.0; atol = 1.0e-8) || throw(ErrType("$name must sum to 1, got $s"))
    return vf ./ s
end

function _as_pomdps_mdp(
        mdp::EcologicalMDP{T};
        initial_distribution::Union{Nothing, AbstractVector{<:Real}} = nothing,
        terminal_states = Symbol[]
    ) where {T}
    ns = n_states(mdp)
    init_d = initial_distribution === nothing ? fill(1.0 / ns, ns) :
        _validate_simplex(
            initial_distribution, ns, "initial_distribution",
            MDPDomainError
        )
    term = Set{Symbol}(Symbol[Symbol(s) for s in terminal_states])
    for s in term
        s in mdp.states ||
            throw(MDPDomainError("terminal state :$s is not among $(mdp.states)"))
    end
    sidx = Dict{Symbol, Int}(s => i for (i, s) in enumerate(mdp.states))
    aidx = Dict{Symbol, Int}(a => i for (i, a) in enumerate(mdp.actions))
    return EcologicalPOMDPsMDP{T}(mdp, init_d, term, sidx, aidx)
end

function _as_pomdps_pomdp(
        pomdp::EcologicalPOMDP{T};
        initial_belief::Union{Nothing, AbstractVector{<:Real}} = nothing,
        terminal_states = Symbol[]
    ) where {T}
    pomdp.signal_of === :next ||
        throw(
        POMDPDomainError(
            "POMDPs.jl observation(m, a, sp) requires signal_of = :next, " *
                "got :$(pomdp.signal_of)"
        )
    )
    ns = n_states(pomdp)
    init_b = initial_belief === nothing ? fill(1.0 / ns, ns) :
        _validate_simplex(initial_belief, ns, "initial_belief", POMDPDomainError)
    term = Set{Symbol}(Symbol[Symbol(s) for s in terminal_states])
    for s in term
        s in pomdp.mdp.states ||
            throw(POMDPDomainError("terminal state :$s is not among $(pomdp.mdp.states)"))
    end
    sidx = Dict{Symbol, Int}(s => i for (i, s) in enumerate(pomdp.mdp.states))
    aidx = Dict{Symbol, Int}(a => i for (i, a) in enumerate(pomdp.mdp.actions))
    oidx = Dict{Symbol, Int}(o => i for (i, o) in enumerate(pomdp.observations))
    return EcologicalPOMDPsPOMDP{T}(pomdp, init_b, term, sidx, aidx, oidx)
end

# POMDPs.MDP interface for EcologicalPOMDPsMDP
POMDPs.states(m::EcologicalPOMDPsMDP) = m.mdp.states
POMDPs.actions(m::EcologicalPOMDPsMDP) = m.mdp.actions
POMDPs.stateindex(m::EcologicalPOMDPsMDP, s::Symbol) = m.state_index[s]
POMDPs.actionindex(m::EcologicalPOMDPsMDP, a::Symbol) = m.action_index[a]
POMDPs.discount(m::EcologicalPOMDPsMDP) = Float64(m.mdp.discount)
POMDPs.isterminal(m::EcologicalPOMDPsMDP, s::Symbol) = s in m.terminal_states
function POMDPs.initialstate(m::EcologicalPOMDPsMDP)
    return SparseCat(m.mdp.states, m.initial_distribution)
end

function POMDPs.transition(m::EcologicalPOMDPsMDP, s::Symbol, a::Symbol)
    si = m.state_index[s]
    ai = m.action_index[a]
    probs = Float64[
        Float64(m.mdp.transitions[ai][s2, si])
            for s2 in 1:length(m.mdp.states)
    ]
    return SparseCat(m.mdp.states, probs)
end

function POMDPs.reward(m::EcologicalPOMDPsMDP, s::Symbol, a::Symbol)
    return Float64(m.mdp.rewards[m.action_index[a], m.state_index[s]])
end
function POMDPs.reward(m::EcologicalPOMDPsMDP, s::Symbol, a::Symbol, ::Symbol)
    return POMDPs.reward(m, s, a)
end

# POMDPs.POMDP interface for EcologicalPOMDPsPOMDP
POMDPs.states(m::EcologicalPOMDPsPOMDP) = m.pomdp.mdp.states
POMDPs.actions(m::EcologicalPOMDPsPOMDP) = m.pomdp.mdp.actions
POMDPs.observations(m::EcologicalPOMDPsPOMDP) = m.pomdp.observations
POMDPs.stateindex(m::EcologicalPOMDPsPOMDP, s::Symbol) = m.state_index[s]
POMDPs.actionindex(m::EcologicalPOMDPsPOMDP, a::Symbol) = m.action_index[a]
POMDPs.obsindex(m::EcologicalPOMDPsPOMDP, o::Symbol) = m.obs_index[o]
POMDPs.discount(m::EcologicalPOMDPsPOMDP) = Float64(m.pomdp.mdp.discount)
POMDPs.isterminal(m::EcologicalPOMDPsPOMDP, s::Symbol) = s in m.terminal_states
function POMDPs.initialstate(m::EcologicalPOMDPsPOMDP)
    return SparseCat(m.pomdp.mdp.states, m.initial_belief)
end

function POMDPs.transition(m::EcologicalPOMDPsPOMDP, s::Symbol, a::Symbol)
    si = m.state_index[s]
    ai = m.action_index[a]
    probs = Float64[
        Float64(m.pomdp.mdp.transitions[ai][s2, si])
            for s2 in 1:length(m.pomdp.mdp.states)
    ]
    return SparseCat(m.pomdp.mdp.states, probs)
end

function POMDPs.observation(m::EcologicalPOMDPsPOMDP, a::Symbol, sp::Symbol)
    spi = m.state_index[sp]
    ai = m.action_index[a]
    probs = Float64[
        Float64(m.pomdp.observation_kernels[ai][o, spi])
            for o in 1:length(m.pomdp.observations)
    ]
    return SparseCat(m.pomdp.observations, probs)
end

function POMDPs.reward(m::EcologicalPOMDPsPOMDP, s::Symbol, a::Symbol)
    return Float64(m.pomdp.mdp.rewards[m.action_index[a], m.state_index[s]])
end
function POMDPs.reward(m::EcologicalPOMDPsPOMDP, s::Symbol, a::Symbol, ::Symbol)
    return POMDPs.reward(m, s, a)
end

end # module AdaptiveManagementPOMDPsExt
