"""
    AdaptiveManagementFiniteKernelsExt

Bidirectional bridge between `AdaptiveManagement.jl` and `FiniteKernels.jl`:

- Construct [`EcologicalMDP`](@ref) and [`EcologicalPOMDP`](@ref) directly from
  `FiniteKernels.FiniteKernel` transition and observation kernels.
- Export single-action or policy-induced closed-loop transition kernels as
  `FiniteKernels.FiniteKernel`.
- Perform Bayesian [`belief_update`](@ref) directly on `FiniteKernel` prior states via
  `FiniteKernels.invert_kernel` (verifying exact categorical Bayesian coherence).
"""
module AdaptiveManagementFiniteKernelsExt

using AdaptiveManagement: AdaptiveManagement, EcologicalMDP, EcologicalPOMDP,
                          MDPDomainError,
                          POMDPDomainError, n_states, policy_transition_matrix
using FiniteKernels: FiniteKernels, FiniteAxis, FiniteKernel, FiniteSpace, apply,
                     axis_names, factors, invert_kernel, joint_states, kernel_matrix, state

function _space_labels(X::FiniteSpace)
    ndims(X) == 1 && return copy(only(factors(X)).labels)
    labels = [Symbol(join(s, "_")) for s in joint_states(X)]
    allunique(labels) && return labels
    return [Symbol(join(s, "|")) for s in joint_states(X)]
end

function AdaptiveManagement.EcologicalMDP(actions::AbstractVector,
                                          transition_kernels::AbstractVector{<:FiniteKernel},
                                          rewards::AbstractMatrix{<:Real}; kwargs...)
    isempty(transition_kernels) &&
        throw(MDPDomainError("transition_kernels must not be empty"))
    ref_dom = first(transition_kernels).dom
    states = _space_labels(ref_dom)
    mats = Matrix[]
    for (i, k) in enumerate(transition_kernels)
        k.dom == ref_dom && k.codom == ref_dom ||
            throw(MDPDomainError("transition kernel $i must be an endokernel on $ref_dom, " *
                                 "got $(k.dom) → $(k.codom)"))
        push!(mats, kernel_matrix(k))
    end
    return EcologicalMDP(states, actions, mats, rewards; kwargs...)
end

function AdaptiveManagement.EcologicalPOMDP(mdp::EcologicalMDP,
                                            obs_kernels::AbstractVector{<:FiniteKernel};
                                            signal_of::Symbol=:next)
    isempty(obs_kernels) && throw(POMDPDomainError("obs_kernels must not be empty"))
    ref_codom = first(obs_kernels).codom
    obs_labels = _space_labels(ref_codom)
    mats = Matrix[]
    for (i, k) in enumerate(obs_kernels)
        _space_labels(k.dom) == mdp.states ||
            throw(POMDPDomainError("observation kernel $i domain labels $(_space_labels(k.dom)) " *
                                   "do not match MDP states $(mdp.states)"))
        k.codom == ref_codom ||
            throw(POMDPDomainError("observation kernel $i codomain $(k.codom) != $ref_codom"))
        push!(mats, kernel_matrix(k))
    end
    return EcologicalPOMDP(mdp, obs_labels, mats; signal_of)
end

function AdaptiveManagement.EcologicalPOMDP(mdp::EcologicalMDP, obs_kernel::FiniteKernel;
                                            signal_of::Symbol=:next)
    _space_labels(obs_kernel.dom) == mdp.states ||
        throw(POMDPDomainError("observation kernel domain labels $(_space_labels(obs_kernel.dom)) " *
                               "do not match MDP states $(mdp.states)"))
    obs_labels = _space_labels(obs_kernel.codom)
    return EcologicalPOMDP(mdp, obs_labels, kernel_matrix(obs_kernel); signal_of)
end

function FiniteKernels.FiniteKernel(mdp::EcologicalMDP, policy; state_name::Symbol=:state)
    P = policy_transition_matrix(mdp, policy)
    X = FiniteSpace(FiniteAxis(state_name, mdp.states))
    return FiniteKernel(X, X, P)
end

function FiniteKernels.FiniteKernel(mdp::EcologicalMDP, action::Symbol;
                                    state_name::Symbol=:state)
    idx = findfirst(==(action), mdp.actions)
    idx === nothing &&
        throw(MDPDomainError("unknown action :$action; expected one of $(mdp.actions)"))
    X = FiniteSpace(FiniteAxis(state_name, mdp.states))
    return FiniteKernel(X, X, mdp.transitions[idx])
end

function AdaptiveManagement.belief_update(pomdp::EcologicalPOMDP, prior::FiniteKernel,
                                          a::Union{Integer,Symbol},
                                          o::Union{Integer,Symbol})
    isempty(prior.dom) ||
        throw(POMDPDomainError("prior must be a FiniteKernel state (empty domain), got $(axis_names(prior.dom))"))
    _space_labels(prior.codom) == pomdp.mdp.states ||
        throw(POMDPDomainError("prior state labels $(_space_labels(prior.codom)) != $(pomdp.mdp.states)"))
    ai = a isa Symbol ? findfirst(==(a), pomdp.mdp.actions) : Int(a)
    (ai === nothing || !(1 <= ai <= length(pomdp.mdp.actions))) &&
        throw(POMDPDomainError("invalid action $a"))
    oi = o isa Symbol ? findfirst(==(o), pomdp.observations) : Int(o)
    (oi === nothing || !(1 <= oi <= length(pomdp.observations))) &&
        throw(POMDPDomainError("invalid observation $o"))
    X = prior.codom
    Y = FiniteSpace(FiniteAxis(:observation, pomdp.observations))
    T_k = FiniteKernel(X, X, pomdp.mdp.transitions[ai])
    O_k = FiniteKernel(X, Y, pomdp.observation_kernels[ai])
    if pomdp.signal_of === :next
        pred = apply(T_k, prior)
        inv_res = invert_kernel(pred, O_k)
        p_obs = vec(kernel_matrix(inv_res.evidence))[oi]
        return inv_res.posteriors[oi], p_obs
    else
        inv_res = invert_kernel(prior, O_k)
        p_obs = vec(kernel_matrix(inv_res.evidence))[oi]
        post = inv_res.posteriors[oi]
        post === nothing && return nothing, p_obs
        return apply(T_k, post), p_obs
    end
end

end # module AdaptiveManagementFiniteKernelsExt
