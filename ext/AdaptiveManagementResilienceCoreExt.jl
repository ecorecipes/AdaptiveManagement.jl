"""
    AdaptiveManagementResilienceCoreExt

Bridge between `AdaptiveManagement.jl` and `ResilienceCore.jl`:

- `ResilienceCore.MarkovKernel(mdp, policy)`: converts a closed-loop column-stochastic MDP
  transition kernel `T_π[s′, s]` into a row-stochastic `ResilienceCore.MarkovKernel`,
  enabling `stationary_distribution`, `mixing_time`, and `resilience`.
- `ResilienceCore.coarsening_bound(pol::AlphaVectorPolicy; ...)`: wraps a certified
  PBVI/SARSOP Bellman gap (`upper_bound - lower_bound`) as a composable
  `ResilienceCore.CoarseningBound` fidelity certificate.
- `ResilienceCore.derivation_events` and `ResilienceCore.derivation_ledger` for
  `MDPPolicy`, `AlphaVectorPolicy`, `ContinuousSDPResult`, and `MSEResult`.
"""
module AdaptiveManagementResilienceCoreExt

using AdaptiveManagement: AdaptiveManagement, AlphaVectorPolicy, ContinuousSDPResult,
                          EcologicalMDP, MDPPolicy, MSEResult, policy_transition_matrix
using ResilienceCore: ResilienceCore, CoarseningBound, DerivationEvent, MarkovKernel,
                      ModelLedger, coarsening_bound, derivation_events, derivation_ledger

function ResilienceCore.MarkovKernel(mdp::EcologicalMDP, policy)
    # AdaptiveManagement stores column-stochastic T[next, current];
    # ResilienceCore.MarkovKernel stores row-stochastic P[current, next].
    T_pi = Matrix{Float64}(policy_transition_matrix(mdp, policy))
    return MarkovKernel(permutedims(T_pi))
end

function ResilienceCore.coarsening_bound(pol::AlphaVectorPolicy;
                                         fine_model::Symbol=:exact_pomdp,
                                         coarse_model::Symbol=pol.method,
                                         metric::Symbol=:l1, note::AbstractString="")
    gap = if pol.bellman_gap !== nothing
        pol.bellman_gap
    elseif pol.upper_bound !== nothing && pol.lower_bound !== nothing
        max(0.0, pol.upper_bound - pol.lower_bound)
    else
        throw(ArgumentError("AlphaVectorPolicy from :$(pol.method) carries no certified " *
                            "upper/lower Bellman gap; solve with `solve_sarsop` or " *
                            "`adaptive_value_decomposition`"))
    end
    witness = (; lower_bound=pol.lower_bound, upper_bound=pol.upper_bound,
               n_vectors=size(pol.vectors, 1), iterations=pol.iterations,
               converged=pol.converged)
    msg = isempty(note) ?
          "POMDP Bellman value gap certified by :$(pol.method) (gap=$gap, $(size(pol.vectors, 1)) α-vectors)" :
          String(note)
    return coarsening_bound(fine_model, coarse_model, gap; metric, method=pol.method,
                            witness, note=msg)
end

function ResilienceCore.derivation_events(pol::MDPPolicy)
    ver = pol.converged ? :checked_runtime : :heuristic
    ev = DerivationEvent(:derive, pol.method;
                         inputs=Symbol[:ecological_mdp],
                         witness=(; n_states=length(pol.states),
                                  n_actions=length(pol.actions),
                                  iterations=pol.iterations,
                                  is_randomized=pol.is_randomized),
                         verification=ver, error_bound=max(0.0, pol.residual),
                         note="MDP solved via :$(pol.method) (residual=$(pol.residual))")
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(pol::MDPPolicy)
    return ModelLedger(pol.method, derivation_events(pol),
                       Dict{Symbol,Any}(:source => :adaptive_management_mdp,
                                        :converged => pol.converged))
end

function ResilienceCore.derivation_events(pol::AlphaVectorPolicy)
    has_gap = pol.bellman_gap !== nothing
    ver = has_gap ? :checked_runtime : :heuristic
    eb = has_gap ? max(0.0, pol.bellman_gap) : nothing
    ev = DerivationEvent(:approximate, pol.method;
                         inputs=Symbol[:ecological_pomdp],
                         witness=(; n_states=length(pol.states),
                                  n_vectors=size(pol.vectors, 1),
                                  lower_bound=pol.lower_bound,
                                  upper_bound=pol.upper_bound,
                                  iterations=pol.iterations),
                         verification=ver, error_bound=eb,
                         note="POMDP solved via :$(pol.method) ($(size(pol.vectors, 1)) α-vectors)")
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(pol::AlphaVectorPolicy)
    return ModelLedger(pol.method, derivation_events(pol),
                       Dict{Symbol,Any}(:source => :adaptive_management_pomdp,
                                        :converged => pol.converged))
end

function ResilienceCore.derivation_events(res::ContinuousSDPResult)
    ver = res.converged ? :checked_runtime : :heuristic
    ev = DerivationEvent(:approximate, :continuous_sdp;
                         inputs=Symbol[:continuous_sdp_problem],
                         witness=(; dims=length(res.nodes),
                                  grid_sizes=length.(res.nodes),
                                  interpolation=res.interpolation,
                                  n_quad=length(res.quadrature_nodes),
                                  iterations=res.iterations),
                         verification=ver, error_bound=max(0.0, res.residual),
                         note="Continuous SDP solved via :$(res.interpolation) fitted value iteration")
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(res::ContinuousSDPResult)
    return ModelLedger(:continuous_sdp, derivation_events(res),
                       Dict{Symbol,Any}(:source => :adaptive_management_continuous_sdp,
                                        :converged => res.converged))
end

function ResilienceCore.derivation_events(r::MSEResult)
    ev = DerivationEvent(:derive, r.procedure_name;
                         inputs=Symbol[r.om_name],
                         witness=(; horizon=r.horizon, n_replicates=r.n_replicates,
                                  mean_yield=r.mean_yield, yield_se=r.yield_se,
                                  p_below_blim=r.p_below_blim,
                                  collapse_probability=r.collapse_probability),
                         verification=:checked_runtime,
                         note="Closed-loop MSE of :$(r.procedure_name) on :$(r.om_name) (R=$(r.n_replicates), H=$(r.horizon))")
    return DerivationEvent[ev]
end

function ResilienceCore.derivation_ledger(r::MSEResult)
    return ModelLedger(r.procedure_name, derivation_events(r),
                       Dict{Symbol,Any}(:source => :adaptive_management_mse,
                                        :operating_model => r.om_name))
end

end # module AdaptiveManagementResilienceCoreExt
