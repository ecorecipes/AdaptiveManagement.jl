"""
    AdaptiveManagement

Sequential ecological decision-making under uncertainty: finite-state and constrained Markov
decision processes, scalable partially observable Markov decision processes (QMDP, FIB, PBVI,
Perseus, SARSOP), dual-control multi-model adaptive management, continuous-state stochastic
dynamic programming, ecological model predictive control with particle filtering, harvest
control rules and closed-loop Management Strategy Evaluation (MSE), and conservation real
options.

Depends only on Julia standard libraries, `Distributions`, `EcologicalInterfaces`, `JuMP`
(solver-agnostic; pass any JuMP-compatible solver), and `Tables`, with optional
weak-dependency extensions for `FiniteKernels`, `DecisionAnalysis`, `ResilienceCore`,
`SciMLBase`, and `POMDPs`.

## Conventions

- **Column-stochastic kernels.** Transition matrices `T[a][s′, s] = P(s′ | s, a)` and
  observation kernels `O[a][o, s] = P(o | s, a)` place next states / observations in rows
  and current states in columns, matching `DecisionAnalysis.jl` and `FiniteKernels.jl`.
- **Action-by-state rewards.** Reward and constraint-cost matrices `R[a, s]` place actions
  in rows and states in columns, matching `DecisionAnalysis.PayoffTable`.
- **Reproducible randomness.** Every simulation and randomised solver takes an `AbstractRNG`
  defaulting to a seeded `Random.Xoshiro`.
"""
module AdaptiveManagement

using Distributions: Distributions
import EcologicalInterfaces: with_parameters, apply_action, simulate, outcome,
    parameter_draws, draw_weights, AbstractUtility,
    FunctionUtility, AbstractEcologicalAction, NoIntervention,
    no_intervention
using JuMP: JuMP
using LinearAlgebra: Diagonal, I, SymTridiagonal, dot, eigen, mul!, norm, qr
using Logging: Logging
using Random: AbstractRNG, Xoshiro
using Statistics: mean, quantile, std
using Tables: Tables

# Exceptions
export AdaptiveManagementError, MDPDomainError, POMDPDomainError, ConvergenceError,
    MissingAdaptiveExtensionError

# Re-exported EcologicalInterfaces adapter verbs & traits
export with_parameters, apply_action, simulate, outcome, parameter_draws, draw_weights,
    AbstractUtility, FunctionUtility, AbstractEcologicalAction, NoIntervention,
    no_intervention

# Finite MDPs & Constrained MDPs
export EcologicalMDP, MDPPolicy, FiniteHorizonMDPResult, ConstrainedMDP, CMDPProgram,
    CMDPResult, n_states, n_actions, state_labels, action_labels, transition_matrix,
    policy_action, policy_actions, policy_transition_matrix, bellman_backup,
    value_iteration, policy_iteration, finite_horizon_mdp, evaluate_policy,
    stationary_policy_distribution, expected_hitting_time, simulate_mdp, cmdp_program,
    solve_cmdp

# POMDPs, scalable solvers, adaptive value decomposition & dual-control multi-model AM
export EcologicalPOMDP, AlphaVectorPolicy, AdaptiveValueDecomposition, AdaptiveModelPOMDP,
    PassiveAdaptivePolicy, n_observations, observation_labels, observation_matrix,
    belief_update, alpha_value, alpha_action, prune_alpha_vectors, solve_qmdp, solve_fib,
    solve_pbvi, solve_perseus, solve_sarsop, simulate_pomdp,
    adaptive_value_decomposition, joint_belief, belief_over_models,
    belief_over_physical_states, passive_adaptive_policy, active_adaptive_policy,
    evpi_structural_uncertainty

# Continuous-state SDP & Reed (1979) analytical escapement
export ContinuousSDP, ContinuousSDPResult, quadrature_rule, solve_continuous_sdp,
    evaluate_continuous_policy, simulate_continuous_sdp, reed_optimal_escapement

# Ecological Model Predictive Control & Particle Belief Filter
export ParticleBeliefFilter, ParticleState, init_particle_filter, update_particle_filter,
    particle_mean, particle_quantile, particle_loglikelihood, EcologicalMPC, mpc_action,
    simulate_mpc

# Chance-Constrained / Guardrailed Control & Risk-Sensitive MDPs
export ResilienceGuardrailSpec, GuardrailedCMDP, GuardrailedCMDPProgram,
    GuardrailedCMDPResult, guardrailed_cmdp_program, solve_guardrailed_cmdp,
    RiskSensitiveMDP, RiskSensitiveMDPResult, risk_sensitive_bellman_backup,
    solve_risk_sensitive_mdp, guardrailed_mpc_action, simulate_guardrailed_mpc

# Harvest Control Rules & Closed-Loop Management Strategy Evaluation (MSE)
export AbstractHCR, ConstantEscapementHCR, ConstantRateHCR, HockeyStickHCR,
    ThresholdTriggerHCR, apply_hcr, OperatingModel, ObservationErrorModel,
    ImplementationErrorModel, MPCProcedure, POMDPProcedure, MSEResult, MSEComparison,
    ManagedOperatingModel, MSEReplicateTrajectory, run_mse, compare_procedures,
    mean_biomass_trajectory, mean_catch_trajectory, biomass_quantiles,
    mse_resilience_summary

# Conservation Real Options & Optimal Stopping
export OptimalStoppingProblem, OptimalStoppingResult, geometric_binomial_stopping,
    solve_optimal_stopping, option_value_of_waiting

# Extension bridge stubs & Dynamic VOI comparison
export DynamicVOIComparison, to_decision_analysis, dynamic_evpi, value_of_probing,
    static_vs_dynamic_voi, as_pomdps_mdp, as_pomdps_pomdp

include("errors.jl")
include("mdp.jl")
include("pomdp.jl")
include("continuous_sdp.jl")
include("mpc.jl")
include("guardrailed_control.jl")
include("hcr_mse.jl")
include("real_options.jl")
include("interfaces.jl")

end # module AdaptiveManagement
