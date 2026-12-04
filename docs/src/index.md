# AdaptiveManagement.jl

Sequential ecological decision-making under uncertainty: finite-state and constrained Markov
decision processes, scalable partially observable Markov decision processes (QMDP, FIB, PBVI,
Perseus, SARSOP), dual-control multi-model adaptive management, continuous-state stochastic
dynamic programming, ecological model predictive control with particle belief filtering,
harvest control rules and closed-loop Management Strategy Evaluation (MSE), and conservation
real options.

Its hard dependencies are Julia standard libraries, `Distributions`, `EcologicalInterfaces`,
`JuMP` (solver-agnostic; pass any JuMP-compatible solver), and `Tables`. Optional
weak-dependency extensions bridge directly to `FiniteKernels.jl`, `DecisionAnalysis.jl`,
`ResilienceCore.jl`, `SciMLBase.jl`, and `POMDPs.jl`.

## Overview

| module | key types and functions | purpose |
|:--|:--|:--|
| Finite MDPs & CMDPs | [`EcologicalMDP`](@ref), [`value_iteration`](@ref), [`policy_iteration`](@ref), [`finite_horizon_mdp`](@ref), [`ConstrainedMDP`](@ref), [`cmdp_program`](@ref), [`solve_cmdp`](@ref), [`GuardrailedCMDP`](@ref), [`solve_guardrailed_cmdp`](@ref), [`RiskSensitiveMDP`](@ref), [`solve_risk_sensitive_mdp`](@ref) | Exact infinite- and finite-horizon dynamic programming, hitting times, Altman (1999) constrained MDPs, chance-constrained resilience guardrails with LP dual shadow prices, and entropic / coherent CVaR risk-sensitive Bellman backups |
| Scalable POMDPs | [`EcologicalPOMDP`](@ref), [`belief_update`](@ref), [`solve_qmdp`](@ref), [`solve_fib`](@ref), [`solve_pbvi`](@ref), [`solve_perseus`](@ref), [`solve_sarsop`](@ref), [`adaptive_value_decomposition`](@ref) | Pure-Julia α-vector and anytime sawtooth belief-tree solvers scaling to dozens–hundreds of states with certified upper/lower bounds |
| Multi-model dual control | [`AdaptiveModelPOMDP`](@ref), [`passive_adaptive_policy`](@ref), [`active_adaptive_policy`](@ref), [`evpi_structural_uncertainty`](@ref), [`static_vs_dynamic_voi`](@ref), [`dynamic_evpi`](@ref), [`value_of_probing`](@ref) | Williams (2011) / Nichols et al. (2007) structural-uncertainty lifting over competing ecological models `X × M` and dynamic-vs-static VOI bridge to `DecisionAnalysis.jl` |
| Continuous-state SDP | [`ContinuousSDP`](@ref), [`solve_continuous_sdp`](@ref), [`evaluate_continuous_policy`](@ref), [`reed_optimal_escapement`](@ref) | 1D & 2D fitted value iteration with Gauss–Hermite / Gauss–Legendre quadrature, linear & Chebyshev collocation, and Reed (1979) analytical escapement |
| MPC & particle filtering | [`EcologicalMPC`](@ref), [`mpc_action`](@ref), [`simulate_mpc`](@ref), [`guardrailed_mpc_action`](@ref), [`simulate_guardrailed_mpc`](@ref), [`ParticleBeliefFilter`](@ref), [`update_particle_filter`](@ref) | Receding-horizon nonlinear ecological control with viability state floors, probabilistic particle-filter resilience guardrails, and SIR particle belief state estimation |
| HCRs & closed-loop MSE | [`ConstantEscapementHCR`](@ref), [`ConstantRateHCR`](@ref), [`HockeyStickHCR`](@ref), [`ThresholdTriggerHCR`](@ref), [`OperatingModel`](@ref), [`run_mse`](@ref), [`compare_procedures`](@ref), [`mse_resilience_summary`](@ref) | Punt et al. (2016) closed-loop Management Strategy Evaluation under Common Random Numbers with observation/implementation error and latent-resilience guardrail tracking |
| Real options | [`OptimalStoppingProblem`](@ref), [`geometric_binomial_stopping`](@ref), [`solve_optimal_stopping`](@ref), [`option_value_of_waiting`](@ref) | Exact Markov, binomial-lattice, and continuous-state optimal stopping for irreversible conservation investments |

## Quick start

```jldoctest
julia> using AdaptiveManagement

julia> T_wait = [1.0 0.25; 0.0 0.75];

julia> T_act = [1.0 0.05; 0.0 0.95];

julia> mdp = EcologicalMDP([:extinct, :extant], [:wait, :manage],
                           [T_wait, T_act], [0.0 100.0; -10.0 90.0];
                           discount=0.95, baseline=:wait);

julia> pol = policy_iteration(mdp);

julia> policy_actions(pol)
2-element Vector{Symbol}:
 :wait
 :manage

julia> a, b, γ = 3.0, 0.02, 0.95;

julia> round(reed_optimal_escapement(S -> a * S / (1 + b * S),
                                     S -> a / (1 + b * S)^2, γ); digits=2)
34.41
```

## Conventions

- **Column-stochastic kernels.** Transition matrices `T[a][s′, s] = P(s′ | s, a)` and
  observation matrices `O[a][o, s] = P(o | s, a)` put outputs (next state or observation)
  in rows and current states in columns, matching `DecisionAnalysis.jl` and `FiniteKernels.jl`.
- **Action-by-state rewards.** Reward matrices `R[a, s]` and constraint cost matrices
  `C[a, s]` put actions in rows and states in columns, matching `DecisionAnalysis.PayoffTable`.
- **Observation timing (`signal_of`).** `:next` (default, standard POMDP and Chadès et al. 2008)
  emits observations from `s′` after transition `T[a]`; `:current` emits observations
  from `s` before transition `T[a]`, matching `DecisionAnalysis.adaptive_management`.
- **Reproducible randomness.** All simulations and randomised solvers accept an `AbstractRNG`
  defaulting to a seeded `Random.Xoshiro`.
