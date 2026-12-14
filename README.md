# AdaptiveManagement.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://ecorecipes.github.io/AdaptiveManagement.jl/dev/)
[![Build Status](https://github.com/ecorecipes/AdaptiveManagement.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/ecorecipes/AdaptiveManagement.jl/actions/workflows/CI.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Sequential ecological decision-making under uncertainty: finite-state and constrained Markov
decision processes, scalable partially observable Markov decision processes (QMDP, FIB, PBVI,
Perseus, SARSOP), dual-control multi-model adaptive management, continuous-state stochastic
dynamic programming, ecological model predictive control with particle filtering, harvest
control rules and closed-loop Management Strategy Evaluation (MSE), and conservation real
options.

Strictly **Catlab-free core (ADR 0009)**: hard dependencies are Julia standard libraries,
`Distributions`, `EcologicalInterfaces`, `JuMP` (solver-agnostic; no solver in `[deps]`),
and `Tables`. All core MDP, POMDP, continuous-SDP, MPC, HCR/MSE, and real-options solvers
run in pure Julia with zero external solver required, while `ConstrainedMDP` accepts any
MathOptInterface solver (e.g. `HiGHS`). Optional weak-dependency extensions integrate
`FiniteKernels.jl`, `DecisionAnalysis.jl`, `ResilienceCore.jl`, `SciMLBase.jl`, and
`POMDPs.jl` / `POMDPTools.jl` (`as_pomdps_mdp`, `as_pomdps_pomdp`).

## Features

- **Finite MDPs, Guardrailed CMDPs & Risk-Sensitive Control:** `EcologicalMDP`,
  `value_iteration`, `policy_iteration` (preserving exact `Rational` arithmetic when inputs
  are rational), `finite_horizon_mdp`, `evaluate_policy`, `stationary_policy_distribution`,
  `expected_hitting_time`, `simulate_mdp`, Altman (1999) occupation-measure `ConstrainedMDP`
  (`cmdp_program`, `solve_cmdp`), chance-constrained `GuardrailedCMDP` with LP dual shadow
  prices and coerced-resilience detection (`ResilienceGuardrailSpec`,
  `guardrailed_cmdp_program`, `solve_guardrailed_cmdp`), and entropic / coherent CVaR
  `RiskSensitiveMDP` (`risk_sensitive_bellman_backup`, `solve_risk_sensitive_mdp`).
- **Scalable POMDPs:** `EcologicalPOMDP` (supporting both `signal_of = :next` and `:current`),
  exact `belief_update`, `prune_alpha_vectors`, `solve_qmdp`, `solve_fib`, `solve_pbvi`,
  `solve_perseus`, `solve_sarsop` (anytime sawtooth upper bound certifying
  $V_{\text{upper}}(b_0) - V_{\text{lower}}(b_0) \le \varepsilon$), `simulate_pomdp`, and
  `adaptive_value_decomposition` ($V_{\text{fixed}} \le V_{\text{passive}} \le V_{\text{active}}
  \le V_{\text{upper}} \le V_{\text{FIB}} \le V_{\text{QMDP}} \le V_{\text{perfect}}$).
- **Dual-Control Multi-Model Adaptive Management:** `AdaptiveModelPOMDP` automatically lifts
  $M$ competing ecological `EcologicalMDP`s into the joint $(\mathcal{X} \times \mathcal{M})$
  POMDP (Williams 2011; Nichols et al. 2007; Chadès et al. 2012), with
  `passive_adaptive_policy`, `active_adaptive_policy`, `belief_over_models`,
  `evpi_structural_uncertainty`, and the `DecisionAnalysis.jl` dynamic-vs-static VOI bridge
  (`DynamicVOIComparison`, `dynamic_evpi`, `value_of_probing`, `static_vs_dynamic_voi`).
- **Continuous-State SDP:** 1D & 2D `ContinuousSDP` solved by fitted value iteration with
  Gauss–Hermite / Gauss–Legendre quadrature, `:linear` and `:chebyshev` collocation,
  `evaluate_continuous_policy`, `simulate_continuous_sdp`, and analytical
  `reed_optimal_escapement` (Reed 1979; Clark 1990).
- **Ecological MPC & Particle Filtering:** `EcologicalMPC`, `mpc_action`, `simulate_mpc`,
  particle-filter chance-constrained `guardrailed_mpc_action` and `simulate_guardrailed_mpc`
  (with graceful maximum-safety fallback), viability state-floor constraints, TAC rate
  limits, and `ParticleBeliefFilter` (SIR with systematic resampling).
- **Harvest Control Rules & Closed-Loop MSE:** `ConstantEscapementHCR`, `ConstantRateHCR`,
  `HockeyStickHCR`, `ThresholdTriggerHCR`, `OperatingModel`, `ObservationErrorModel`,
  `ImplementationErrorModel`, `MPCProcedure`, `POMDPProcedure`, `run_mse` (with optional
  latent-resilience guardrail tracking and `mse_resilience_summary`), and CRN
  `compare_procedures` (Punt et al. 2016) with `Tables.jl` and `EcologicalInterfaces` support.
- **Conservation Real Options:** `OptimalStoppingProblem`, `geometric_binomial_stopping`,
  `solve_optimal_stopping`, and `option_value_of_waiting`.

## Installation

Requires Julia 1.13 or later:

```julia
using Pkg
Pkg.add(url="https://github.com/ecorecipes/AdaptiveManagement.jl")
```

## Vignettes

Two introductory/topic tutorials and three executed ecological case studies live in
`vignettes/` (each rendered to `.md` and synced to `docs/src/tutorials/`):

### Tutorials

0. [Getting started: finite MDPs, two-state POMDPs, and choosing a solver](vignettes/00_getting_started_mdp_pomdp/00_getting_started_mdp_pomdp.md)
4. [Guardrailed control, risk-sensitive MDPs, closed-loop MSE, and dynamic VOI](vignettes/04_guardrails_risk_mse_and_voi/04_guardrails_risk_mse_and_voi.md)

### Case studies

1. [Cryptic species monitoring and multi-patch metapopulation POMDPs (Chadès et al. 2008)](vignettes/01_ecology_chades2008_and_multipatch_pomdp/01_ecology_chades2008_and_multipatch_pomdp.md)
2. [Optimal constant escapement and dual-control adaptive harvest management (Reed 1979; Nichols et al. 2007)](vignettes/02_ecology_reed1979_and_mallard_ahm/02_ecology_reed1979_and_mallard_ahm.md)
3. [Constrained conservation MDPs, real options, and closed-loop fisheries MSE with MPC (Marescot et al. 2013; Punt et al. 2016)](vignettes/03_ecology_marescot2013_mse_mpc/03_ecology_marescot2013_mse_mpc.md)

## Cross-Language Validation

Numerical parity against R (`MDPtoolbox`, `pomdp` / `pomdp-solve`), independent Python
(`NumPy` / `SciPy` HiGHS LP, belief trees, `brentq`, continuous SDP, binomial lattices), and
Julia (`DiscreteValueIteration.jl`, `NativeSARSOP.jl` via `AdaptiveManagementPOMDPsExt`) is
documented in [validation/README.md](validation/README.md) and checked in pure Julia via
JSON fixtures in `test/test_validation.jl` (with zero R or Python dependency at test time).

## Licence

MIT.
