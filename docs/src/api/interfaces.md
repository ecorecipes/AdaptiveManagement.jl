# Interfaces, Extensions and Exceptions

## Package overview

```@docs
AdaptiveManagement
```

## Model-to-decision adapter verbs (`EcologicalInterfaces`)

```@docs
with_parameters
apply_action
simulate
outcome
parameter_draws
draw_weights
AbstractEcologicalAction
NoIntervention
no_intervention
AbstractUtility
FunctionUtility
```

## Ecosystem bridges and extension stubs

```@docs
to_decision_analysis
as_pomdps_mdp
as_pomdps_pomdp
```

When the corresponding weak dependencies are loaded, `AdaptiveManagement.jl` activates five
extensions:

- `AdaptiveManagementFiniteKernelsExt` (`using FiniteKernels`): construct `EcologicalMDP` /
  `EcologicalPOMDP` directly from `FiniteKernels.FiniteKernel`s, export closed-loop
  transition kernels as `FiniteKernel`, and execute `belief_update` via
  `FiniteKernels.invert_kernel`.
- `AdaptiveManagementDecisionAnalysisExt` (`using DecisionAnalysis`): bidirectional
  conversion with `DecisionAnalysis.PayoffTable`, `DecisionAnalysis.DecisionProblem`,
  `DecisionAnalysis.adaptive_management`, and `DecisionAnalysis.OutcomeTable(::MSEComparison)`.
- `AdaptiveManagementResilienceCoreExt` (`using ResilienceCore`): export closed-loop
  `ResilienceCore.MarkovKernel`s, `ResilienceCore.CoarseningBound` Bellman-gap certificates
  from `AlphaVectorPolicy`, and `derivation_events` / `derivation_ledger` provenance trails.
- `AdaptiveManagementSciMLBaseExt` (`using SciMLBase`): wrap `SciMLBase.ODEProblem` and
  `SciMLBase.SDEProblem` directly as discrete-step [`OperatingModel`](@ref)s for
  [`run_mse`](@ref) and deterministic forecast dynamics for [`EcologicalMPC`](@ref).
- `AdaptiveManagementPOMDPsExt` (`using POMDPs, POMDPTools`): wrap [`EcologicalMDP`](@ref),
  [`EcologicalPOMDP`](@ref), and [`AdaptiveModelPOMDP`](@ref) as native `POMDPs.MDP` /
  `POMDPs.POMDP` models via [`as_pomdps_mdp`](@ref) and [`as_pomdps_pomdp`](@ref),
  interoperating directly with `DiscreteValueIteration.jl` and `NativeSARSOP.jl`.

## Exceptions (ADR 0013)

```@docs
AdaptiveManagementError
MDPDomainError
POMDPDomainError
ConvergenceError
MissingAdaptiveExtensionError
```
