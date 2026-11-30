# POMDPs and Multi-Model Adaptive Management

Scalable pure-Julia POMDP solvers (QMDP, FIB, PBVI, Perseus, SARSOP), adaptive value
decompositions, and dual-control structural-uncertainty adaptive management (Williams 2011;
Nichols et al. 2007; Chadès et al. 2012).

## POMDP model and belief-space algebra

```@docs
EcologicalPOMDP
AlphaVectorPolicy
n_observations
observation_labels
observation_matrix
belief_update
alpha_value
alpha_action
prune_alpha_vectors
```

## Scalable solvers and value decomposition

```@docs
solve_qmdp
solve_fib
solve_pbvi
solve_perseus
solve_sarsop
simulate_pomdp
AdaptiveValueDecomposition
adaptive_value_decomposition
```

## Dual-control multi-model adaptive management

```@docs
AdaptiveModelPOMDP
PassiveAdaptivePolicy
joint_belief
belief_over_models
belief_over_physical_states
passive_adaptive_policy
active_adaptive_policy
evpi_structural_uncertainty
```
