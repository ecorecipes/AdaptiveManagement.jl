# MPC, Particle Filtering, HCRs and MSE

Receding-horizon Ecological Model Predictive Control with SIR particle belief filtering,
canonical fisheries and conservation Harvest Control Rules, and Punt et al. (2016)
closed-loop Management Strategy Evaluation.

## Particle belief filtering

```@docs
ParticleBeliefFilter
ParticleState
init_particle_filter
update_particle_filter
particle_mean
particle_quantile
particle_loglikelihood
```

## Ecological Model Predictive Control

```@docs
EcologicalMPC
mpc_action
simulate_mpc
guardrailed_mpc_action
simulate_guardrailed_mpc
```

## Harvest Control Rules

```@docs
AbstractHCR
ConstantEscapementHCR
ConstantRateHCR
HockeyStickHCR
ThresholdTriggerHCR
apply_hcr
```

## Closed-loop Management Strategy Evaluation (MSE)

```@docs
OperatingModel
ObservationErrorModel
ImplementationErrorModel
MPCProcedure
POMDPProcedure
MSEResult
MSEComparison
ManagedOperatingModel
MSEReplicateTrajectory
run_mse
compare_procedures
mean_biomass_trajectory
mean_catch_trajectory
biomass_quantiles
mse_resilience_summary
```
