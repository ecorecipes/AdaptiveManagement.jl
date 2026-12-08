# Changelog

All notable changes to `AdaptiveManagement.jl` are documented in this file.

## [0.1.4] - 2026-12-08

### Fixed
- **`ParticleBeliefFilter` evidence handling:** Individual particles with `-Inf` observation
  log-likelihood now receive exact `0.0` weight instead of being clamped to `-1e6`. When all
  particles have zero observation likelihood (impossible evidence) or `obs_logpdf` returns
  `NaN` / `+Inf`, `update_particle_filter` throws a typed `POMDPDomainError` rather than
  silently resetting weights to uniform.
- **Exact SMC marginal log-likelihood & Rao–Blackwellised pre-resampling summaries:**
  `ParticleState` now records exact incremental (`loglik_increment`) and cumulative
  (`loglik`, accessed via `particle_loglikelihood`) SMC marginal log-likelihood estimates,
  along with the weighted pre-resampling ensemble (`pre_resample_particles`,
  `pre_resample_weights`, `pre_resample_ess`, `resampled`). Posterior summaries
  (`particle_mean`, `particle_quantile`, and guardrailed MPC chance-constraint evaluation)
  evaluate on the weighted pre-resampling ensemble to eliminate resampling Monte Carlo noise
  and exclude zero-weight particles.
- **Particle filter RNG stream hygiene:** `ParticleBeliefFilter` now holds an internal
  `rng` stream (defaulting to `Xoshiro(1)`) used by `init_particle_filter` and
  `update_particle_filter` whenever callers omit an explicit `rng`, preventing silent
  repetition of identical `Xoshiro(1)` draws across sequential updates.
- **Deterministic finite-horizon `adaptive_value_decomposition`:** Uses exact deterministic
  finite-horizon open-loop α-vector dynamic programming (when pruned cardinality remains
  bounded) and budgeted exact memoised passive-policy evaluation (including `H > 15`
  problems with compact reachable belief trees) before falling back to PBVI/MC.

## [0.1.3] - 2026-12-04

- Added guardrailed CMDP/MPC, risk-sensitive MDPs (entropic & CVaR), dynamic VOI bridge,
  and closed-loop MSE latent-resilience tracking.
