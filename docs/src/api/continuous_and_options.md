# Continuous-State SDP and Real Options

Continuous-state stochastic dynamic programming (1D & 2D) with Gauss quadrature and
analytical Reed (1979) / Clark (1990) escapement verification, together with conservation
real options and optimal stopping.

## Continuous-state stochastic dynamic programming

```@docs
ContinuousSDP
ContinuousSDPResult
quadrature_rule
solve_continuous_sdp
evaluate_continuous_policy
simulate_continuous_sdp
reed_optimal_escapement
```

## Conservation real options and optimal stopping

```@docs
OptimalStoppingProblem
OptimalStoppingResult
geometric_binomial_stopping
solve_optimal_stopping
option_value_of_waiting
```
