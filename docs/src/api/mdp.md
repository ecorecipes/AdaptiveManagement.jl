# MDPs and Constrained MDPs

Exact finite-state, finite-action discrete-time Markov decision processes and Altman (1999)
occupation-measure constrained MDPs via solver-agnostic JuMP linear programmes.

## Model and accessors

```@docs
EcologicalMDP
MDPPolicy
FiniteHorizonMDPResult
n_states
n_actions
state_labels
action_labels
transition_matrix
policy_action
policy_actions
policy_transition_matrix
```

## Exact dynamic programming solvers and analysis

```@docs
bellman_backup
value_iteration
policy_iteration
finite_horizon_mdp
evaluate_policy
stationary_policy_distribution
expected_hitting_time
simulate_mdp
```

## Constrained MDPs (JuMP occupation-measure LP)

```@docs
ConstrainedMDP
CMDPProgram
CMDPResult
cmdp_program
solve_cmdp
```

## Guardrailed (chance-constrained) MDPs

```@docs
ResilienceGuardrailSpec
GuardrailedCMDP
GuardrailedCMDPProgram
GuardrailedCMDPResult
guardrailed_cmdp_program
solve_guardrailed_cmdp
```

## Risk-sensitive MDPs (entropic and coherent CVaR)

```@docs
RiskSensitiveMDP
RiskSensitiveMDPResult
risk_sensitive_bellman_backup
solve_risk_sensitive_mdp
```
