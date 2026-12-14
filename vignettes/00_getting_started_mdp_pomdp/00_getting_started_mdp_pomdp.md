# Getting started: finite MDPs, two-state POMDPs, and choosing a solver
Simon Frost

- [An ecological decision problem](#an-ecological-decision-problem)
- [1. A small finite MDP](#1-a-small-finite-mdp)
- [2. A two-state POMDP and a Bayesian belief
  update](#2-a-two-state-pomdp-and-a-bayesian-belief-update)
  - [One step of Bayesian belief
    updating](#one-step-of-bayesian-belief-updating)
  - [Solving for an optimal POMDP
    policy](#solving-for-an-optimal-pomdp-policy)
- [3. Glossary of solvers in
  `AdaptiveManagement.jl`](#3-glossary-of-solvers-in-adaptivemanagementjl)
- [Next steps](#next-steps)

## An ecological decision problem

Suppose a conservation agency manages a habitat patch or threatened
population year by year. At each decision step the manager faces two
linked questions:

1.  **Full observability (MDP):** If we know the ecosystem’s exact
    state—say `degraded`, `recovering`, or `healthy`—which management
    action maximises long-run ecological value net of intervention
    costs?
2.  **Partial observability (POMDP):** What if the species is cryptic
    and we cannot observe whether it is `extant` or `extinct` directly,
    only noisy survey detections (`absent` or `present`)? Then our
    decision must balance *acting to protect the population* against
    *surveying to learn whether it is still there*.

This short tutorial walks through one small Markov decision process
(MDP), one two-state partially observable Markov decision process
(POMDP), a single Bayesian belief update, and a policy comparison,
ending with a glossary of all solvers in `AdaptiveManagement.jl`.

## 1. A small finite MDP

`AdaptiveManagement.jl` uses two simple matrix conventions throughout:

- **Column-stochastic transition matrices**
  `T[a][s′, s] = P(s′ | s, a)`: columns are the *current* state `s`,
  rows are the *next* state `s′`, and every column sums to `1`.
- **Action-by-state reward matrix** `R[a, s]`: rows are actions, columns
  are states.

Consider a 3-state habitat (`:degraded`, `:recovering`, `:healthy`) with
two actions: `:wait` (free, slow natural recovery) and `:restore` (costs
12 units, much faster recovery and lower collapse risk), discounted at
$\gamma = 0.92$.

``` julia
using AdaptiveManagement
using Plots
using Random: Xoshiro
include(joinpath("..", "_common.jl"))

states = [:degraded, :recovering, :healthy]
actions = [:wait, :restore]

# Columns = current state, rows = next state
T_wait = [
    0.80 0.25 0.05;
    0.18 0.60 0.25;
    0.02 0.15 0.70
]
T_restore = [
    0.25 0.05 0.01;
    0.50 0.35 0.09;
    0.25 0.60 0.90
]

# Rows = actions, columns = states
R = [
    5.0 20.0 45.0;   # :wait
    -7.0 8.0 33.0    # :restore (intervention cost = 12)
]

mdp = EcologicalMDP(states, actions, [T_wait, T_restore], R; discount = 0.92, baseline = :wait)

pol_pi = policy_iteration(mdp)
pol_vi = value_iteration(mdp; tol = 1.0e-10)
pi_stat = stationary_policy_distribution(mdp, pol_pi)

md_table(
    ["state", "optimal action", "V* (policy iter)", "V* (value iter)", "stationary share"],
    [
        [s, policy_action(pol_pi, s), pol_pi.values[i], pol_vi.values[i], pi_stat[i]]
        for (i, s) in enumerate(states)
    ];
    digits = 3,
)
```

| state | optimal action | V\* (policy iter) | V\* (value iter) | stationary share |
|:---|---:|---:|---:|---:|
| `degraded` | `restore` | 326.889 | 326.889 | 0.062 |
| `recovering` | `restore` | 361.352 | 361.352 | 0.295 |
| `healthy` | `wait` | 402.101 | 402.101 | 0.642 |

Exact `policy_iteration` and iterative `value_iteration` agree to
numerical tolerance: it pays to `:restore` when the patch is `:degraded`
or `:recovering`, and to switch back to `:wait` once it reaches
`:healthy`. Under that optimal policy, the patch spends roughly
three-quarters of the long run in the `:healthy` state. We can verify
this by forward simulation with `simulate_mdp`:

``` julia
sim = simulate_mdp(mdp, pol_pi, :degraded; horizon = 25, rng = Xoshiro(7))
healthy_frac = count(==(:healthy), sim.states) / length(sim.states)

md_table(
    ["quantity", "value"],
    [
        ["initial state", sim.states[1]],
        ["final state (t = 25)", sim.states[end]],
        ["fraction of steps healthy", healthy_frac],
        ["discounted return", sim.discounted_return],
    ];
    digits = 3,
)
```

| quantity                  |        value |
|:--------------------------|-------------:|
| initial state             |   `degraded` |
| final state (t = 25)      | `recovering` |
| fraction of steps healthy |        0.769 |
| discounted return         |      322.881 |

## 2. A two-state POMDP and a Bayesian belief update

Now suppose we manage a cryptic species that is either `:extant` or
`:extinct` (absorbing). Each year we choose `:wait`, `:manage` (halving
annual extinction risk from 12% to 4% at a cost of 15), or `:survey`
(costing 8, raising detection probability when extant from 5% to 80%).
Observations (`:absent` or `:present`) are emitted from the state
*after* the year’s transition (`signal_of = :next`).

``` julia
p_states = [:extant, :extinct]
p_actions = [:wait, :manage, :survey]
p_obs = [:absent, :present]

trans(q) = [1.0 - q 0.0; q 1.0]
detect(d) = [1.0 - d 1.0; d 0.0]

R_pomdp = [
    100.0 0.0;    # :wait
    85.0 -15.0;   # :manage
    92.0 -8.0     # :survey
]

pomdp = EcologicalPOMDP(
    p_states, p_actions, p_obs,
    (; wait = trans(0.12), manage = trans(0.04), survey = trans(0.12)),
    (; wait = detect(0.05), manage = detect(0.05), survey = detect(0.80)),
    R_pomdp;
    discount = 0.92,
    baseline = :wait,
    signal_of = :next,
)
```

    EcologicalPOMDP{Float64}(2 states × 3 actions × 2 obs, γ=0.92, signal_of=:next)

### One step of Bayesian belief updating

In a POMDP, the manager tracks a **belief vector**
$b = [P(\text{extant}), P(\text{extinct})]$. Starting from
$b_0 = [0.60, 0.40]$, `belief_update` propagates $b_0$ through the
action’s transition kernel and conditions on the observation via Bayes’
rule:

``` julia
b0 = [0.60, 0.40]
b_surv_abs, p_surv_abs = belief_update(pomdp, b0, :survey, :absent)
b_surv_pres, p_surv_pres = belief_update(pomdp, b0, :survey, :present)
b_man_abs, p_man_abs = belief_update(pomdp, b0, :manage, :absent)

md_table(
    ["action", "observation", "P(obs | b0, a)", "posterior P(extant)"],
    [
        [:survey, :absent, p_surv_abs, b_surv_abs[1]],
        [:survey, :present, p_surv_pres, b_surv_pres[1]],
        [:manage, :absent, p_man_abs, b_man_abs[1]],
    ];
    digits = 4,
)
```

action \| observation \| P(obs \| b0, a) \| posterior P(extant) \|
\|:–\|–:\|–:\|–:\| \| `survey` \| `absent` \| 0.5776 \| 0.1828 \| \|
`survey` \| `present` \| 0.4224 \| 1 \| \| `manage` \| `absent` \|
0.9712 \| 0.5634 \|

A negative dedicated survey (`:survey`, `:absent`) is strong evidence of
extinction, dropping $P(\text{extant})$ from `0.60` down to `0.183`,
whereas a sighting (`:present`) confirms presence with probability
`1.0`. Under `:manage`, passive detection is only 5%, so a non-detection
barely changes our belief.

### Solving for an optimal POMDP policy

Point-based solvers represent the POMDP value function as the upper
envelope of linear **$\alpha$-vectors**,
$V(b) = \max_k \alpha_k^\top b$, each tagged with its optimal action.
Here we compare `solve_pbvi` and `solve_sarsop` (which also certifies an
optimality gap between its lower and upper bounds):

``` julia
pol_pbvi = solve_pbvi(pomdp; b0 = b0, n_beliefs = 51, max_iter = 80, rng = Xoshiro(1))
pol_sarsop = solve_sarsop(pomdp, b0; tol = 0.25, max_iter = 80, rng = Xoshiro(1))
pol_qmdp = solve_qmdp(pomdp)

grid = collect(0.0:0.05:1.0)
vals_pbvi = [alpha_value(pol_pbvi, [p, 1.0 - p]) for p in grid]
acts_pbvi = [alpha_action(pol_pbvi, [p, 1.0 - p]) for p in grid]
vals_qmdp = [alpha_value(pol_qmdp, [p, 1.0 - p]) for p in grid]

md_table(
    ["solver", "V(b0 = [0.6, 0.4])", "action at b0", "alpha vectors", "certified gap"],
    [
        ["PBVI", alpha_value(pol_pbvi, b0), alpha_action(pol_pbvi, b0),
         size(pol_pbvi.vectors, 1), "-"],
        ["SARSOP", alpha_value(pol_sarsop, b0), alpha_action(pol_sarsop, b0),
         size(pol_sarsop.vectors, 1), pol_sarsop.bellman_gap],
        ["QMDP (upper bound)", alpha_value(pol_qmdp, b0), alpha_action(pol_qmdp, b0),
         size(pol_qmdp.vectors, 1), "-"],
    ];
    digits = 3,
)
```

| solver | V(b0 = \[0.6, 0.4\]) | action at b0 | alpha vectors | certified gap |
|:---|---:|---:|---:|---:|
| PBVI | 379.74 | `manage` | 11 | \- |
| SARSOP | 379.725 | `manage` | 15 | 0.23 |
| QMDP (upper bound) | 430.644 | `manage` | 3 | \- |

Plotting the value function across $P(\text{extant}) \in [0, 1]$ shows
the classic three-zone conservation policy: `:wait` when extinction is
nearly certain, `:survey` at intermediate beliefs where information
resolves the choice, and `:manage` once presence is likely enough to
justify direct protection.

``` julia
p_val = plot(
    grid, vals_pbvi;
    label = "PBVI lower bound", xlabel = "Belief P(extant)",
    ylabel = "Discounted expected value",
    title = "Two-state cryptic species POMDP value and policy",
    color = :steelblue,
)
plot!(p_val, grid, vals_qmdp; label = "QMDP upper bound", linestyle = :dash, color = :gray40)

action_colors = Dict(:wait => :firebrick, :survey => :darkorange, :manage => :forestgreen)
for a in p_actions
    idx = findall(==(a), acts_pbvi)
    isempty(idx) && continue
    scatter!(
        p_val, grid[idx], vals_pbvi[idx];
        label = "Optimal: $(a)", color = action_colors[a], markersize = 5,
    )
end
png_figure(p_val)
```

![](00_getting_started_mdp_pomdp_files/figure-commonmark/cell-7-output-1.png)

## 3. Glossary of solvers in `AdaptiveManagement.jl`

| Solver / function | Problem class | What it computes & when to use it |
|:---|:---|:---|
| `policy_iteration`, `value_iteration` | Infinite-horizon finite MDP | Exact optimal stationary policy for discrete states & actions; `policy_iteration` preserves exact `Rational` arithmetic. |
| `finite_horizon_mdp` | Finite-horizon finite MDP | Exact non-stationary backward-induction schedule over $H$ steps (supports $\gamma = 1$). |
| `solve_cmdp` | Constrained MDP (Altman 1999) | Occupation-measure linear program via `JuMP` maximising reward subject to expected budget/effort constraints. |
| `solve_guardrailed_cmdp` | Chance-constrained MDP | Occupation-measure LP enforcing probabilistic resilience guardrails with LP dual shadow prices and coerced-resilience diagnostics. |
| `solve_risk_sensitive_mdp` | Risk-sensitive MDP | Entropic (exponential utility) or coherent CVaR Bellman backups penalising worst-case ecological tail outcomes. |
| `solve_qmdp`, `solve_fib` | POMDP upper bounds | Fast approximate α-vector policies & tight upper bounds (`FIB` tightens `QMDP` across observation kernels). |
| `solve_pbvi`, `solve_perseus` | Scalable POMDP lower bounds | Point-based value iteration (deterministic or randomised backups) scaling to multi-patch POMDPs. |
| `solve_sarsop` | Certified POMDP solver | Anytime belief-tree solver maintaining both an α-vector lower bound and a sawtooth upper bound with explicit gap certification. |
| `passive_adaptive_policy`, `active_adaptive_policy` | Multi-model adaptive management | Lifts competing `EcologicalMDP`s into `AdaptiveModelPOMDP` to separate passive learning from active dual-control probing. |
| `solve_continuous_sdp`, `reed_optimal_escapement` | Continuous-state SDP | 1D/2D fitted value iteration with Gaussian quadrature and analytical Reed (1979) optimal constant escapement. |
| `mpc_action`, `guardrailed_mpc_action` | Nonlinear receding-horizon MPC | Online control with state floors, rate limits, and optional particle-filter (`ParticleBeliefFilter`) chance constraints. |
| `run_mse`, `compare_procedures` | Closed-loop MSE | Common-Random-Numbers simulation comparing HCRs, MPC, and POMDP procedures under observation, process, and implementation error. |
| `solve_optimal_stopping` | Conservation real options | Exact Markov, binomial-lattice, or continuous-state optimal stopping and `option_value_of_waiting` for irreversible decisions. |

## Next steps

- Continue to [Guardrailed control, risk-sensitive MDPs, closed-loop
  MSE, and dynamic
  VOI](../04_guardrails_risk_mse_and_voi/04_guardrails_risk_mse_and_voi.md)
  to explore probabilistic resilience guardrails, CVaR risk aversion,
  closed-loop MSE stress-testing, and dynamic value of information.
- Explore the three full ecological case studies: [Chadès et al. (2008)
  cryptic species and multi-patch
  POMDPs](../01_ecology_chades2008_and_multipatch_pomdp/01_ecology_chades2008_and_multipatch_pomdp.md),
  [Reed (1979) escapement and mallard
  AHM](../02_ecology_reed1979_and_mallard_ahm/02_ecology_reed1979_and_mallard_ahm.md),
  and [Marescot et al. (2013) constrained MDPs, real options, and
  fisheries
  MSE/MPC](../03_ecology_marescot2013_mse_mpc/03_ecology_marescot2013_mse_mpc.md).
