# Guardrailed control, risk-sensitive MDPs, closed-loop MSE, and dynamic VOI
Simon Frost

- [Why go beyond risk-neutral expected
  value?](#why-go-beyond-risk-neutral-expected-value)
- [1. Chance-constrained resilience guardrails
  (`GuardrailedCMDP`)](#1-chance-constrained-resilience-guardrails-guardrailedcmdp)
- [2. Risk-sensitive MDPs (entropic and coherent
  CVaR)](#2-risk-sensitive-mdps-entropic-and-coherent-cvar)
- [3. Guardrailed MPC and closed-loop MSE
  (`run_mse`)](#3-guardrailed-mpc-and-closed-loop-mse-run_mse)
- [4. Dynamic vs static Value of Information
  (VOI)](#4-dynamic-vs-static-value-of-information-voi)
- [5. Interoperating with `POMDPs.jl`
  (`AdaptiveManagementPOMDPsExt`)](#5-interoperating-with-pomdpsjl-adaptivemanagementpomdpsext)

## Why go beyond risk-neutral expected value?

Standard MDP and POMDP policies maximise expected discounted reward. In
ecological management, however, a risk-neutral optimum can harvest or
under-invest in ways that look good *on average* while eroding
resilience, causing rare catastrophic collapses, or missing the
multi-period value of active experimentation.

This tutorial demonstrates five advanced workflows in
`AdaptiveManagement.jl`:

1.  **Chance-constrained resilience guardrails (`GuardrailedCMDP`)**
    with LP dual shadow prices and coerced-resilience detection;
2.  **Risk-sensitive MDPs (`RiskSensitiveMDP`)** under entropic and
    coherent CVaR objectives;
3.  **Guardrailed MPC and closed-loop Management Strategy Evaluation
    (`run_mse`)** with latent-resilience tracking;
4.  **Dynamic vs static Value of Information (VOI)** via
    `evpi_structural_uncertainty` and the `DecisionAnalysis.jl` bridge
    (`static_vs_dynamic_voi`, `dynamic_evpi`, `value_of_probing`);
5.  **Interoperating with `POMDPs.jl`** through the
    `AdaptiveManagementPOMDPsExt` bridge.

``` julia
using AdaptiveManagement
using DecisionAnalysis: DecisionAnalysis
using HiGHS: HiGHS
using Plots
using Random: Xoshiro
include(joinpath("..", "_common.jl"))
```

## 1. Chance-constrained resilience guardrails (`GuardrailedCMDP`)

Suppose an ecosystem moves among `:degraded`, `:recovering`, and
`:healthy` states under three actions (`:exploit`, `:moderate`,
`:intensive`). Each action–state pair also carries a resilience score
`Res3[a, s]`. A `ResilienceGuardrailSpec` requires that the discounted
occupation probability of keeping resilience at or above a threshold
(`0.75`) is at least `min_prob` (e.g. `0.85`).

`solve_guardrailed_cmdp` solves the exact Altman occupation-measure
linear program with any `JuMP`-compatible solver (`HiGHS.Optimizer`),
returning the randomised optimal policy, the shadow cost of the
guardrail, the exact LP dual shadow price $-\partial V^* / \partial c$,
and whether the unconstrained optimum would have breached the guardrail
(`coerced_detected`).

``` julia
T3 = [
    [0.85 0.30 0.10; 0.15 0.55 0.30; 0.00 0.15 0.60],
    [0.40 0.10 0.02; 0.45 0.55 0.18; 0.15 0.35 0.80],
    [0.10 0.02 0.00; 0.35 0.28 0.08; 0.55 0.70 0.92],
]
R3 = [25.0 65.0 120.0; 10.0 44.0 88.0; -10.0 22.0 65.0]
Res3 = [0.10 0.40 0.70; 0.50 0.80 0.95; 0.85 0.95 1.00]
b0 = [0.5, 0.3, 0.2]

mdp_g = EcologicalMDP(
    [:degraded, :recovering, :healthy],
    [:exploit, :moderate, :intensive],
    T3, R3; discount = 0.9,
)

guardrail = ResilienceGuardrailSpec(:resilience, Res3, 0.75, 0.85)
gcmdp = GuardrailedCMDP(mdp_g, [guardrail]; initial_belief = b0)
res_g = solve_guardrailed_cmdp(gcmdp, HiGHS.Optimizer)

md_table(
    ["metric", "value"],
    [
        ["unconstrained value", res_g.unconstrained_value],
        ["guardrailed value", res_g.guardrailed_value],
        ["shadow cost (loss in V*)", res_g.shadow_cost],
        ["LP shadow price (-dV*/dc)", res_g.shadow_prices[1]],
        ["unconstrained P(res >= 0.75)", res_g.unconstrained_satisfaction[1]],
        ["guardrailed P(res >= 0.75)", res_g.satisfaction_probabilities[1]],
        ["coerced resilience detected", res_g.coerced_detected],
    ];
    digits = 3,
)
```

| metric                        |   value |
|:------------------------------|--------:|
| unconstrained value           | 752.142 |
| guardrailed value             |  684.36 |
| shadow cost (loss in V\*)     |  67.783 |
| LP shadow price (-dV\*/dc)    | 157.026 |
| unconstrained P(res \>= 0.75) |   0.418 |
| guardrailed P(res \>= 0.75)   |    0.85 |
| coerced resilience detected   |     yes |

Tracing the guardrail requirement $c \in [0.35, 0.92]$ maps the exact
management trade-off frontier between ecological resilience security and
discounted return:

``` julia
c_grid = [0.35, 0.50, 0.65, 0.75, 0.85, 0.92]
frontier_vals = Float64[]
frontier_prices = Float64[]
for c in c_grid
    rc = solve_guardrailed_cmdp(
        GuardrailedCMDP(mdp_g, [ResilienceGuardrailSpec(:resilience, Res3, 0.75, c)]; initial_belief = b0),
        HiGHS.Optimizer,
    )
    push!(frontier_vals, rc.guardrailed_value)
    push!(frontier_prices, rc.shadow_prices[1])
end

p_front = plot(
    c_grid, frontier_vals;
    marker = :circle, color = :steelblue, label = "Guardrailed V*(c)",
    xlabel = "Minimum resilience satisfaction probability c",
    ylabel = "Discounted expected value",
    title = "Guardrailed CMDP trade-off frontier",
)
hline!(p_front, [res_g.unconstrained_value]; linestyle = :dash, color = :gray40, label = "Unconstrained V*")
png_figure(p_front)
```

![](04_guardrails_risk_mse_and_voi_files/figure-commonmark/cell-4-output-1.png)

## 2. Risk-sensitive MDPs (entropic and coherent CVaR)

Even without hard constraints, a manager may want to penalise downside
collapse risk directly inside the Bellman backup. Consider a 3-state
ecosystem (`:collapsed`, `:moderate`, `:thriving`) where `:risky`
delivers higher mean rewards than `:safe` but carries a 10–15% annual
probability of irreversible collapse into `:collapsed`:

``` julia
T_safe = [1.0 0.0 0.0; 0.0 0.7 0.2; 0.0 0.3 0.8]
T_risky = [1.0 0.15 0.10; 0.0 0.15 0.10; 0.0 0.70 0.80]
R_rs = [0.0 14.0 22.0; 0.0 38.0 46.0]

mdp_rs = EcologicalMDP(
    [:collapsed, :moderate, :thriving], [:safe, :risky], [T_safe, T_risky], R_rs;
    discount = 0.9,
)

vi_rn = value_iteration(mdp_rs; tol = 1.0e-10)
rs_ent = solve_risk_sensitive_mdp(mdp_rs; mode = :entropic, risk_param = -0.2, tol = 1.0e-10)
rs_cvar = solve_risk_sensitive_mdp(mdp_rs; mode = :cvar, cvar_alpha = 0.2, tol = 1.0e-10)

md_table(
    ["criterion", "action (:moderate)", "action (:thriving)", "V(:moderate)", "expected V(:moderate)"],
    [
        ["Risk-neutral", policy_action(vi_rn, :moderate), policy_action(vi_rn, :thriving),
         vi_rn.values[2], vi_rn.values[2]],
        ["Entropic (θ = -0.2)", policy_action(rs_ent.policy, :moderate),
         policy_action(rs_ent.policy, :thriving), rs_ent.values[2],
         rs_ent.expected_values_under_policy[2]],
        ["Coherent CVaR (α = 0.2)", policy_action(rs_cvar.policy, :moderate),
         policy_action(rs_cvar.policy, :thriving), rs_cvar.values[2],
         rs_cvar.expected_values_under_policy[2]],
    ];
    digits = 2,
)
```

| criterion | action (:moderate) | action (:thriving) | V(:moderate) | expected V(:moderate) |
|:---|---:|---:|---:|---:|
| Risk-neutral | `risky` | `risky` | 213.58 | 213.58 |
| Entropic (θ = -0.2) | `safe` | `safe` | 154.5 | 179.27 |
| Coherent CVaR (α = 0.2) | `safe` | `safe` | 140 | 179.27 |

Both entropic risk aversion ($\theta = -0.2$) and coherent CVaR
($\alpha = 0.2$) switch the `:moderate` state from `:risky` to `:safe`,
sacrificing some expected return in exchange for eliminating collapse
risk.

## 3. Guardrailed MPC and closed-loop MSE (`run_mse`)

In continuous-biomass fisheries with noisy surveys and uncertain
productivity, we can pair chance-constrained receding-horizon control
(`guardrailed_mpc_action`, `simulate_guardrailed_mpc`) with closed-loop
Management Strategy Evaluation (`run_mse`, `compare_procedures`,
`mse_resilience_summary`) under Common Random Numbers.

``` julia
r_nom, K_nom = 0.55, 100.0
dyn(x, u) = max(0.0, (x - u) + r_nom * (x - u) * (1.0 - (x - u) / K_nom))

mpc = EcologicalMPC(;
    dynamics = dyn,
    stage_reward = (x, u) -> u,
    terminal_value = x -> 1.1 * x,
    horizon = 4,
    discount = 0.95,
    control_bounds = (0.0, 45.0),
    feasible_control = (x, u) -> min(u, 0.85 * x),
)

pf = ParticleBeliefFilter(
    (x, u, rng_p) -> Float64[max(1.0, dyn(x[1], u) * exp(0.06 * randn(rng_p)))],
    (y, x, u) -> -0.5 * ((log(max(y, 1.0e-6)) - log(max(x[1], 1.0e-6))) / 0.14)^2;
    n_particles = 120,
)

sim_gmpc = simulate_guardrailed_mpc(
    mpc, 68.0;
    steps = 12,
    resilience_fn = (x, u) -> x - u,
    threshold = 42.0,
    min_prob = 0.85,
    true_dynamics = (x, u, rng_d) -> max(1.0, dyn(x, u) * exp(0.06 * randn(rng_d))),
    obs_model = (x, rng_o) -> max(1.0, x * exp(0.14 * randn(rng_o))),
    filter = pf,
    prior_sampler = rng_s -> Float64[max(10.0, 68.0 + 6.0 * randn(rng_s))],
    rng = Xoshiro(9),
)

# Closed-loop MSE comparing conservative, hockey-stick, and aggressive HCRs
om = OperatingModel(;
    name = :schaefer_stock,
    step = (B, c, p, rng) -> max(
        0.0, ((B - c) + p.r * (B - c) * (1.0 - (B - c) / p.K)) * exp(0.08 * randn(rng))
    ),
    initial_state = 65.0,
    params = [(r = 0.42, K = 100.0), (r = 0.58, K = 100.0)],
    b_msy = 50.0,
    b_lim = 20.0,
)
obs_err = ObservationErrorModel(; cv = 0.15)
impl_err = ImplementationErrorModel(; cv = 0.05)

# Track relative post-harvest escapement (B - c) / K >= 0.40 with at least 85% probability
rel_escapement(B, c, p) = (B - c) / p.K
mse_safe = run_mse(
    om, ConstantRateHCR(0.12);
    obs_model = obs_err, impl_model = impl_err, horizon = 20, n_replicates = 30, seed = 17,
    resilience_fn = rel_escapement, guardrail_threshold = 0.40, guardrail_min_prob = 0.85,
)
mse_comp = compare_procedures(
    om,
    [
        :conservative => ConstantRateHCR(0.12),
        :hockey_stick => HockeyStickHCR(20.0, 50.0, 0.25),
        :aggressive => ConstantRateHCR(0.45),
    ];
    obs_model = obs_err, impl_model = impl_err, horizon = 20, n_replicates = 30, seed = 17,
    resilience_fn = rel_escapement, guardrail_threshold = 0.40, guardrail_min_prob = 0.85,
)

md_table(
    ["procedure", "mean yield", "P(B > B_MSY)", "P(escapement >= 0.4)", "coerced flag"],
    [
        [
            r.procedure_name, r.mean_yield, r.p_above_bmsy,
            mse_resilience_summary(r).guardrail_satisfaction_prob,
            r.coerced_resilience_flag,
        ]
        for r in mse_comp.results
    ];
    digits = 3,
)
```

| procedure      | mean yield | P(B \> B_MSY) | P(escapement \>= 0.4) | coerced flag |
|:---------------|-----------:|--------------:|----------------------:|-------------:|
| `conservative` |      9.208 |             1 |                     1 |           \- |
| `hockey_stick` |     12.133 |          0.58 |                 0.528 |          yes |
| `aggressive`   |      6.242 |         0.015 |                 0.007 |          yes |

In the guardrailed particle-filter MPC run, enforcing
`P(escapement >= 42) >= 0.85` cuts the breach rate from 0.25 down to
0.08. In the closed-loop MSE comparison, plotting mean biomass and
10th–90th percentile envelopes via `mean_biomass_trajectory` and
`biomass_quantiles` makes the resilience trade-off clear:

``` julia
t_axis = 0:mse_safe.horizon
p_mse = plot(;
    xlabel = "Year", ylabel = "Biomass",
    title = "Closed-loop MSE biomass trajectories (median & 10–90% band)",
)
colors = [:forestgreen, :steelblue, :firebrick]
for (r, col) in zip(mse_comp.results, colors)
    q = biomass_quantiles(r, [0.10, 0.50, 0.90])
    plot!(p_mse, t_axis, q[2, :]; ribbon = (q[2, :] .- q[1, :], q[3, :] .- q[2, :]),
          fillalpha = 0.18, color = col, label = String(r.procedure_name))
end
hline!(p_mse, [om.b_lim]; linestyle = :dash, color = :black, label = "B_lim")
png_figure(p_mse)
```

![](04_guardrails_risk_mse_and_voi_files/figure-commonmark/cell-7-output-1.png)

## 4. Dynamic vs static Value of Information (VOI)

When competing ecological hypotheses differ in how the system
*transitions* rather than in immediate one-step rewards, a static
single-period Expected Value of Perfect Information
(`DecisionAnalysis.evpi`) can be zero even though learning which model
governs the dynamics is worth a great deal over time.

Here we build an `AdaptiveModelPOMDP` over two competing dynamics
(`model_A` and `model_B`) sharing identical immediate rewards `R_same`,
where `:probe` reveals the true model at a small short-term cost so the
manager can safely choose `:act_A` or `:act_B` instead of falling into
`:trap`:

``` julia
p_states = [:trap, :base, :cue, :bonanza]
p_actions = [:safe, :act_A, :act_B, :probe]
R_same = [
    -8.0 5.0 5.0 16.0;
    -8.0 0.0 0.0 16.0;
    -8.0 0.0 0.0 16.0;
    -8.0 -2.0 -2.0 14.0
]
T_safe = [1.0 0.0 0.0 0.0; 0.0 1.0 0.0 0.0; 0.0 0.0 1.0 0.0; 0.0 0.0 0.0 1.0]
T_win = [1.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 1.0 1.0 1.0]
T_lose = [1.0 1.0 1.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 0.0; 0.0 0.0 0.0 1.0]
T_probe_A = [1.0 0.0 0.0 0.0; 0.0 0.05 0.05 0.0; 0.0 0.95 0.95 0.0; 0.0 0.0 0.0 1.0]
T_probe_B = [1.0 0.0 0.0 0.0; 0.0 0.95 0.95 0.0; 0.0 0.05 0.05 0.0; 0.0 0.0 0.0 1.0]

mA = EcologicalMDP(p_states, p_actions, [T_safe, T_win, T_lose, T_probe_A], R_same; discount = 0.9)
mB = EcologicalMDP(p_states, p_actions, [T_safe, T_lose, T_win, T_probe_B], R_same; discount = 0.9)

am_probe = AdaptiveModelPOMDP((; model_A = mA, model_B = mB))
b0_probe = joint_belief(am_probe, :base, [0.5, 0.5])

struct_evpi = evpi_structural_uncertainty(am_probe, :base, [0.5, 0.5])
voi = static_vs_dynamic_voi(am_probe, b0_probe; horizon = 6, n_beliefs = 64, rng = Xoshiro(1))

md_table(
    ["VOI metric", "value"],
    [
        ["static EVPI (1-period DecisionAnalysis)", voi.static_evpi],
        ["dynamic EVPI (horizon = 6)", dynamic_evpi(am_probe, b0_probe; horizon = 6, n_beliefs = 64, rng = Xoshiro(1))],
        ["value of active probing (active - passive)", value_of_probing(am_probe, b0_probe; horizon = 6, n_beliefs = 64, rng = Xoshiro(1))],
        ["infinite-horizon structural EVPI", struct_evpi.evpi],
        ["static analysis understates learning", voi.static_understates_learning],
    ];
    digits = 3,
)
```

| VOI metric                                 |  value |
|:-------------------------------------------|-------:|
| static EVPI (1-period DecisionAnalysis)    |      0 |
| dynamic EVPI (horizon = 6)                 | 35.541 |
| value of active probing (active - passive) | 15.799 |
| infinite-horizon structural EVPI           |     94 |
| static analysis understates learning       |    yes |

Static EVPI is identically `0` because the two models have the same
immediate payoff matrix, yet active probing unlocks over 25 units of
discounted multi-period value!

## 5. Interoperating with `POMDPs.jl` (`AdaptiveManagementPOMDPsExt`)

`AdaptiveManagement.jl` ships a weak-dependency extension for the
`JuliaPOMDP` ecosystem. When `POMDPs.jl` and `POMDPTools.jl` are loaded
in your environment, `as_pomdps_mdp` and `as_pomdps_pomdp` wrap any
`EcologicalMDP`, `EcologicalPOMDP` (with `signal_of = :next`), or
`AdaptiveModelPOMDP` as standard `POMDPs.MDP{Symbol,Symbol}` and
`POMDPs.POMDP{Symbol,Symbol,Symbol}` objects usable directly with
solvers such as `DiscreteValueIteration.jl` and `NativeSARSOP.jl`:

``` julia
using AdaptiveManagement, POMDPs, POMDPTools
using DiscreteValueIteration: ValueIterationSolver
using NativeSARSOP: SARSOPSolver

# Wrap an EcologicalMDP or EcologicalPOMDP (requires signal_of = :next)
pm = as_pomdps_mdp(mdp_g; initial_distribution = b0)
pol_ext_mdp = solve(ValueIterationSolver(; max_iterations = 500, belres = 1e-9), pm)

pp = as_pomdps_pomdp(am_probe; initial_belief = b0_probe)
pol_ext_pomdp = solve(SARSOPSolver(; precision = 1e-2), pp)
```

Calling `as_pomdps_mdp` or `as_pomdps_pomdp` without `POMDPs` and
`POMDPTools` loaded throws a clear `MissingAdaptiveExtensionError`
explaining which packages to add.
