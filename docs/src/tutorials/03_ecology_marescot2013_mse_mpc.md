# Constrained conservation MDPs, real options, and closed-loop fisheries MSE with MPC (Marescot et al. 2013; Punt et al. 2016)
Simon Frost

- [About this case study](#about-this-case-study)
- [Part A: Conservation MDP, Constrained MDP, and Real Options (Marescot
  et
  al. 2013)](#part-a-conservation-mdp-constrained-mdp-and-real-options-marescot-et-al-2013)
  - [Conservation Real Options: when to acquire habitat under
    uncertainty](#conservation-real-options-when-to-acquire-habitat-under-uncertainty)
- [Part B: Closed-Loop Fisheries Management Strategy Evaluation (MSE) &
  Particle-Filter
  MPC](#part-b-closed-loop-fisheries-management-strategy-evaluation-mse--particle-filter-mpc)
  - [Seamless hand-off to
    `DecisionAnalysis.jl`](#seamless-hand-off-to-decisionanalysisjl)
- [What to take from this](#what-to-take-from-this)

## About this case study

This case study brings together discrete-state constrained conservation
optimisation, irreversible conservation real options, and continuous
closed-loop fisheries Management Strategy Evaluation (MSE). **Part A**
builds a threatened-species conservation MDP in the style of **Marescot
et al. (2013, *Methods in Ecology and Evolution* 4:872–884)**, extends
it to a budget- and quasi-extinction-risk-constrained `ConstrainedMDP`
solved via JuMP and HiGHS, and evaluates a reserve-acquisition
**real-options optimal stopping** problem under habitat drift and
volatility. **Part B** runs a full closed-loop **Management Strategy
Evaluation (MSE)** (Punt et al. 2016) comparing canonical Harvest
Control Rules (`ConstantRateHCR`, `ConstantEscapementHCR`, precautionary
`HockeyStickHCR`) against receding-horizon `EcologicalMPC` coupled with
an online `ParticleBeliefFilter` under biased survey noise and
implementation error—and exports the resulting CRN table directly to
`DecisionAnalysis.OutcomeTable`.

## Part A: Conservation MDP, Constrained MDP, and Real Options (Marescot et al. 2013)

Following the tutorial structure of Marescot et al. (2013), we model a
threatened population across four discrete states (`:extinct`, `:low`,
`:medium`, `:high`) and four management interventions (`:do_nothing`
baseline, `:habitat_restoration`, `:predator_control`,
`:intensive_management`). Rewards represent ecological persistence score
(habitat-weighted individuals, higher is better); management expenditure
is tracked separately in a `ConstrainedMDP` budget constraint alongside
a quasi-extinction risk constraint on discounted time spent in `:low` or
`:extinct`.

``` julia
using AdaptiveManagement
using DecisionAnalysis: DecisionProblem, IndividualsUtility, MaxExpectedUtility, Maximin,
                        OutcomeTable, decide, first_choice
using HiGHS: HiGHS
using ResilienceCore: MarkovKernel, mixing_time, resilience, stationary_distribution
using Distributions: LogNormal
using Random: Xoshiro
using Statistics: mean
using Plots
include(joinpath("..", "_common.jl"))

states = [:extinct, :low, :medium, :high]
actions = [:do_nothing, :habitat_restoration, :predator_control, :intensive_management]

T_none = [1.0 0.32 0.05 0.00;
          0.0 0.56 0.35 0.10;
          0.0 0.12 0.48 0.35;
          0.0 0.00 0.12 0.55]
T_hab = [1.0 0.14 0.02 0.00;
         0.0 0.44 0.18 0.04;
         0.0 0.32 0.52 0.24;
         0.0 0.10 0.28 0.72]
T_pred = [1.0 0.10 0.01 0.00;
          0.0 0.40 0.14 0.03;
          0.0 0.36 0.50 0.20;
          0.0 0.14 0.35 0.77]
T_int = [1.0 0.03 0.00 0.00;
         0.0 0.22 0.05 0.01;
         0.0 0.45 0.38 0.12;
         0.0 0.30 0.57 0.87]

# Ecological score (individuals-equivalent index; no money in objective)
R_eco = [0.0 25.0 70.0 120.0;
         0.0 25.0 70.0 120.0;
         0.0 25.0 70.0 120.0;
         0.0 25.0 70.0 120.0]

# Effort units per action (illustrative field-crew effort) & quasi-extinction indicator
C_effort = [0.0 0.0 0.0 0.0;
            10.0 10.0 10.0 10.0;
            16.0 16.0 16.0 16.0;
            30.0 30.0 30.0 30.0]
C_quasie = [1.0 1.0 0.0 0.0;
            1.0 1.0 0.0 0.0;
            1.0 1.0 0.0 0.0;
            1.0 1.0 0.0 0.0]

# Unconstrained net-benefit MDP (effort weight 1.0)
mdp_net = EcologicalMDP(states, actions, [T_none, T_hab, T_pred, T_int],
                        R_eco .- 1.5 .* C_effort; discount=0.95, baseline=:do_nothing)
vi_sol = value_iteration(mdp_net; tol=1e-11)
pi_sol = policy_iteration(mdp_net)

ht_opt = expected_hitting_time(mdp_net, pi_sol, :extinct)
ht_base = expected_hitting_time(mdp_net, fill(:do_nothing, 4), :extinct)

md_table(["state", "optimal action (VI = PI)", "value V*(s)",
          "mean yrs to extinction (opt)", "mean yrs to extinction (do_nothing)"],
         [Any[states[i], policy_action(pi_sol, i), round(pi_sol.values[i]; digits=2),
              round(ht_opt[i]; digits=1), round(ht_base[i]; digits=1)] for i in 1:4])
```

| state | optimal action (VI = PI) | value V\*(s) | mean yrs to extinction (opt) | mean yrs to extinction (do_nothing) |
|:---|---:|---:|---:|---:|
| `extinct` | `do_nothing` | 0 | 0 | 0 |
| `low` | `intensive_management` | 1271.91 | 613.5 | 4.1 |
| `medium` | `intensive_management` | 1402.22 | 636.6 | 6.6 |
| `high` | `habitat_restoration` | 1496.96 | 636.9 | 8.2 |

Now we enforce an explicit **Constrained MDP** (`ConstrainedMDP` +
`cmdp_program` + `solve_cmdp`) maximising ecological score `R_eco`
starting from $\mu_0 = [0.0, 0.5, 0.35,
0.15]$, subject to both a discounted effort budget $B_{\text{effort}}$
and a quasi-extinction exposure ceiling $d_{\text{qe}} = 5.0$ discounted
years (out of $1/(1-0.95) = 20$ total discounted years):

``` julia
mdp_eco = EcologicalMDP(states, actions, [T_none, T_hab, T_pred, T_int], R_eco;
                        discount=0.95, baseline=:do_nothing)
μ0 = [0.0, 0.50, 0.35, 0.15]

budgets_grid = [120.0, 200.0, 280.0, 380.0, 520.0]
cmdp_rows = Any[]
for B in budgets_grid
    c = ConstrainedMDP(mdp_eco, μ0, [C_effort, C_quasie], [B, 5.0];
                       constraint_names=[:effort_budget, :quasi_extinction])
    sol = solve_cmdp(c; optimizer=HiGHS.Optimizer, check_feasible=false)
    if sol.feasible
        push!(cmdp_rows,
              Any[B, round(sol.objective; digits=1), round(sol.constraint_values[1]; digits=1),
                  round(sol.constraint_values[2]; digits=2),
                  sol.policy.is_randomized ? "yes" : "no"])
    else
        push!(cmdp_rows, Any[B, "infeasible", "-", "-", "-"])
    end
end

md_table(["effort budget", "optimal ecological score", "effort used", "quasi-extinction yrs",
          "randomized policy?"], cmdp_rows)
```

| effort budget | optimal ecological score | effort used | quasi-extinction yrs | randomized policy? |
|:---|---:|---:|---:|---:|
| 120 | infeasible | \- | \- | \- |
| 200 | infeasible | \- | \- | \- |
| 280 | 1702.5 | 280 | 3.38 | yes |
| 380 | 1893.4 | 380 | 2.27 | yes |
| 520 | 1994.9 | 520 | 1.82 | yes |

### Conservation Real Options: when to acquire habitat under uncertainty

Suppose acquiring a corridor reserve yields immediate conservation value
$X$ (in habitat units) minus an irreversible acquisition threshold
$K = 100$ (so immediate net value is $X - K$), while habitat suitability
evolves under geometric Brownian motion with volatility $\sigma$.
Solving with `geometric_binomial_stopping` and continuous-state
`solve_optimal_stopping` shows how volatility creates a positive
**real-option value of waiting**, raising the optimal investment
threshold well above the naive break-even $X = 100$:

``` julia
vols = [0.05, 0.12, 0.20, 0.30, 0.40]
ro_rows = Any[]
for σ in vols
    lat = geometric_binomial_stopping(; x0=105.0, drift=0.0, volatility=σ, horizon=25,
                                      stop_payoff=x -> x - 100.0, discount=0.95)
    prob_c = OptimalStoppingProblem(; state_bounds=(20.0, 220.0), transition=(x, z) -> x * z,
                                    noise_dist=LogNormal(-0.5 * σ^2, σ),
                                    stop_payoff=x -> x - 100.0, continue_payoff=x -> 0.0,
                                    discount=0.95)
    res_c = solve_optimal_stopping(prob_c; n_grid=101, n_quad=11)
    push!(ro_rows,
          Any[σ, round(lat.immediate_npv; digits=2), round(lat.option_value; digits=2),
              round(lat.total_value; digits=2), lat.action,
              round(res_c.stopping_threshold; digits=1)])
end

md_table(["volatility σ", "immediate NPV (X=105)", "option value of waiting", "total value",
          "action at X=105", "continuous trigger X*"], ro_rows)
```

| volatility σ | immediate NPV (X=105) | option value of waiting | total value | action at X=105 | continuous trigger X\* |
|:---|---:|---:|---:|---:|---:|
| 0.05 | 5 | 2.79 | 7.79 | `wait` | 113.7 |
| 0.12 | 5 | 10.17 | 15.17 | `wait` | 135.3 |
| 0.2 | 5 | 18.65 | 23.65 | `wait` | 159 |
| 0.3 | 5 | 28.56 | 33.56 | `wait` | 166.5 |
| 0.4 | 5 | 37.45 | 42.45 | `wait` | 168.3 |

------------------------------------------------------------------------

## Part B: Closed-Loop Fisheries Management Strategy Evaluation (MSE) & Particle-Filter MPC

Following Punt et al. (2016, *Fish and Fisheries* 17:303–334), we
construct a stochastic surplus-production `OperatingModel` with
**structural uncertainty across 3 competing productivity scenarios**
($r \in \{0.38, 0.50, 0.62\}$, $K \in \{90, 100, 115\}$), **10%
positively biased noisy biomass surveys**
(`ObservationErrorModel(cv = 0.22, bias = 1.10)`), and **5%
over-catching implementation error**
(`ImplementationErrorModel(cv = 0.10, bias = 1.05)`).

We evaluate five management procedures side by side under identical
Common Random Numbers:

1.  `no_fishing`: baseline closure (`ConstantRateHCR(0.0)`).
2.  `constant_f_msy`: fixed exploitation rate $F = 0.25$
    (`ConstantRateHCR(0.25)`).
3.  `constant_escapement`: constant escapement $S^* = 48$
    (`ConstantEscapementHCR(48.0)`).
4.  `hockey_stick`: precautionary ICES/NOAA hockey-stick
    ($B_{\text{lim}} = 25, B_{\text{pa}} = 55, F_{\text{target}} = 0.26$).
5.  `mpc_particle_filter`: receding-horizon `EcologicalMPC` with
    viability state floor $B_t \ge 32$, TAC smoothness limit
    $|\Delta C_t| \le 10$, and an online `ParticleBeliefFilter` that
    corrects for survey noise using the precautionary 35th posterior
    quantile!

``` julia
function surplus_step(B, harvest, p, rng)
    esc = max(0.0, B - harvest)
    σ = p.sigma_proc
    noise = exp(σ * randn(rng) - 0.5 * σ^2)
    return max(0.0, (esc + p.r * esc * (1.0 - esc / p.K)) * noise)
end

om_fishery = OperatingModel(; name=:multispecies_demersal, step=surplus_step,
                            initial_state=58.0,
                            params=[(r=0.38, K=90.0, sigma_proc=0.14),
                                    (r=0.50, K=100.0, sigma_proc=0.14),
                                    (r=0.62, K=115.0, sigma_proc=0.14)],
                            model_weights=[0.30, 0.45, 0.25], b_msy=50.0, b_lim=25.0,
                            collapse_threshold=12.0)

obs_err = ObservationErrorModel(; cv=0.22, bias=1.10)
impl_err = ImplementationErrorModel(; cv=0.10, bias=1.05)

# Receding-horizon EcologicalMPC + SIR ParticleBeliefFilter
mpc_dyn(x, u) = max(0.0, (x - u) + 0.48 * (x - u) * (1.0 - (x - u) / 100.0))
mpc_ctrl = EcologicalMPC(; dynamics=mpc_dyn, stage_reward=(x, u) -> u,
                         terminal_value=x -> 1.6 * x, horizon=5, discount=0.95,
                         control_bounds=(0.0, 32.0), state_floor=32.0, floor_penalty=4e3,
                         action_rate_limit=10.0, feasible_control=(x, u) -> min(u, 0.6 * x))

pf_fish = ParticleBeliefFilter((x, u, rng) -> Float64[max(1.0,
                                                          mpc_dyn(x[1], u) *
                                                          exp(0.14 * randn(rng) -
                                                              0.5 * 0.14^2))],
                               (y, x, u) -> -0.5 *
                                            ((log(max(y, 1e-6)) - log(max(x[1], 1e-6))) /
                                             0.24)^2; n_particles=120)

mpc_proc = MPCProcedure(mpc_ctrl; filter=pf_fish, state_summary=:quantile,
                        quantile_level=0.35)

procedures = [:no_fishing => ConstantRateHCR(0.0),
              :constant_f_msy => ConstantRateHCR(0.25),
              :constant_escapement => ConstantEscapementHCR(48.0),
              :hockey_stick => HockeyStickHCR(25.0, 55.0, 0.26),
              :mpc_particle_filter => mpc_proc]

comp = compare_procedures(om_fishery, procedures; obs_model=obs_err, impl_model=impl_err,
                          horizon=25, n_replicates=40, seed=2026)
comp
```

**MSEComparison (:multispecies_demersal, H=25, R=40)**

| procedure | mean_yield | yield_se | aav | p_above_bmsy | p_below_blim | collapse | term_B |
|:---|---:|---:|---:|---:|---:|---:|---:|
| no_fishing | 0.0 | 0.0 | 0.0 | 0.999 | 0.0 | 0.0 | 101.88 |
| constant_f_msy | 9.5493 | 0.56648 | 0.33187 | 0.162 | 0.422 | 0.45 | 25.469 |
| constant_escapement | 10.952 | 0.48298 | 1.4916 | 0.408 | 0.117 | 0.35 | 44.463 |
| hockey_stick | 11.324 | 0.4973 | 0.70964 | 0.355 | 0.024 | 0.0 | 49.959 |
| mpc_particle_filter | 11.222 | 0.55952 | 0.56519 | 0.51 | 0.048 | 0.075 | 57.513 |

Visualising median biomass trajectories with reference lines
($B_{\text{MSY}}, B_{\text{lim}}$) and the yield–risk–stability
trade-off across procedures:

``` julia
years = 0:25
p_bio = plot(; xlabel="Year", ylabel="Mean true biomass B(t)",
             title="Closed-loop MSE biomass trajectories (40 replicates)")
for res in comp.results
    plot!(p_bio, years, vec(mean(res.biomass; dims=1)); label=String(res.procedure_name))
end
hline!(p_bio, [om_fishery.b_msy]; label="B_MSY = 50", color=:black, linestyle=:dash)
hline!(p_bio, [om_fishery.b_lim]; label="B_lim = 25", color=:red, linestyle=:dot)

p_trade = scatter([r.p_below_blim for r in comp.results],
                  [r.mean_yield for r in comp.results];
                  group=[String(r.procedure_name) for r in comp.results], markersize=8,
                  xlabel="Risk P(B < B_lim)", ylabel="Mean annual yield",
                  title="Yield vs conservation risk trade-off")
png_figure(plot(p_bio, p_trade; layout=(1, 2), size=(940, 380)))
```

![](03_ecology_marescot2013_mse_mpc_files/figure-commonmark/cell-6-output-1.png)

### Seamless hand-off to `DecisionAnalysis.jl`

Through `AdaptiveManagementDecisionAnalysisExt`, `OutcomeTable(comp)`
feeds every CRN replicate directly into `DecisionAnalysis.jl` for
multi-rule ranking (expected utility vs. worst-case maximin):

``` julia
ot = OutcomeTable(comp)
dp_yield = DecisionProblem(ot, IndividualsUtility(:mean_yield); baseline=:no_fishing)
dp_bio = DecisionProblem(ot, IndividualsUtility(:terminal_biomass); baseline=:no_fishing)

md_table(["objective", "MaxExpectedUtility choice", "Maximin choice"],
         [["Mean annual yield", first_choice(decide(dp_yield, MaxExpectedUtility())),
           first_choice(decide(dp_yield, Maximin()))],
          ["Terminal biomass", first_choice(decide(dp_bio, MaxExpectedUtility())),
           first_choice(decide(dp_bio, Maximin()))]])
```

| objective         | MaxExpectedUtility choice | Maximin choice |
|:------------------|--------------------------:|---------------:|
| Mean annual yield |            `hockey_stick` | `hockey_stick` |
| Terminal biomass  |              `no_fishing` |   `no_fishing` |

## What to take from this

- `ConstrainedMDP` via JuMP + HiGHS solves ecological trade-offs with
  explicit effort budgets and quasi-extinction exposure caps, naturally
  discovering randomized policies when tight constraints bind.
- Irreversible conservation investments carry a positive real-option
  value of waiting under uncertainty that grows monotonically with
  volatility $\sigma$.
- Closed-loop MSE under biased observations and implementation error
  reveals stark differences among management procedures: precautionary
  `HockeyStickHCR` and particle-filtered `EcologicalMPC` achieve strong
  yields while sharply reducing $P(B < B_{\text{lim}})$ and interannual
  catch variability (`aav`) relative to constant-escapement and
  constant-$F$ rules.
