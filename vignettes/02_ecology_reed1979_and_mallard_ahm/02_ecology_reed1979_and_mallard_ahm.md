# Optimal constant escapement and dual-control adaptive harvest management (Reed 1979; Nichols et al. 2007)
Simon Frost

- [About this case study](#about-this-case-study)
- [Part A: Reed (1979) / Clark (1990) optimal constant
  escapement](#part-a-reed-1979--clark-1990-optimal-constant-escapement)
- [Part B: North American Mallard 4-model Adaptive Harvest
  Management](#part-b-north-american-mallard-4-model-adaptive-harvest-management)
- [What to take from this](#what-to-take-from-this)

## About this case study

This case study demonstrates two foundational pillars of quantitative
ecological adaptive management. **Part A** replicates **Reed (1979,
*Journal of Environmental Economics and Management* 6:350–363)** and
**Clark (1990)** on continuous-state stochastic fisheries, verifying
that `solve_continuous_sdp` (with both linear spline and spectral
Chebyshev collocation) recovers Reed’s exact analytical optimal
escapement threshold $f'(S^*) = 1/\gamma$. **Part B** replicates the
landmark US Fish & Wildlife Service **North American Mallard (*Anas
platyrhynchos*) 4-model Adaptive Harvest Management (AHM)** framework
(Williams et al. 1996; Nichols et al. 2007; Johnson et al. 2015) using
`AdaptiveModelPOMDP`, contrasting passive and active adaptive
management, tracking Bayesian model-weight convergence, and quantifying
the Expected Value of Perfect Information (EVPI) for resolving
structural uncertainty.

## Part A: Reed (1979) / Clark (1990) optimal constant escapement

Consider a harvested stock with pre-harvest biomass $X_t$, harvest
$h_t \in [0, X_t]$, escapement $S_t = X_t - h_t$, and stochastic
recruitment $X_{t+1} = Z_t f(S_t)$ where $\mathbb{E}[Z_t] = 1$ and $f$
is concave and increasing. Reed (1979) proved that under linear harvest
utility $r(X, h) = h$ and the self-sustaining condition
$\Pr(Z_t f(S^*) \ge S^*) = 1$, the unique optimal stochastic feedback
policy is **constant escapement** $h^*(X) = \max(0, X - S^*)$, where
$S^*$ solves the golden-rule equation $f'(S^*) = 1/\gamma$.

We test `solve_continuous_sdp` on both Beverton–Holt
($f(S) = a S / (1 + b S)$ with $a = 3.0, b = 0.02, \gamma = 0.95$) and
Ricker ($f(S) = S e^{r(1 - S/K)}$ with
$r = 0.8, K = 100, \gamma = 0.92$) fisheries, comparing linear
interpolation (over $[0, 120]$) and Chebyshev collocation (over the
positive domain $[5, 120]$, avoiding the absorbing extinction slope
singularity at $X = 0$) against `reed_optimal_escapement`:

``` julia
using AdaptiveManagement
using Distributions: LogNormal, Uniform
using Random: Xoshiro
using Statistics: mean
using Plots
include(joinpath("..", "_common.jl"))

# 1. Beverton–Holt stock-recruitment
a_bh, b_bh, γ_bh = 3.0, 0.02, 0.95
f_bh(S) = a_bh * S / (1.0 + b_bh * S)
df_bh(S) = a_bh / (1.0 + b_bh * S)^2
S_reed_bh = reed_optimal_escapement(f_bh, df_bh, γ_bh)
S_closed_bh = (sqrt(a_bh * γ_bh) - 1.0) / b_bh

# Exact self-sustaining noise Z ~ Uniform(0.75, 1.25) (E[Z]=1, 0.75*f(S*) = 45.86 > S* = 34.41)
sdp_bh_lin = ContinuousSDP(; state_bounds=(0.0, 120.0), action_feasible=x -> (0.0, x),
                           transition=(x, h, z) -> clamp(z * f_bh(max(0.0, x - h)), 0.0,
                                                         120.0), reward=(x, h) -> h,
                           noise_dist=Uniform(0.75, 1.25), discount=γ_bh,
                           state_names=[:biomass], action_name=:harvest)
res_bh_lin = solve_continuous_sdp(sdp_bh_lin; n_grid=81, n_quad=9, interpolation=:linear,
                                  tol=1e-6, max_iter=400)

sdp_bh_cheb = ContinuousSDP(; state_bounds=(5.0, 120.0),
                            action_feasible=x -> (0.0, max(0.0, x - 5.0)),
                            transition=(x, h, z) -> clamp(z * f_bh(max(0.0, x - h)), 5.0,
                                                          120.0), reward=(x, h) -> h,
                            noise_dist=Uniform(0.75, 1.25), discount=γ_bh,
                            state_names=[:biomass], action_name=:harvest)
res_bh_cheb = solve_continuous_sdp(sdp_bh_cheb; n_grid=25, n_quad=9,
                                   interpolation=:chebyshev, tol=1e-6, max_iter=400)

# LogNormal recruitment noise (σ = 0.15, E[Z] = 1) via Gauss–Hermite quadrature
σ_ln = 0.15
sdp_bh_ln = ContinuousSDP(; state_bounds=(0.0, 120.0), action_feasible=x -> (0.0, x),
                          transition=(x, h, z) -> clamp(z * f_bh(max(0.0, x - h)), 0.0,
                                                        120.0), reward=(x, h) -> h,
                          noise_dist=LogNormal(-0.5 * σ_ln^2, σ_ln), discount=γ_bh,
                          state_names=[:biomass], action_name=:harvest)
res_bh_ln = solve_continuous_sdp(sdp_bh_ln; n_grid=81, n_quad=11, interpolation=:linear,
                                 tol=1e-6, max_iter=400)

# 2. Ricker stock-recruitment
r_rk, K_rk, γ_rk = 0.8, 100.0, 0.92
f_rk(S) = S * exp(r_rk * (1.0 - S / K_rk))
df_rk(S) = (1.0 - r_rk * S / K_rk) * exp(r_rk * (1.0 - S / K_rk))
S_reed_rk = reed_optimal_escapement(f_rk, df_rk, γ_rk)
sdp_rk = ContinuousSDP(; state_bounds=(0.0, 140.0), action_feasible=x -> (0.0, x),
                       transition=(x, h, z) -> clamp(z * f_rk(max(0.0, x - h)), 0.0, 140.0),
                       reward=(x, h) -> h, noise_dist=Uniform(0.8, 1.2), discount=γ_rk,
                       state_names=[:biomass], action_name=:harvest)
res_rk = solve_continuous_sdp(sdp_rk; n_grid=81, n_quad=9, interpolation=:linear, tol=1e-6,
                              max_iter=400)

esc_at(res, x) = x - evaluate_continuous_policy(res, x; greedy=true).action

md_table(["model / method", "analytical S*", "SDP escapement at X=60",
          "SDP escapement at X=90", "Bellman residual"],
         [["Beverton–Holt (linear, Uniform)", round(S_reed_bh; digits=3),
           round(esc_at(res_bh_lin, 60.0); digits=3),
           round(esc_at(res_bh_lin, 90.0); digits=3), round(res_bh_lin.residual; sigdigits=2)],
          ["Beverton–Holt (Chebyshev, Uniform)", round(S_reed_bh; digits=3),
           round(esc_at(res_bh_cheb, 60.0); digits=3),
           round(esc_at(res_bh_cheb, 90.0); digits=3),
           round(res_bh_cheb.residual; sigdigits=2)],
          ["Beverton–Holt (linear, LogNormal σ=0.15)", round(S_reed_bh; digits=3),
           round(esc_at(res_bh_ln, 60.0); digits=3),
           round(esc_at(res_bh_ln, 90.0); digits=3), round(res_bh_ln.residual; sigdigits=2)],
          ["Ricker (linear, Uniform)", round(S_reed_rk; digits=3),
           round(esc_at(res_rk, 60.0); digits=3), round(esc_at(res_rk, 90.0); digits=3),
           round(res_rk.residual; sigdigits=2)]])
```

| model / method | analytical S\* | SDP escapement at X=60 | SDP escapement at X=90 | Bellman residual |
|:---|---:|---:|---:|---:|
| Beverton–Holt (linear, Uniform) | 34.41 | 34.41 | 34.41 | 0 |
| Beverton–Holt (Chebyshev, Uniform) | 34.41 | 34.41 | 34.41 | 0 |
| Beverton–Holt (linear, LogNormal σ=0.15) | 34.41 | 34.41 | 34.41 | 0 |
| Ricker (linear, Uniform) | 40.55 | 40.55 | 40.55 | 0 |

Plotting the continuous SDP optimal harvest policy and implied
escapement against Reed’s analytical threshold $S^* = 34.41$:

``` julia
xs = collect(range(5.0, 115.0; length=80))
h_lin = [evaluate_continuous_policy(res_bh_lin, x; greedy=true).action for x in xs]
h_cheb = [evaluate_continuous_policy(res_bh_cheb, x; greedy=true).action for x in xs]
h_exact = [max(0.0, x - S_reed_bh) for x in xs]

p_harv = plot(xs, h_exact; label="Reed (1979) exact", color=:black, linestyle=:dash,
              xlabel="Pre-harvest biomass X", ylabel="Optimal harvest h*(X)",
              title="Beverton–Holt optimal harvest policy")
plot!(p_harv, xs, h_lin; label="ContinuousSDP (:linear)")
plot!(p_harv, xs, h_cheb; label="ContinuousSDP (:chebyshev)", linestyle=:dot)

p_esc = plot(xs, xs .- h_lin; label="SDP escapement (:linear)",
             xlabel="Pre-harvest biomass X", ylabel="Escapement S = X - h*(X)",
             title="Implied escapement vs analytical S*")
plot!(p_esc, xs, xs .- h_cheb; label="SDP escapement (:chebyshev)", linestyle=:dot)
hline!(p_esc, [S_reed_bh]; label="Analytical S* = $(round(S_reed_bh; digits=2))",
       color=:black, linestyle=:dash)
png_figure(plot(p_harv, p_esc; layout=(1, 2), size=(920, 380)))
```

![](02_ecology_reed1979_and_mallard_ahm_files/figure-commonmark/cell-3-output-1.png)

------------------------------------------------------------------------

## Part B: North American Mallard 4-model Adaptive Harvest Management

Since 1995, the US Fish & Wildlife Service has managed mid-continent
mallards (*Anas platyrhynchos*) using a four-model Adaptive Harvest
Management (AHM) framework spanning two orthogonal axes of structural
ecological uncertainty (Williams et al. 1996; Nichols et al. 2007;
Johnson et al. 2015):

1.  **Harvest mortality hypothesis:** **Additive (`A`)** mortality
    (annual survival declines linearly with harvest rate $h$) versus
    **Compensatory (`C`)** mortality (hunting mortality up to a
    threshold is compensated by reduced natural mortality).
2.  **Density-dependent recruitment hypothesis:** **Strong (`S`)**
    density dependence (high productivity at low abundance, steep
    regulation near carrying capacity) versus **Weak (`W`)** density
    dependence.

Crossing the two axes yields four competing models (`AS`, `AW`, `CS`,
`CW`). Each year the manager observes the spring breeding population
$N_t$ (discretised here into 8 bins from 3M to 13.5M birds, illustrative
parameterisation following the USFWS model structure) and selects one of
four regulatory packages (`:closed` baseline, `:restrictive`,
`:moderate`, `:liberal`) to maximise discounted harvest (millions of
birds) weighted by the NAWMP conservation shoulder $\min(1, N / 8.5)$.
Lifting the four models via `AdaptiveModelPOMDP` creates a **32-state**
($8 \times 4$) dual-control POMDP!

``` julia
pops = [3.0, 4.5, 6.0, 7.5, 9.0, 10.5, 12.0, 13.5]
p_labels = [Symbol(:N_, round(Int, 10 * p)) for p in pops]
packages = [:closed, :restrictive, :moderate, :liberal]
h_rates = [0.00, 0.06, 0.11, 0.16]

function mallard_model(additive::Bool, strong_dd::Bool)
    nx, na = length(pops), length(packages)
    Ts = [zeros(Float64, nx, nx) for _ in 1:na]
    R = zeros(Float64, na, nx)
    for (ai, h) in enumerate(h_rates), (xi, N) in enumerate(pops)
        surv = additive ? 0.78 * (1.0 - h) : 0.78 * (h <= 0.14 ? 1.0 : 1.0 - (h - 0.14))
        rec = strong_dd ? max(0.22, 1.40 * exp(-0.115 * N)) :
              max(0.22, 0.82 * exp(-0.032 * N))
        mean_next = clamp(N * (surv + 0.56 * rec * (1.0 - 0.45 * h)), 2.5, 14.0)
        σ = 0.95
        probs = [exp(-0.5 * ((pj - mean_next) / σ)^2) for pj in pops]
        Ts[ai][:, xi] = probs ./ sum(probs)
        # Utility: millions of harvested birds weighted by NAWMP shoulder (goal = 8.5M)
        shoulder = min(1.0, N / 8.5)
        R[ai, xi] = h * N * shoulder
    end
    return EcologicalMDP(p_labels, packages, Ts, R; discount=0.92, baseline=:closed)
end

mallard_models = (; AS=mallard_model(true, true), AW=mallard_model(true, false),
                  CS=mallard_model(false, true), CW=mallard_model(false, false))
am_mallard = AdaptiveModelPOMDP(mallard_models)

w0 = fill(0.25, 4)
b0_m = joint_belief(am_mallard, :N_75, w0)
evpi_m = evpi_structural_uncertainty(am_mallard, :N_75, w0)

md_table(["quantity (starting at 7.5M breeding mallards)",
          "discounted shouldered harvest (M birds)"],
         [["Model AS optimal value (Additive, Strong)", round(evpi_m.model_values[1]; digits=3)],
          ["Model AW optimal value (Additive, Weak)", round(evpi_m.model_values[2]; digits=3)],
          ["Model CS optimal value (Compensatory, Strong)",
           round(evpi_m.model_values[3]; digits=3)],
          ["Model CW optimal value (Compensatory, Weak)",
           round(evpi_m.model_values[4]; digits=3)],
          ["No-learning fixed-weight policy value",
           round(evpi_m.no_learning_value; digits=3)],
          ["Perfect structural information value", round(evpi_m.perfect_value; digits=3)],
          ["EVPI of resolving structural uncertainty", round(evpi_m.evpi; digits=3)]])
```

| quantity (starting at 7.5M breeding mallards) | discounted shouldered harvest (M birds) |
|:---|---:|
| Model AS optimal value (Additive, Strong) | 10.76 |
| Model AW optimal value (Additive, Weak) | 13.19 |
| Model CS optimal value (Compensatory, Strong) | 17.67 |
| Model CW optimal value (Compensatory, Weak) | 22.33 |
| No-learning fixed-weight policy value | 15.76 |
| Perfect structural information value | 15.99 |
| EVPI of resolving structural uncertainty | 0.23 |

Notice how each structural hypothesis prescribes a distinct regulatory
package across breeding population levels, and compare the passive
(`passive_adaptive_policy`) and active dual-control
(`active_adaptive_policy`) recommendations under equal model weights:

``` julia
passive_pol = passive_adaptive_policy(am_mallard)
active_pol = active_adaptive_policy(am_mallard; b0=b0_m, solver=:pbvi, n_beliefs=64,
                                    max_iter=60, rng=Xoshiro(14))

md_table(["breeding pop (M)", "AS opt", "AW opt", "CS opt", "CW opt", "Passive (equal w)",
          "Active PBVI (equal w)"],
         [Any[pops[i],
              policy_action(passive_pol.model_policies[1], i),
              policy_action(passive_pol.model_policies[2], i),
              policy_action(passive_pol.model_policies[3], i),
              policy_action(passive_pol.model_policies[4], i),
              passive_pol(joint_belief(am_mallard, i, w0), 1),
              alpha_action(active_pol, joint_belief(am_mallard, i, w0))]
          for i in eachindex(pops)])
```

| breeding pop (M) | AS opt | AW opt | CS opt | CW opt | Passive (equal w) | Active PBVI (equal w) |
|:---|---:|---:|---:|---:|---:|---:|
| 3 | `closed` | `closed` | `moderate` | `moderate` | `closed` | `closed` |
| 4.5 | `closed` | `closed` | `liberal` | `moderate` | `closed` | `moderate` |
| 6 | `liberal` | `closed` | `liberal` | `liberal` | `moderate` | `liberal` |
| 7.5 | `liberal` | `closed` | `liberal` | `liberal` | `liberal` | `liberal` |
| 9 | `liberal` | `liberal` | `liberal` | `liberal` | `liberal` | `liberal` |
| 10.5 | `liberal` | `liberal` | `liberal` | `liberal` | `liberal` | `liberal` |
| 12 | `liberal` | `liberal` | `liberal` | `liberal` | `liberal` | `liberal` |
| 13.5 | `liberal` | `liberal` | `liberal` | `liberal` | `liberal` | `liberal` |

Finally, we simulate 25-year closed-loop trajectories under each of the
four true models starting from equal prior weights
$w_0 = (0.25, 0.25, 0.25, 0.25)$ (averaged across 20 replicates per true
model) to measure how fast Bayesian updating identifies the true
ecological dynamics under passive versus active adaptive management:

``` julia
function mean_true_weight_trajectory(am, pol, true_model_idx, w0; horizon=25, n_reps=20,
                                     seed=100)
    mname = am.model_names[true_model_idx]
    init_state = Symbol(:N_75_, mname)
    b0 = joint_belief(am, :N_75, w0)
    trajs = zeros(Float64, horizon + 1)
    returns = Float64[]
    for r in 1:n_reps
        sim = simulate_pomdp(am.pomdp, pol, b0; horizon, initial_state=init_state,
                             rng=Xoshiro(seed + r))
        push!(returns, sim.discounted_return)
        for t in 1:(horizon + 1)
            trajs[t] += belief_over_models(am, sim.beliefs[t])[true_model_idx]
        end
    end
    return trajs ./ n_reps, mean(returns)
end

p_learn = plot(; xlabel="Year", ylabel="Mean posterior weight on true model",
               ylims=(0, 1.05), title="Bayesian structural learning across 4 Mallard models")
rows_sim = Any[]
for (idx, mname) in enumerate(am_mallard.model_names)
    w_pass, ret_pass = mean_true_weight_trajectory(am_mallard, passive_pol, idx, w0;
                                                   seed=200 + 50 * idx)
    w_act, ret_act = mean_true_weight_trajectory(am_mallard, active_pol, idx, w0;
                                                 seed=200 + 50 * idx)
    plot!(p_learn, 0:25, w_act; label="$(mname) (active)")
    plot!(p_learn, 0:25, w_pass; label="$(mname) (passive)", linestyle=:dash)
    push!(rows_sim,
          Any[mname, round(w_pass[end]; digits=3), round(w_act[end]; digits=3),
              round(ret_pass; digits=2), round(ret_act; digits=2)])
end

md_table(["true model", "final P(true) passive", "final P(true) active",
          "mean return passive", "mean return active"], rows_sim)
```

| true model | final P(true) passive | final P(true) active | mean return passive | mean return active |
|:---|---:|---:|---:|---:|
| `AS` | 0.67 | 0.66 | 9.49 | 9.57 |
| `AW` | 0.54 | 0.53 | 10.95 | 10.95 |
| `CS` | 0.81 | 0.82 | 15.38 | 15.4 |
| `CW` | 1 | 1 | 19.21 | 19.21 |

``` julia
png_figure(p_learn)
```

![](02_ecology_reed1979_and_mallard_ahm_files/figure-commonmark/cell-7-output-1.png)

## What to take from this

- `solve_continuous_sdp` reproduces Reed’s (1979) analytical optimal
  constant escapement $f'(S^*) = 1/\gamma$ across both Beverton–Holt and
  Ricker dynamics, with linear spline interpolation handling absorbing
  extinction boundaries unconditionally and Chebyshev collocation
  achieving sub-0.02% accuracy on smooth positive stock domains.
- `AdaptiveModelPOMDP` automatically lifts competing ecological
  hypotheses into a unified dual-control POMDP, enabling direct
  quantification of structural EVPI, side-by-side comparison of passive
  and active policies, and closed-loop tracking of Bayesian model weight
  convergence.
