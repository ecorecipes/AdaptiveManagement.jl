# Validation against other software

Comparisons of `AdaptiveManagement.jl` with established R packages (`MDPtoolbox`, `pomdp`
/ `pomdpSolve`), with independent Python reference implementations (`NumPy` / `SciPy`), and
with the `JuliaPOMDP` ecosystem (`DiscreteValueIteration.jl` and `NativeSARSOP.jl` via the
weak-dependency bridge `AdaptiveManagementPOMDPsExt`).

The R and Python scripts here write compact JSON fixtures, together with version provenance,
under `test/fixtures/validation/`. The Julia test suite (`test/test_validation.jl`) only
reads those fixtures, so `Pkg.test()` stays 100% pure Julia with zero R or Python
dependency.

**Licence boundary:** `MDPtoolbox` (BSD-3-Clause) and `pomdp` / `pomdpSolve` (GPL-3) are
invoked purely as external numerical oracles. Neither source code nor bundled datasets from
any R package are copied into this repository; every ecological transition, observation,
reward, and cost matrix in the scripts is constructed from scratch from published equations
or first principles.

## What is compared

| Quantity | Reference | Script | Fixture |
|:--|:--|:--|:--|
| Infinite-horizon VI, PI, and finite-horizon backward induction on ecological MDPs (Marescot 4-state conservation, 5-state stochastic fishery, Chadès 2-state underlying MDP) | R `MDPtoolbox` 4.0.4 (`mdp_value_iteration`, `mdp_policy_iteration`, `mdp_finite_horizon`) | `mdp_pomdp_reference.R` | `test/fixtures/validation/r_mdp_pomdp_reference.json` |
| Infinite-horizon and finite-horizon POMDP values (Chadès 2008 discounted & $H = 10$, 4-state 2-patch cryptic metapopulation discounted & $H = 4$, Cassandra tiger) | R `pomdp` 1.2.7 / `pomdpSolve` 1.0.7 (`pomdp-solve` 5.3 `incprune` and `grid`) | `mdp_pomdp_reference.R` | `test/fixtures/validation/r_mdp_pomdp_reference.json` |
| Constrained MDP occupation-measure LP (`ConstrainedMDP` on 3-state habitat and 4-state Marescot budget frontier, including infeasibility and optimal randomised policies) | Independent Python `scipy.optimize.linprog` (HiGHS) formulation | `cmdp_sdp_reference.py` | `test/fixtures/validation/py_cmdp_sdp_reference.json` |
| Finite-horizon $H = 5$ exact belief-tree POMDP (`fixed_plan`, `passive`, `active`, `perfect`) and infinite-horizon `QMDP` & `FIB` bounds under both `signal_of = :next` and `signal_of = :current` | Independent Python exact recursive belief-tree solver and matrix VI | `cmdp_sdp_reference.py` | `test/fixtures/validation/py_cmdp_sdp_reference.json` |
| Reed (1979) analytical optimal escapement $S^*$ (Beverton–Holt and Ricker) and continuous-state stochastic dynamic programming (Gauss–Legendre FVI) | Independent Python `scipy.optimize.brentq`, `scipy.interpolate.interp1d`, and `scipy.optimize.minimize_scalar` | `cmdp_sdp_reference.py` | `test/fixtures/validation/py_cmdp_sdp_reference.json` |
| Binomial-lattice optimal stopping and option value of waiting across five volatility regimes ($\sigma \in \{0.05, 0.12, 0.20, 0.30, 0.40\}$) | Independent Python Cox–Ross–Rubinstein backward induction | `cmdp_sdp_reference.py` | `test/fixtures/validation/py_cmdp_sdp_reference.json` |
| Native `POMDPs.jl` interoperability (`as_pomdps_mdp`, `as_pomdps_pomdp`) across MDPs and POMDPs | Julia `POMDPs` 1.0.0, `POMDPTools` 1.1.0, `DiscreteValueIteration` 0.4.8, `NativeSARSOP` 0.1.4 | `compare_all.jl` & `test/test_extensions.jl` | Live in `Pkg.test()` |

## Versions used

- R 4.6.0 (2026-04-24), `MDPtoolbox` 4.0.4, `pomdp` 1.2.7, `pomdpSolve` 1.0.7 (`pomdp-solve`
  5.3), `jsonlite` 2.0.0.
- Python 3.9.6, `numpy` 2.0.2, `scipy` 1.13.1 (`validation/requirements.txt`).
- Julia 1.13.4, `JuMP` 1.32.1, `HiGHS` 1.27.0, `POMDPs` 1.0.0, `POMDPTools` 1.1.0,
  `DiscreteValueIteration` 0.4.8, `NativeSARSOP` 0.1.4, `JSON` 1.13.4.

## How to run

From the package root:

```sh
# R: packages installed to the user library
Rscript -e 'install.packages(c("MDPtoolbox", "pomdp", "jsonlite"), repos = "https://cloud.r-project.org")'
Rscript validation/mdp_pomdp_reference.R

# Python: a local virtual environment (ignored by git)
python3 -m venv validation/.venv
validation/.venv/bin/pip install -r validation/requirements.txt
validation/.venv/bin/python validation/cmdp_sdp_reference.py

# Julia: pure-Julia suite (reads fixtures + runs POMDPs.jl extension tests)
julia +1.13 --project -e 'using Pkg; Pkg.test()'

# Side-by-side summary table across R, Python, and JuliaPOMDP
julia +1.13 -e 'using Pkg; Pkg.activate(; temp=true); Pkg.develop(path="."); Pkg.add(["Distributions","HiGHS","JSON","POMDPs","POMDPTools","DiscreteValueIteration","NativeSARSOP"]); include("validation/compare_all.jl")'
```

## Results

### Finite MDPs against R `MDPtoolbox` and `DiscreteValueIteration.jl`

Every optimal policy vector matches identically across all three implementations.

| Problem & solver | Reference | Max $|V_{\text{AM}} - V_{\text{ref}}|$ | Policy match |
|:--|:--|--:|:--|
| Marescot 4-state conservation (`γ = 0.95`), PI | R `MDPtoolbox` 4.0.4 | `1.36e-12` | Exact (`[1, 4, 4, 2]`) |
| Marescot 4-state conservation (`γ = 0.95`), VI | R `MDPtoolbox` 4.0.4 | `1.14e-12` | Exact (`[1, 4, 4, 2]`) |
| Marescot 4-state conservation (`γ = 0.95`), VI | `DiscreteValueIteration.jl` 0.4.8 | `9.55e-12` | Exact (`[1, 4, 4, 2]`) |
| Marescot 4-state conservation (`H = 25`), FH | R `MDPtoolbox` 4.0.4 | `4.55e-13` | Exact (`[1, 4, 4, 2]`) |
| Stochastic 5-state fishery (`γ = 0.90`), PI | R `MDPtoolbox` 4.0.4 | `3.69e-13` | Exact (`[1, 1, 1, 2, 3]`) |
| Stochastic 5-state fishery (`γ = 0.90`), VI | R `MDPtoolbox` 4.0.4 | `7.67e-13` | Exact (`[1, 1, 1, 2, 3]`) |
| Stochastic 5-state fishery (`γ = 0.90`), VI | `DiscreteValueIteration.jl` 0.4.8 | `5.34e-12` | Exact (`[1, 1, 1, 2, 3]`) |
| Stochastic 5-state fishery (`H = 15`), FH | R `MDPtoolbox` 4.0.4 | `5.12e-13` | Exact (`[1, 1, 1, 2, 3]`) |
| Chadès 2008 underlying MDP (`γ = 0.95`), PI | R `MDPtoolbox` 4.0.4 | `0.00e+00` | Exact (`[2, 1]`) |
| Chadès 2008 underlying MDP (`γ = 1.0, H = 30`), FH | R `MDPtoolbox` 4.0.4 | `0.00e+00` | Exact (`[2, 1]`) |

### POMDPs against R `pomdp` (`pomdp-solve` 5.3) and `NativeSARSOP.jl`

| Problem & initial belief $b_0$ | `solve_sarsop` $[V_{\text{LB}}, V_{\text{UB}}]$ | `solve_pbvi` | R `pomdp` (`pomdp-solve`) | `NativeSARSOP.jl` |
|:--|:--|--:|--:|--:|
| Chadès 2008 discounted (`γ = 0.95`, $b_0 = [1, 0]$) | `[1405287.0815, 1405287.0880]` | `1405287.0674` | `1405287.0855` (`incprune`) | `1405287.0816` |
| Chadès 2008 finite (`γ = 1.0, H = 10`, $b_0 = [1, 0]$) | — | `1217309.2653` (`exact_2d`) | `1217309.2653` (`incprune`, diff `0.00e+00`) | — |
| 4-state 2-patch cryptic metapop (`γ = 0.85`, uniform $b_0$) | `[48.499858, 48.509013]` | `48.499874` | `48.499225` (`grid`, `fg_points = 150`) | `48.499983` |
| 4-state 2-patch cryptic metapop (`γ = 0.85, H = 4`, uniform $b_0$) | — | `30.617821` | `30.617821` (`incprune`, diff `3.41e-13`) | — |
| Cassandra tiger (`γ = 0.75`, $b_0 = [0.5, 0.5]$) | `[1.933393, 1.933443]` | `1.933437` | `1.933439` (`incprune`) | `1.933416` |

In every discounted problem, the exact `pomdp-solve` or `NativeSARSOP.jl` value lies inside
(or within tolerance of) our certified SARSOP sawtooth bracket
$[V_{\text{LB}}(b_0), V_{\text{UB}}(b_0)]$. Across all test beliefs stored in the fixture,
`solve_sarsop`, `solve_pbvi`, `solve_fib`, and `solve_qmdp` satisfy the hierarchy
$V_{\text{LB}} \le V^* \le V_{\text{UB}} \le V_{\text{FIB}} \le V_{\text{QMDP}}$.

### CMDPs, 3-state POMDP bounds, Reed Continuous SDP, and Real Options against Python `NumPy` / `SciPy`

| Quantity | `AdaptiveManagement.jl` | Python (`NumPy` / `SciPy`) | Difference |
|:--|--:|--:|--:|
| 3-state habitat CMDP objective (randomised policy) | `572.72140698` | `572.72140698` | `0.00e+00` |
| Marescot 4-state CMDP frontier, $B = 120$ | Infeasible | Infeasible | Exact |
| Marescot 4-state CMDP frontier, $B = 280$ (randomised) | `1702.51475112` | `1702.51475112` | `0.00e+00` |
| Marescot 4-state CMDP frontier, $B = 380$ (randomised) | `1893.43191063` | `1893.43191063` | `2.27e-13` |
| Marescot 4-state CMDP frontier, $B = 520$ (randomised) | `1994.87726457` | `1994.87726457` | `2.27e-13` |
| 3-state POMDP (`signal_of = :next`), $H = 5$ active | `74.814656` | `74.814656` | `0.00e+00` |
| 3-state POMDP (`signal_of = :current`), $H = 5$ active | `74.685324` | `74.685324` | `1.42e-14` |
| 3-state POMDP (`signal_of = :next`), infinite QMDP | `226.36035801` | `226.36035801` | `4.78e-11` |
| 3-state POMDP (`signal_of = :next`), infinite FIB | `220.25785202` | `220.25785201` | `8.47e-09` |
| 3-state POMDP (`signal_of = :current`), infinite QMDP | `226.36035801` | `226.36035801` | `4.78e-11` |
| 3-state POMDP (`signal_of = :current`), infinite FIB | `219.73614617` | `219.73614616` | `8.27e-09` |
| Reed (1979) Beverton–Holt analytical $S^*$ | `34.409715080670` | `34.409715080671` | `3.48e-13` |
| Reed (1979) Ricker analytical $S^*$ | `40.553240523113` | `40.553240523113` | `1.35e-13` |
| Reed Beverton–Holt Continuous SDP (81 grid, 9 Gauss–Legendre), escapements | 4 test stocks | 4 test stocks | `3.83e-06` |
| Reed Beverton–Holt Continuous SDP, value function $V(x)$ | 4 test stocks | 4 test stocks | `1.93e-12` |
| Real options option value, $\sigma = 0.05$ | `2.7890288417` | `2.7890288417` | `1.78e-15` |
| Real options option value, $\sigma = 0.12$ | `10.1720466236` | `10.1720466236` | `0.00e+00` |
| Real options option value, $\sigma = 0.20$ | `18.6542759100` | `18.6542759100` | `0.00e+00` |
| Real options option value, $\sigma = 0.30$ | `28.5614100570` | `28.5614100570` | `1.42e-14` |
| Real options option value, $\sigma = 0.40$ | `37.4528345052` | `37.4528345052` | `7.11e-15` |

## Findings

1. **A stopping-tolerance defect in `reed_optimal_escapement`, caught and fixed.** On the
   initial run of `test/test_validation.jl`, `reed_optimal_escapement` differed from SciPy's
   `brentq` by `3.1e-11` on the Ricker recruitment curve ($S^* \approx 40.55$) despite
   `tol = 1e-12`. The bisection loop in `src/continuous_sdp.jl` checked
   `abs(fmid) <= tol || (hi - lo) <= tol * max(1.0, mid)`: because $|f''(S^*)| \approx 0.008$
   is small and $S^* \approx 40.55$, both criteria triggered prematurely—stopping while the
   bracket width in $S$ still exceeded $2 \times 10^{-11}$. Replacing the termination check
   with `fmid == 0.0 || (hi - lo) <= max(Float64(tol), 4.0 * eps(mid))` guarantees absolute
   bracket accuracy down to machine precision, reducing the discrepancy to `1.35e-13` on
   Ricker and `3.48e-13` on Beverton–Holt.
2. **Matrix layout and observation-timing conventions.** `AdaptiveManagement.jl` uses
   **column-stochastic** transition matrices `T[a][s′, s] = P(s′ | s, a)` and observation
   matrices `O[a][o, s] = P(o | s, a)` (matching `FiniteKernels.jl` and
   `DecisionAnalysis.jl`), and places actions in rows and states in columns of `R[a, s]`.
   Both R `MDPtoolbox` and R `pomdp` expect **row-stochastic** matrices (`P[s, s′, a]`,
   `O[s′, o]`) and `R[s, a]`; the validation script transposes explicitly at the boundary.
   Similarly, R `pomdp` and `POMDPs.jl` assume observations are emitted from the post-transition
   state (`signal_of = :next`). `as_pomdps_pomdp` enforces this explicitly by throwing
   `POMDPDomainError` if passed a `signal_of = :current` model, while the Python belief-tree
   and FIB reference validates both `:next` and `:current` modes directly.
3. **Exact vs point-based POMDP reference on 4 states.** On the 2-state discounted models
   (Chadès 2008 and Cassandra tiger) and the 4-state $H = 4$ finite-horizon metapopulation
   model, R `pomdp-solve`'s exact incremental pruning (`method = "incprune"`) converges
   quickly and agrees with our solvers to `< 1e-4` relative error (`0.00e+00` / `3.41e-13` on
   finite horizons). On the 4-state infinite-horizon metapopulation model, `incprune` grows
   prohibitively many $\alpha$-vectors, so the R fixture uses `pomdp-solve`'s point-based
   `method = "grid"` (`fg_points = 150`, yielding `48.499225`), while `NativeSARSOP.jl`
   (`48.499983`) sits squarely inside our `solve_sarsop` certified interval
   `[48.499858, 48.509013]`.

## What could not be compared externally

- **Ecological MPC and particle belief filtering** (`EcologicalMPC`, `ParticleBeliefFilter`,
  `simulate_mpc`), **harvest control rules and closed-loop MSE** (`run_mse`,
  `compare_procedures`), and **dual-control `AdaptiveModelPOMDP`** wrappers have no direct
  drop-in counterpart in `MDPtoolbox` or `pomdp`. They are verified in `test/` against
  analytical receding-horizon/filtering invariants, Common Random Numbers (CRN) monotonicity,
  exact `Rational` arithmetic, and `DecisionAnalysis.adaptive_management` parity (via
  `AdaptiveManagementDecisionAnalysisExt`).
