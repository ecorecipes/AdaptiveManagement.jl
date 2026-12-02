# AdaptiveManagement.jl

Sequential ecological decision-making under uncertainty: finite-state and constrained MDPs,
scalable POMDPs (QMDP, FIB, PBVI, Perseus, SARSOP), dual-control multi-model adaptive
management, continuous-state stochastic dynamic programming, ecological MPC with particle
belief filtering, harvest control rules and closed-loop Management Strategy Evaluation (MSE),
and conservation real options.

## Invariants that must not be broken

- **Strictly Catlab-free core (ADR 0009):** zero `Catlab`, `GATlab`, or `ACSets` in `[deps]`,
  `[weakdeps]`, `[extras]`, `docs/`, or `vignettes/`. Never define or export `:compose`,
  `:otimes`, `:id`, `:mcopy`, `:delete`, `:braid`, `:dom`, `:codom`, `:regret`, or `:regrets`.
- **Solver-agnostic JuMP:** `JuMP` is in `[deps]` for `cmdp_program`; no solver (`HiGHS`)
  in `[deps]` (`HiGHS` appears only in `[extras]` and `vignettes/Project.toml`). All core
  MDP, POMDP, ContinuousSDP, MPC, HCR/MSE, and real-options solvers run in pure Julia.
- **Layouts:** Transition matrices `T[a][s′, s] = P(s′ | s, a)` and observation matrices
  `O[a][o, s] = P(o | s, a)` are **column-stochastic** (outputs in rows, current state in
  columns), matching `DecisionAnalysis.jl` and `FiniteKernels.jl`. Reward and cost matrices
  `R[a, s]` place actions in rows and states in columns.
- **Zero `Core.Box`:** never assign to a captured variable inside a nested closure; enforced
  by `test/test_docstrings.jl`.
- **Docstrings and typed exceptions:** every exported name owned by `AdaptiveManagement`
  carries a docstring (`test/test_docstrings.jl`). Domain errors subtype
  `AdaptiveManagementError` in `src/errors.jl` (ADR 0013); never use bare `error(...)` in
  library code.
- **Weak-dependency extensions:** `FiniteKernels`, `DecisionAnalysis`, `ResilienceCore`,
  `SciMLBase`, and `POMDPs` + `POMDPTools` (`as_pomdps_mdp`, `as_pomdps_pomdp`) live strictly
  in `[weakdeps]` / `[extensions]` (never in `[deps]`). Extension bridges dispatch through
  `Base.get_extension` with zero method overwrites.
- **Cross-language validation (`validation/`):** `validation/mdp_pomdp_reference.R` (R
  `MDPtoolbox` + `pomdp`) and `validation/cmdp_sdp_reference.py` (Python `NumPy`/`SciPy`)
  write numerical JSON fixtures to `test/fixtures/validation/`; `test/test_validation.jl`
  reads only those fixtures so `Pkg.test()` stays 100% pure Julia. Never copy GPL R source
  or package datasets into this repository.
- **Reproducible randomness:** seeded `Random.Xoshiro` throughout; `compare_procedures`
  uses Common Random Numbers (CRN) per replicate.

## Commands

```sh
julia +1.13 --project -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia +1.13 scripts/render_vignettes.jl
julia +1.13 scripts/sync_vignettes.jl && julia +1.13 scripts/sync_vignettes.jl --check
julia +1.13 --project=docs docs/make.jl --no-deploy
```

## Style

`Runic.jl` formatting (`julia +1.13 --project=@runic -m Runic --inplace .`); `snake_case` functions, `CamelCase` types, leading
underscore for internals; British spelling in prose and American in identifiers; no emojis.
Never `@ref` another package's types in docstrings (use code spans).
