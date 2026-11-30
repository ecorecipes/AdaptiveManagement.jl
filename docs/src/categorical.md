# Categorical architecture blueprint (`CategoricalAdaptiveManagement.jl`)

Per **ADR 0009**, `AdaptiveManagement.jl` is a strictly **Catlab-free numerical core**: it
has zero dependencies on `Catlab`, `GATlab`, or `ACSets`, and never defines or exports
reserved categorical generic names (`compose`, `otimes`, `id`, `mcopy`, `delete`, `braid`,
`dom`, `codom`, `regret`, `regrets`). Instead, its core data structures and operators are
designed so that a thin companion package **`CategoricalAdaptiveManagement.jl`** can sit
directly above it, binding these concrete ecological control semantics to categorical
theories in `MarkovCategories.jl` and `CategoricalDecisionAnalysis.jl`.

This page documents the exact categorical semantics satisfied by `AdaptiveManagement.jl`
and verified by `test/test_algebraic_laws.jl`.

## 1. Bellman steps and dynamic programming as parametric lenses

A one-step ecological decision process with state space $S$, action space $A$, transition
kernel $T : S \times A \to \mathcal{D}(S)$, and reward $R : S \times A \to \mathbb{R}$
forms a morphism in the category of **parametric stochastic lenses**
$\mathbf{Para}(\mathbf{StochLens})$ (Capucci et al. 2022; Hedges 2018):

- **Forward pass (play / dynamics):** given state $s \in S$ and parameterised control
  action $a \in A$, emit next-state distribution $T_a(\cdot \mid s) \in \mathcal{D}(S)$
  together with immediate stage reward $R(a, s)$.
- **Backward pass (coplay / Bellman value pullback):** given a continuation value function
  $V : S \to \mathbb{R}$ on the next state, pull back the expected continuation value along
  $T_a$ via the expectation Eilenberg–Moore algebra $\mathbb{E} : \mathcal{D}(\mathbb{R}) \to \mathbb{R}$:
  $$(T_a^* V)(s) = \sum_{s' \in S} T_a[s', s] \, V(s')$$
  and combine with immediate reward to produce the Q-value $Q(a, s) = R(a, s) + \gamma (T_a^* V)(s)$.
- **Parametric argmax selection (`bellman_backup`):** taking $\max_{a \in A} Q(a, s)$
  yields the Bellman optimality operator $\mathcal{T} : \mathbb{R}^S \to \mathbb{R}^S$.

Because the expectation algebra is an ordered Eilenberg–Moore algebra (in the flat/nested
classification of `CategoricalDecisionAnalysis.jl`, Brede & Botta 2021), $\mathcal{T}$
satisfies the three exact algebraic laws verified in `test/test_algebraic_laws.jl`:

1. **Banach contraction:** $\|\mathcal{T} V_1 - \mathcal{T} V_2\|_\infty \le \gamma \|V_1 - V_2\|_\infty$.
2. **Order monotonicity:** $V_1 \le V_2 \implies \mathcal{T} V_1 \le \mathcal{T} V_2$.
3. **Constant-shift equivariance:** $\mathcal{T}(V + c\mathbf{1}) = \mathcal{T} V + \gamma c \mathbf{1}$.

In `ContinuousSDP`, replacing discrete sums by Gauss–Hermite / Gauss–Legendre quadrature
preserves positivity of weights, and `:linear` interpolation preserves monotonicity
($\Pi_{\text{lin}}$ is a positive Markov operator of norm $1$), so the projected Bellman
operator $\Pi_{\text{lin}} \circ \mathcal{T}$ remains a strict $\gamma$-contraction. By
contrast, high-degree global Chebyshev projection $\Pi_{\text{cheb}}$ has Lebesgue constant
$\Lambda_n > 1$ and is guaranteed contractive only when $\gamma \Lambda_n < 1$ or on smooth
domains away from boundary discontinuities.

## 2. POMDP belief dynamics as Kleisli liftings and coalgebras on $\mathcal{D}(S)$

In a partially observable model (`EcologicalPOMDP`), each action $a \in A$ carries a
transition kernel $T_a : S \to \mathcal{D}(S)$ and an observation channel
$O_a : S \to \mathcal{D}(O)$ in **FinStoch** (`FiniteKernels.jl`).

The Bayesian belief update (`belief_update`) is the **categorical disintegration**
(`FiniteKernels.invert_kernel`) in the partial Markov category of sub-stochastic kernels
(Cho & Jacobs 2019; Fritz 2020; Di Lavore & Román 2023):

- For `signal_of = :next`, push prior $b : I \to S$ forward through $T_a$ to obtain
  $b_{\text{pred}} = T_a \circ b$, then disintegrate $O_a$ against $b_{\text{pred}}$ to
  obtain the evidence marginal $p(o \mid b, a)$ and posterior belief $b'_{a, o} : I \to S$.
- For `signal_of = :current`, disintegrate $O_a$ against $b$ first, then push the
  posterior forward through $T_a$.

Lifting to the belief space $\Delta(S) = \mathcal{D}(S)$ turns the POMDP into a
**coalgebra**
$$\Delta(S) \times A \longrightarrow \mathcal{D}\big(\Delta(S)\big)$$
sending $(b, a)$ to the distribution over next beliefs $\sum_o P(o \mid b, a) \, \delta_{b'_{a,o}}$.

This connects directly to `CategoricalDecisionAnalysis.jl`'s flat vs. nested algebra
classification:

- **Fixed open-loop plan (`fixed_plan`):** collapses the nested distribution over future
  beliefs via the monad multiplication $\mu : \mathcal{D}(\mathcal{D}(S)) \to \mathcal{D}(S)$
  *before* maximising over actions.
- **Active adaptive management (`active`):** keeps the nested tree structure, maximising
  over actions *after* each observation branching.
- **Information value as Jensen / interchange gap:** because $\max_a$ is convex, the
  ordering
  $$V_{\text{fixed}} \le V_{\text{passive}} \le V_{\text{active}} \le V_{\text{SARSOP-upper}} \le V_{\text{FIB}} \le V_{\text{QMDP}} \le V_{\text{perfect}}$$
  arises structurally from swapping $\max$ and $\mathbb{E}$ (the same Blackwell/Kantorovich
  interchange gap formalised in `CategoricalDecisionAnalysis.jl`).

For `AdaptiveModelPOMDP`, lifting $M$ competing ecological MDPs over physical states
$\mathcal{X}$ into $\mathcal{X} \times \mathcal{M}$ is the coproduct (sum) of transition
endokernels indexed by the static discrete parameter space $\mathcal{M}$, paired with the
projection observation channel $\pi_{\mathcal{X}} : \mathcal{X} \times \mathcal{M} \to \mathcal{X}$.

## 3. Closed-loop MSE as a categorical feedback trace

A closed-loop Management Strategy Evaluation (`run_mse`, `compare_procedures`) composes
five stochastic/deterministic morphisms in sequence and closes the loop around the
ecological state $X$ via a **categorical feedback trace** $\operatorname{Tr}^X$ in a
traced symmetric monoidal category of stochastic kernels (Katayama & Román 2023; Fritz 2020):

```mermaid
flowchart LR
    OM["Operating Model (OM): X × C → D(X)"] -->|"true state X"| Obs["Observation Model: X → D(Y)"]
    Obs -->|"index Y"| Est["State Estimator / Particle Filter: B × Y → D(B)"]
    Est -->|"belief B"| HCR["Management Procedure (HCR / MPC / POMDP): B → C_target"]
    HCR -->|"advised catch"| Impl["Implementation Model: C_target × X → D(C)"]
    Impl -->|"realised catch C (feedback trace)"| OM
```

Each single-period open-loop morphism
$$\Phi : X \otimes M \longrightarrow \mathcal{D}(X \otimes M \otimes \text{Metrics})$$
(carrying ecological state $X$ and internal controller memory $M$, such as a `ParticleState`
or POMDP belief vector $b$) is iterated $H$ times by sequential Kleisli composition.
Common Random Numbers (CRN) in `compare_procedures` corresponds to fixing the external
randomness wire $\Omega$ shared across parallel morphisms, so differences between management
procedures factor cleanly through a single coupling.

## 4. Composable fidelity certificates via `ResilienceCore.CoarseningBound`

Approximating an intractable exact POMDP by a point-based or anytime solver (`solve_pbvi`,
`solve_sarsop`) introduces a controlled value-function coarsening error. Through
`AdaptiveManagementResilienceCoreExt`, any [`AlphaVectorPolicy`](@ref) carrying certified
upper and lower bounds exports a `ResilienceCore.CoarseningBound`:

```julia
cb = coarsening_bound(sarsop_policy; fine_model = :exact_pomdp, coarse_model = :sarsop_policy)
```

whose `error_bound = upper_bound - lower_bound` composes associatively via
`ResilienceCore.compose_bounds` with downstream surrogate, state-lumping, or rule-deployment
bounds (such as replacing a belief-space SARSOP policy by a simple deployable `HockeyStickHCR`
for field managers), feeding directly into `ResilienceCore.derivation_ledger` model cards
and `CategoricalDecisionAnalysis.jl` fidelity pipelines.
