using Test
using Random: Xoshiro
using FiniteKernels: FiniteKernels, FiniteAxis, FiniteKernel, FiniteSpace, kernel_matrix,
    state
using DecisionAnalysis: DecisionAnalysis, DecisionProblem, Experiment, IndividualsUtility,
    MaxExpectedUtility, OutcomeTable, PayoffTable, adaptive_management,
    decide, evpi, first_choice
using Tables: Tables
using ResilienceCore: ResilienceCore, CoarseningBound, MarkovKernel, coarsening_bound,
    compose_bounds, derivation_events, derivation_ledger, mixing_time,
    resilience, stationary_distribution
using SciMLBase: SciMLBase, ODEProblem, SDEProblem
using POMDPs: POMDPs
using POMDPTools: POMDPTools
using DiscreteValueIteration: ValueIterationSolver
using NativeSARSOP: SARSOPSolver
using AdaptiveManagement

@testset "Weak-dependency extensions" begin
    @testset "AdaptiveManagementFiniteKernelsExt" begin
        @test Base.get_extension(
            AdaptiveManagement,
            :AdaptiveManagementFiniteKernelsExt
        ) !==
            nothing
        X = FiniteSpace(FiniteAxis(:state, [:extant, :extinct]))
        Y = FiniteSpace(FiniteAxis(:obs, [:absent, :present]))
        kT_none = FiniteKernel(X, X, [9 // 10 0 // 1; 1 // 10 1 // 1])
        kT_man = FiniteKernel(X, X, [95 // 100 0 // 1; 5 // 100 1 // 1])
        kO_pass = FiniteKernel(X, Y, [99 // 100 1 // 1; 1 // 100 0 // 1])
        kO_surv = FiniteKernel(X, Y, [2 // 10 1 // 1; 8 // 10 0 // 1])
        R = [100 // 1 0 // 1; 85 // 1 -15 // 1]

        mdp = EcologicalMDP([:wait, :manage], [kT_none, kT_man], R; discount = 9 // 10)
        @test state_labels(mdp) == [:extant, :extinct]
        pomdp = EcologicalPOMDP(mdp, [kO_pass, kO_surv]; signal_of = :next)
        @test observation_labels(pomdp) == [:absent, :present]

        pol = policy_iteration(mdp)
        k_closed = FiniteKernel(mdp, pol)
        @test kernel_matrix(k_closed) == policy_transition_matrix(mdp, pol)
        k_act = FiniteKernel(mdp, :manage)
        @test kernel_matrix(k_act) == transition_matrix(mdp, :manage)

        # Exact Bayesian parity between FiniteKernel belief_update and vector belief_update
        prior_k = state(X, [3 // 5, 2 // 5])
        post_k, p_k = belief_update(pomdp, prior_k, :manage, :absent)
        post_v, p_v = belief_update(pomdp, [3 // 5, 2 // 5], :manage, :absent)
        @test p_k == p_v
        @test vec(kernel_matrix(post_k)) == post_v
    end

    @testset "AdaptiveManagementDecisionAnalysisExt" begin
        @test Base.get_extension(
            AdaptiveManagement,
            :AdaptiveManagementDecisionAnalysisExt
        ) !== nothing
        # Build from DecisionAnalysis problem & round-trip
        pt = PayoffTable([:safe, :probe], [:bad, :good], [0 // 1 0 // 1; -3 // 2 1 // 1])
        dp = DecisionProblem(pt, [1 // 2, 1 // 2]; baseline = :safe)
        ex = Experiment(
            [1 // 1 0 // 1; 0 // 1 1 // 1]; signals = [:failed, :worked],
            states = [:bad, :good]
        )
        pomdp = EcologicalPOMDP(
            dp, (; probe = ex); discount = 1 // 1, horizon = 3,
            signal_of = :current
        )
        sol_da = adaptive_management(dp, (; probe = ex); horizon = 3)
        sol_am = adaptive_value_decomposition(pomdp, [0.5, 0.5]; horizon = 3)
        @test isapprox(sol_am.fixed_plan, Float64(sol_da.no_learning); atol = 1.0e-10)
        @test isapprox(sol_am.passive, Float64(sol_da.passive); atol = 1.0e-10)
        @test isapprox(sol_am.active, Float64(sol_da.active); atol = 1.0e-10)
        @test isapprox(sol_am.perfect, Float64(sol_da.perfect); atol = 1.0e-10)

        # Reverse direction: to_decision_analysis
        bundle = to_decision_analysis(pomdp, [0.5, 0.5])
        da2 = adaptive_management(
            bundle.problem, bundle.experiments;
            transitions = bundle.transitions,
            signal_of = bundle.signal_of, horizon = 3
        )
        @test isapprox(da2.active, Float64(sol_da.active); atol = 1.0e-10)

        # MSEComparison -> DecisionAnalysis.OutcomeTable -> DecisionProblem -> decide
        om = OperatingModel(;
            name = :toy_stock,
            step = (B, c, p, rng) -> max(
                0.0,
                (B - c) +
                    p.r * (B - c) *
                    (1.0 - (B - c) / 100.0)
            ),
            initial_state = 60.0, params = [(r = 0.4,), (r = 0.6,)], b_msy = 50.0,
            b_lim = 20.0
        )
        comp = compare_procedures(
            om,
            [
                :closed => ConstantRateHCR(0.0),
                :hockey => HockeyStickHCR(20.0, 50.0, 0.25),
            ];
            horizon = 15, n_replicates = 12, seed = 1
        )
        ot = OutcomeTable(comp)
        dp_mse = DecisionProblem(ot, IndividualsUtility(:mean_yield); baseline = :closed)
        @test first_choice(decide(dp_mse, MaxExpectedUtility())) === :hockey

        # Dynamic vs Static VOI & active-vs-passive dual-control probing bridge
        # States: :trap, :base, :cue, :bonanza; two competing models with IDENTICAL
        # immediate rewards so single-period static EVPI == 0, while active probing unlocks
        # massive multi-period dual-control learning!
        p_states = [:trap, :base, :cue, :bonanza]
        p_actions = [:safe, :act_A, :act_B, :probe]
        R_same = [
            -8.0 5.0 5.0 16.0;
            -8.0 0.0 0.0 16.0;
            -8.0 0.0 0.0 16.0;
            -8.0 -2.0 -2.0 14.0
        ]
        T_safe = [
            1.0 0.0 0.0 0.0;
            0.0 1.0 0.0 0.0;
            0.0 0.0 1.0 0.0;
            0.0 0.0 0.0 1.0
        ]
        T_win = [
            1.0 0.0 0.0 0.0;
            0.0 0.0 0.0 0.0;
            0.0 0.0 0.0 0.0;
            0.0 1.0 1.0 1.0
        ]
        T_lose = [
            1.0 1.0 1.0 0.0;
            0.0 0.0 0.0 0.0;
            0.0 0.0 0.0 0.0;
            0.0 0.0 0.0 1.0
        ]
        T_probe_A = [
            1.0 0.0 0.0 0.0;
            0.0 0.05 0.05 0.0;
            0.0 0.95 0.95 0.0;
            0.0 0.0 0.0 1.0
        ]
        T_probe_B = [
            1.0 0.0 0.0 0.0;
            0.0 0.95 0.95 0.0;
            0.0 0.05 0.05 0.0;
            0.0 0.0 0.0 1.0
        ]
        mA = EcologicalMDP(
            p_states, p_actions, [T_safe, T_win, T_lose, T_probe_A], R_same;
            discount = 0.9
        )
        mB = EcologicalMDP(
            p_states, p_actions, [T_safe, T_lose, T_win, T_probe_B], R_same;
            discount = 0.9
        )
        am_probe = AdaptiveModelPOMDP((; model_A = mA, model_B = mB))
        b0_probe = joint_belief(am_probe, :base, [0.5, 0.5])

        # Horizon = 1 exact collapse to single-period static DecisionAnalysis.evpi
        voi_h1 = static_vs_dynamic_voi(am_probe, b0_probe; horizon = 1, rng = Xoshiro(1))
        @test voi_h1 isa DynamicVOIComparison
        @test isapprox(voi_h1.static_evpi, 0.0; atol = 1.0e-12)
        @test isapprox(voi_h1.dynamic_evpi, voi_h1.static_evpi; atol = 1.0e-10)
        @test isapprox(voi_h1.value_of_probing, 0.0; atol = 1.0e-10)

        # Multi-period finite horizon (H = 6): static VOI == 0 vastly understates probing!
        voi_fh = static_vs_dynamic_voi(
            am_probe, b0_probe; horizon = 6, n_beliefs = 64, rng = Xoshiro(1)
        )
        @test isapprox(voi_fh.static_evpi, 0.0; atol = 1.0e-12)
        @test voi_fh.fixed_plan <= voi_fh.passive_adaptive + 1.0e-8
        @test voi_fh.passive_adaptive < voi_fh.active_adaptive - 1.0
        @test voi_fh.active_adaptive <= voi_fh.perfect_dynamic + 1.0e-8
        @test voi_fh.value_of_probing > 10.0
        @test voi_fh.value_of_learning > 10.0
        @test voi_fh.dynamic_evpi > voi_fh.static_evpi + 10.0
        @test voi_fh.structural_evpi > 10.0
        @test voi_fh.static_understates_learning
        @test voi_fh.static_understates_evpi
        @test isapprox(
            dynamic_evpi(am_probe, b0_probe; horizon = 6, n_beliefs = 64, rng = Xoshiro(1)),
            voi_fh.dynamic_evpi; atol = 1.0e-12
        )
        @test isapprox(
            value_of_probing(
                am_probe, b0_probe; horizon = 6, n_beliefs = 64, rng = Xoshiro(1)
            ),
            voi_fh.value_of_probing; atol = 1.0e-12
        )

        # Infinite horizon (SARSOP): exact ordering and static-vs-dynamic divergence
        voi_inf = static_vs_dynamic_voi(
            am_probe, b0_probe; tol = 0.5, solver = :sarsop, rng = Xoshiro(1)
        )
        @test isapprox(voi_inf.static_evpi, 0.0; atol = 1.0e-12)
        @test voi_inf.fixed_plan <= voi_inf.passive_adaptive + 1.0e-6
        @test voi_inf.passive_adaptive < voi_inf.active_adaptive - 10.0
        @test voi_inf.active_adaptive <= voi_inf.active_upper + 1.0e-6
        @test voi_inf.active_upper <= voi_inf.perfect_dynamic + 1.0e-6
        @test voi_inf.value_of_probing > 20.0
        @test voi_inf.static_understates_learning
        @test voi_inf.static_understates_evpi
        @test isapprox(
            voi_inf.structural_evpi,
            evpi_structural_uncertainty(am_probe, :base, [0.5, 0.5]).evpi; atol = 1.0e-8
        )

        # Tables.jl & Base.show (compact, plain, markdown, html)
        @test Tables.istable(DynamicVOIComparison)
        @test length(collect(Tables.rows(voi_fh))) == 11
        @test occursin("DynamicVOIComparison", sprint(show, voi_fh))
        @test occursin("value_of_probing", sprint(show, MIME("text/plain"), voi_fh))
        @test occursin("| metric |", sprint(show, MIME("text/markdown"), voi_fh))
        @test occursin("<table>", sprint(show, MIME("text/html"), voi_fh))
    end

    @testset "AdaptiveManagementResilienceCoreExt" begin
        @test Base.get_extension(
            AdaptiveManagement,
            :AdaptiveManagementResilienceCoreExt
        ) !==
            nothing
        T1 = [0.7 0.2; 0.3 0.8]
        T2 = [0.5 0.1; 0.5 0.9]
        mdp = EcologicalMDP(
            [:low, :high], [:wait, :boost], [T1, T2], [1.0 10.0; 0.0 9.0];
            discount = 0.9
        )
        pol = policy_iteration(mdp)
        mk = MarkovKernel(mdp, pol)
        @test isapprox(
            stationary_distribution(mk),
            stationary_policy_distribution(mdp, pol); atol = 1.0e-10
        )
        @test resilience(mk) > 0.0
        @test mixing_time(mk) !== nothing

        # Provenance ledger and certified CoarseningBound from SARSOP
        @test length(derivation_events(pol)) == 1
        @test derivation_ledger(pol).model_name === :policy_iteration

        pomdp = EcologicalPOMDP(mdp, [:o_low, :o_high], [0.8 0.2; 0.2 0.8])
        sars = solve_sarsop(pomdp, [0.5, 0.5]; tol = 1.0e-2, max_iter = 100, rng = Xoshiro(3))
        cb = coarsening_bound(sars; fine_model = :exact_tiger, coarse_model = :sarsop_policy)
        @test cb isa CoarseningBound
        @test cb.error_bound == sars.bellman_gap
        cb2 = coarsening_bound(:sarsop_policy, :deployed_hcr, 0.05; metric = :l1)
        chained = compose_bounds(cb, cb2)
        @test isapprox(chained.error_bound, cb.error_bound + 0.05; atol = 1.0e-12)
        @test length(derivation_events(sars)) == 1
        @test derivation_ledger(sars).model_name === :sarsop
    end

    @testset "AdaptiveManagementSciMLBaseExt (ODEProblem & SDEProblem)" begin
        @test Base.get_extension(AdaptiveManagement, :AdaptiveManagementSciMLBaseExt) !==
            nothing
        # Harvested logistic ODE: dB/dt = r B (1 - B/K) - h
        logistic_ode = ODEProblem(
            (u, p, t) -> p.r * u * (1.0 - u / p.K) - p.h, 50.0,
            (0.0, 1.0), (r = 0.5, K = 100.0, h = 0.0)
        )
        om_ode = OperatingModel(
            logistic_ode; name = :logistic_ode, dt = 1.0,
            harvest_param = :h, b_msy = 50.0, b_lim = 20.0
        )
        res_ode = run_mse(
            om_ode, HockeyStickHCR(20.0, 50.0, 0.2); horizon = 15,
            n_replicates = 4, seed = 1
        )
        @test res_ode.mean_yield > 5.0
        @test res_ode.collapse_probability == 0.0

        # EcologicalMPC directly wrapping ODEProblem
        mpc_ode = EcologicalMPC(
            logistic_ode; dt = 1.0, harvest_param = :h,
            stage_reward = (x, u) -> u, terminal_value = x -> 1.5 * x,
            horizon = 4, discount = 0.95, control_bounds = (0.0, 20.0),
            state_floor = 30.0
        )
        act = mpc_action(mpc_ode, 60.0)
        @test act.feasible && act.action > 0.0

        # Stochastic logistic SDEProblem with seeded Euler-Maruyama
        logistic_sde = SDEProblem(
            (u, p, t) -> p.r * u * (1.0 - u / p.K) - p.h,
            (u, p, t) -> p.σ * u, 50.0, (0.0, 1.0),
            (r = 0.5, K = 100.0, h = 0.0, σ = 0.1)
        )
        om_sde = OperatingModel(
            logistic_sde; name = :logistic_sde, dt = 1.0,
            harvest_param = :h, b_msy = 50.0, b_lim = 20.0
        )
        r1 = run_mse(om_sde, ConstantRateHCR(0.2); horizon = 12, n_replicates = 10, seed = 5)
        r2 = run_mse(om_sde, ConstantRateHCR(0.2); horizon = 12, n_replicates = 10, seed = 5)
        @test r1.biomass == r2.biomass
        @test r1.yield_se > 0.0
    end

    @testset "AdaptiveManagementPOMDPsExt (DiscreteValueIteration & NativeSARSOP)" begin
        @test Base.get_extension(AdaptiveManagement, :AdaptiveManagementPOMDPsExt) !==
            nothing

        # 1. Marescot-style 4-state conservation MDP: cross-check value_iteration vs DiscreteValueIteration
        states = [:extinct, :low, :medium, :high]
        actions = [
            :do_nothing, :habitat_restoration, :predator_control,
            :intensive_management,
        ]
        T_none = [
            1.0 0.32 0.05 0.0;
            0.0 0.56 0.35 0.1;
            0.0 0.12 0.48 0.35;
            0.0 0.0 0.12 0.55
        ]
        T_hab = [
            1.0 0.14 0.02 0.0;
            0.0 0.44 0.18 0.04;
            0.0 0.32 0.52 0.24;
            0.0 0.1 0.28 0.72
        ]
        T_pred = [
            1.0 0.1 0.01 0.0;
            0.0 0.4 0.14 0.03;
            0.0 0.36 0.5 0.2;
            0.0 0.14 0.35 0.77
        ]
        T_int = [
            1.0 0.03 0.0 0.0;
            0.0 0.22 0.05 0.01;
            0.0 0.45 0.38 0.12;
            0.0 0.3 0.57 0.87
        ]
        R_m = [
            0.0 25.0 70.0 120.0;
            -15.0 10.0 55.0 105.0;
            -24.0 1.0 46.0 96.0;
            -45.0 -20.0 25.0 75.0
        ]
        mdp = EcologicalMDP(
            states, actions, [T_none, T_hab, T_pred, T_int], R_m;
            discount = 0.95
        )

        pm_mdp = as_pomdps_mdp(mdp; initial_distribution = [0.0, 0.5, 0.35, 0.15])
        @test pm_mdp isa POMDPs.MDP{Symbol, Symbol}
        @test POMDPs.states(pm_mdp) == states
        @test POMDPs.actions(pm_mdp) == actions
        @test POMDPs.discount(pm_mdp) == 0.95
        @test !POMDPs.isterminal(pm_mdp, :low)

        dvi_pol = POMDPs.solve(
            ValueIterationSolver(; max_iterations = 10_000, belres = 1.0e-11),
            pm_mdp
        )
        am_pol = value_iteration(mdp; tol = 1.0e-11)
        for (i, s) in enumerate(states)
            @test isapprox(POMDPs.value(dvi_pol, s), am_pol.values[i]; atol = 1.0e-7)
            @test POMDPs.action(dvi_pol, s) === policy_action(am_pol, s)
        end

        # 2. Chadès 2008 discounted tiger POMDP: cross-check solve_sarsop vs NativeSARSOP
        V_t, Cm_t, Cs_t = 175_133.0, 18_784.0, 10_840.0
        dies(q) = [1.0 - q 0.0; q 1.0]
        looks(d) = [1.0 - d 1.0; d 0.0]
        tiger = EcologicalPOMDP(
            [:extant, :extinct], [:nothing, :manage, :survey],
            [:absent, :present],
            [dies(0.1), dies(0.05816), dies(0.1)],
            [looks(0.01), looks(0.01), looks(0.78193)],
            [V_t 0.0; V_t - Cm_t -Cm_t; V_t - Cs_t -Cs_t];
            discount = 0.95, signal_of = :next
        )
        pm_tiger = as_pomdps_pomdp(tiger; initial_belief = [1.0, 0.0])
        @test pm_tiger isa POMDPs.POMDP{Symbol, Symbol, Symbol}
        @test POMDPs.observations(pm_tiger) == [:absent, :present]
        ns_pol = POMDPs.solve(
            SARSOPSolver(; precision = 1.0e-2, max_time = 10.0, verbose = false),
            pm_tiger
        )
        am_sars = solve_sarsop(tiger, [1.0, 0.0]; tol = 1.0e-2, max_iter = 300, rng = Xoshiro(1))
        for b in ([1.0, 0.0], [0.8, 0.2], [0.5, 0.5], [0.2, 0.8])
            b_cat = POMDPTools.SparseCat([:extant, :extinct], b)
            v_ns = POMDPs.value(ns_pol, b_cat)
            v_am = alpha_value(am_sars, b)
            @test isapprox(v_am, v_ns; rtol = 1.0e-4)
        end

        # 3. 2-patch 4-state cryptic metapopulation POMDP: solve_sarsop vs NativeSARSOP
        bits2 = [(0, 0), (0, 1), (1, 0), (1, 1)]
        mp2_states = [:p00, :p01, :p10, :p11]
        mp2_obs = [:o00, :o01, :o10, :o11]
        function build_mp2_T(e1, e2, col)
            T = zeros(Float64, 4, 4)
            for (j, s) in enumerate(bits2)
                p1 = s[1] == 1 ? 1 - e1 : (s[2] == 1 ? col : 0.0)
                p2 = s[2] == 1 ? 1 - e2 : (s[1] == 1 ? col : 0.0)
                for (i, sp) in enumerate(bits2)
                    T[i, j] = (sp[1] == 1 ? p1 : 1 - p1) * (sp[2] == 1 ? p2 : 1 - p2)
                end
            end
            return T
        end
        function build_mp2_O(d1, d2)
            O = zeros(Float64, 4, 4)
            for (j, s) in enumerate(bits2), (i, o) in enumerate(bits2)
                p1 = s[1] == 0 ? Float64(o[1] == 0) : (o[1] == 1 ? d1 : 1 - d1)
                p2 = s[2] == 0 ? Float64(o[2] == 0) : (o[2] == 1 ? d2 : 1 - d2)
                O[i, j] = p1 * p2
            end
            return O
        end
        mp2 = EcologicalPOMDP(
            mp2_states, [:do_nothing, :manage_p1, :survey], mp2_obs,
            [
                build_mp2_T(0.2, 0.25, 0.25),
                build_mp2_T(0.05, 0.25, 0.35),
                build_mp2_T(0.2, 0.25, 0.25),
            ],
            [
                build_mp2_O(0.15, 0.15), build_mp2_O(0.15, 0.15),
                build_mp2_O(0.9, 0.85),
            ],
            [0.0 10.0 12.0 22.0; -3.5 6.5 8.5 18.5; -2.0 8.0 10.0 20.0];
            discount = 0.85, signal_of = :next
        )
        b0_mp2 = fill(0.25, 4)
        pm_mp2 = as_pomdps_pomdp(mp2; initial_belief = b0_mp2)
        ns_mp2 = POMDPs.solve(
            SARSOPSolver(; precision = 1.0e-2, max_time = 10.0, verbose = false),
            pm_mp2
        )
        am_mp2 = solve_sarsop(mp2, b0_mp2; tol = 1.0e-2, max_iter = 300, rng = Xoshiro(3))
        v_ns_mp2 = POMDPs.value(ns_mp2, POMDPTools.SparseCat(mp2_states, b0_mp2))
        @test am_mp2.lower_bound <= v_ns_mp2 + 1.0e-2
        @test v_ns_mp2 <= am_mp2.upper_bound + 1.0e-2
        @test isapprox(am_mp2.lower_bound, v_ns_mp2; atol = 2.0e-2)

        # 4. AdaptiveModelPOMDP wrapping & signal_of = :current guard
        m1 = EcologicalMDP(
            [:low, :high], [:wait, :act],
            [[0.8 0.3; 0.2 0.7], [0.4 0.1; 0.6 0.9]], [1.0 8.0; 0.0 7.0];
            discount = 0.9
        )
        m2 = EcologicalMDP(
            [:low, :high], [:wait, :act],
            [[0.7 0.2; 0.3 0.8], [0.2 0.05; 0.8 0.95]], [1.0 8.0; 0.0 7.0];
            discount = 0.9
        )
        am = AdaptiveModelPOMDP((; m1, m2))
        pm_am = as_pomdps_pomdp(am)
        @test length(POMDPs.states(pm_am)) == 4
        @test length(POMDPs.observations(pm_am)) == 2
        pomdp_curr = EcologicalPOMDP(m1, [:o1, :o2], [0.8 0.2; 0.2 0.8]; signal_of = :current)
        @test_throws POMDPDomainError as_pomdps_pomdp(pomdp_curr)
    end
end
