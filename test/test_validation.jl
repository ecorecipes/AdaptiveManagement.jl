using Test
using JSON: JSON
using Distributions: Uniform
using HiGHS: HiGHS
using Random: Xoshiro
using AdaptiveManagement

const _FIXTURES_DIR = joinpath(@__DIR__, "fixtures", "validation")

@testset "Cross-language validation fixtures (R MDPtoolbox/pomdp & Python SciPy)" begin
    r_ref = JSON.parsefile(joinpath(_FIXTURES_DIR, "r_mdp_pomdp_reference.json"))
    py_ref = JSON.parsefile(joinpath(_FIXTURES_DIR, "py_cmdp_sdp_reference.json"))

    # ==========================================================================
    # 1. R MDPtoolbox 4.0.4 parity (value_iteration, policy_iteration, finite_horizon_mdp)
    # ==========================================================================
    @testset "R MDPtoolbox parity: Marescot, Fishery, and Chadès underlying MDPs" begin
        # 1a. Marescot conservation MDP
        m_T = [
            [
                1.0 0.32 0.05 0.0;
                0.0 0.56 0.35 0.1;
                0.0 0.12 0.48 0.35;
                0.0 0.0 0.12 0.55
            ],
            [
                1.0 0.14 0.02 0.0;
                0.0 0.44 0.18 0.04;
                0.0 0.32 0.52 0.24;
                0.0 0.1 0.28 0.72
            ],
            [
                1.0 0.1 0.01 0.0;
                0.0 0.4 0.14 0.03;
                0.0 0.36 0.5 0.2;
                0.0 0.14 0.35 0.77
            ],
            [
                1.0 0.03 0.0 0.0;
                0.0 0.22 0.05 0.01;
                0.0 0.45 0.38 0.12;
                0.0 0.3 0.57 0.87
            ],
        ]
        m_R = [
            0.0 25.0 70.0 120.0;
            -15.0 10.0 55.0 105.0;
            -24.0 1.0 46.0 96.0;
            -45.0 -20.0 25.0 75.0
        ]
        mdp_m = EcologicalMDP(
            [:extinct, :low, :medium, :high],
            [
                :do_nothing, :habitat_restoration, :predator_control,
                :intensive_management,
            ], m_T, m_R; discount = 0.95
        )
        ref_m = r_ref["mdps"]["marescot_conservation"]
        vi_m = value_iteration(mdp_m; tol = 1.0e-12)
        pi_m = policy_iteration(mdp_m)
        fh10_m = finite_horizon_mdp(mdp_m; horizon = 10)
        fh25_m = finite_horizon_mdp(mdp_m; horizon = 25)
        @test isapprox(vi_m.values, Float64.(ref_m["vi_values"]); atol = 1.0e-9)
        @test vi_m.policy == Int.(ref_m["vi_policy"])
        @test isapprox(pi_m.values, Float64.(ref_m["pi_values"]); atol = 1.0e-9)
        @test pi_m.policy == Int.(ref_m["pi_policy"])
        @test isapprox(fh10_m.values[1, :], Float64.(ref_m["fh10_values_t1"]); atol = 1.0e-9)
        @test fh10_m.policies[1, :] == Int.(ref_m["fh10_policy_t1"])
        @test isapprox(fh25_m.values[1, :], Float64.(ref_m["fh25_values_t1"]); atol = 1.0e-9)
        @test fh25_m.policies[1, :] == Int.(ref_m["fh25_policy_t1"])

        # 1b. Stochastic 5-state fishery MDP
        f_T = [
            [
                1.0 0.1 0.0 0.0 0.0;
                0.0 0.45 0.1 0.0 0.0;
                0.0 0.35 0.4 0.1 0.0;
                0.0 0.1 0.4 0.5 0.15;
                0.0 0.0 0.1 0.4 0.85
            ],
            [
                1.0 0.2 0.02 0.0 0.0;
                0.0 0.5 0.2 0.05 0.0;
                0.0 0.25 0.48 0.25 0.05;
                0.0 0.05 0.25 0.5 0.35;
                0.0 0.0 0.05 0.2 0.6
            ],
            [
                1.0 0.45 0.15 0.03 0.0;
                0.0 0.4 0.4 0.17 0.05;
                0.0 0.15 0.35 0.45 0.25;
                0.0 0.0 0.1 0.3 0.45;
                0.0 0.0 0.0 0.05 0.25
            ],
        ]
        f_R = [
            0.0 0.0 0.0 0.0 0.0;
            0.0 4.0 12.0 22.0 30.0;
            0.0 7.0 20.0 36.0 50.0
        ]
        mdp_f = EcologicalMDP(
            [:collapsed, :low, :medium, :high, :abundant],
            [:closed, :moderate, :heavy], f_T, f_R; discount = 0.9
        )
        ref_f = r_ref["mdps"]["stochastic_fishery"]
        vi_f = value_iteration(mdp_f; tol = 1.0e-12)
        pi_f = policy_iteration(mdp_f)
        fh15_f = finite_horizon_mdp(mdp_f; horizon = 15)
        @test isapprox(vi_f.values, Float64.(ref_f["vi_values"]); atol = 1.0e-9)
        @test vi_f.policy == Int.(ref_f["vi_policy"])
        @test isapprox(pi_f.values, Float64.(ref_f["pi_values"]); atol = 1.0e-9)
        @test pi_f.policy == Int.(ref_f["pi_policy"])
        @test isapprox(fh15_f.values[1, :], Float64.(ref_f["fh15_values_t1"]); atol = 1.0e-9)
        @test fh15_f.policies[1, :] == Int.(ref_f["fh15_policy_t1"])

        # 1c. Chadès 2008 underlying fully-observed MDP
        V_t, Cm_t, Cs_t = 175_133.0, 18_784.0, 10_840.0
        dies(q) = [1.0 - q 0.0; q 1.0]
        c_T = [dies(0.1), dies(0.05816), dies(0.1)]
        c_R = [V_t 0.0; V_t - Cm_t -Cm_t; V_t - Cs_t -Cs_t]
        mdp_c = EcologicalMDP(
            [:extant, :extinct], [:nothing, :manage, :survey], c_T, c_R;
            discount = 0.95
        )
        ref_c = r_ref["mdps"]["chades_underlying_mdp"]
        @test isapprox(
            value_iteration(mdp_c; tol = 1.0e-10).values,
            Float64.(ref_c["vi_values"]); rtol = 1.0e-9
        )
        @test isapprox(
            policy_iteration(mdp_c).values, Float64.(ref_c["pi_values"]);
            rtol = 1.0e-10
        )
        mdp_c1 = EcologicalMDP(
            [:extant, :extinct], [:nothing, :manage, :survey], c_T, c_R;
            discount = 1.0
        )
        fh30_c = finite_horizon_mdp(mdp_c1; horizon = 30)
        @test isapprox(
            fh30_c.values[1, :], Float64.(ref_c["fh30_undiscounted_values_t1"]);
            rtol = 1.0e-10
        )
    end

    # ==========================================================================
    # 2. R `pomdp` 1.2.7 (`pomdp-solve` 5.3) parity
    # ==========================================================================
    @testset "R pomdp / pomdp-solve parity: Chadès 2008, 2-patch metapop, Cassandra tiger" begin
        V_t, Cm_t, Cs_t = 175_133.0, 18_784.0, 10_840.0
        dies(q) = [1.0 - q 0.0; q 1.0]
        looks(d) = [1.0 - d 1.0; d 0.0]
        tiger = EcologicalPOMDP(
            [:extant, :extinct], [:nothing, :manage, :survey],
            [:absent, :present], [dies(0.1), dies(0.05816), dies(0.1)],
            [looks(0.01), looks(0.01), looks(0.78193)],
            [V_t 0.0; V_t - Cm_t -Cm_t; V_t - Cs_t -Cs_t];
            discount = 0.95, signal_of = :next
        )
        ref_cd = r_ref["pomdps"]["chades2008_discounted"]
        sars_cd = solve_sarsop(tiger, [1.0, 0.0]; tol = 1.0e-2, max_iter = 350, rng = Xoshiro(1))
        pbvi_cd = solve_pbvi(
            tiger; b0 = [1.0, 0.0], n_beliefs = 64, max_iter = 150,
            rng = Xoshiro(1)
        )
        fib_cd = solve_fib(tiger)
        qmdp_cd = solve_qmdp(tiger)
        # Exact incprune value at b0 = [1, 0] lies inside SARSOP certified [LB, UB] bracket
        v_r_b0 = Float64(ref_cd["exact_incprune_values"][1])
        @test sars_cd.lower_bound <= v_r_b0 + 0.05
        @test v_r_b0 <= sars_cd.upper_bound + 0.05
        for (k, b_raw) in enumerate(ref_cd["beliefs"])
            b = Float64.(b_raw)
            v_r = Float64(ref_cd["exact_incprune_values"][k])
            @test isapprox(alpha_value(sars_cd, b), v_r; rtol = 1.0e-4)
            @test isapprox(alpha_value(pbvi_cd, b), v_r; rtol = 1.0e-4)
            @test v_r <= alpha_value(fib_cd, b) + 1.0e-3
            @test alpha_value(fib_cd, b) <= alpha_value(qmdp_cd, b) + 1.0e-3
        end

        # Chadès finite horizon H = 10 undiscounted exact incprune parity
        tiger_h10 = EcologicalPOMDP(
            [:extant, :extinct], [:nothing, :manage, :survey],
            [:absent, :present],
            [dies(0.1), dies(0.05816), dies(0.1)],
            [looks(0.01), looks(0.01), looks(0.78193)],
            [V_t 0.0; V_t - Cm_t -Cm_t; V_t - Cs_t -Cs_t];
            discount = 1.0, horizon = 10, signal_of = :next
        )
        pol_h10 = solve_pbvi(tiger_h10; b0 = [1.0, 0.0], horizon = 10, exact_2d = true)
        ref_h10 = r_ref["pomdps"]["chades2008_finite_h10"]
        for (k, b_raw) in enumerate(ref_h10["beliefs"])
            b = Float64.(b_raw)
            v_r = Float64(ref_h10["exact_incprune_values"][k])
            @test isapprox(alpha_value(pol_h10, b; remaining = 10), v_r; rtol = 1.0e-7)
        end

        # 4-state 2-patch cryptic metapopulation POMDP
        bits2 = [(0, 0), (0, 1), (1, 0), (1, 1)]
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
            [:p00, :p01, :p10, :p11], [:do_nothing, :manage_p1, :survey],
            [:o00, :o01, :o10, :o11],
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
        ref_mp2 = r_ref["pomdps"]["twopatch_metapop"]
        b0_mp2 = Float64.(ref_mp2["beliefs"][1])
        sars_mp2 = solve_sarsop(mp2, b0_mp2; tol = 1.0e-2, max_iter = 350, rng = Xoshiro(3))
        pbvi_mp2 = solve_pbvi(mp2; b0 = b0_mp2, n_beliefs = 80, max_iter = 120, rng = Xoshiro(3))
        v_r_mp2 = Float64(ref_mp2["grid_values"][1])
        @test isapprox(sars_mp2.lower_bound, v_r_mp2; atol = 0.05)
        @test isapprox(pbvi_mp2.lower_bound, v_r_mp2; atol = 0.05)
        @test sars_mp2.lower_bound <= v_r_mp2 + 0.05
        @test v_r_mp2 <= sars_mp2.upper_bound + 0.05

        # Finite-horizon H = 4 on 4-state metapop vs R exact incprune
        pol_mp2_h4 = solve_pbvi(mp2; b0 = b0_mp2, horizon = 4, n_beliefs = 80, rng = Xoshiro(3))
        for (k, b_raw) in enumerate(ref_mp2["beliefs"])
            b = Float64.(b_raw)
            v_r = Float64(ref_mp2["fh4_exact_incprune_values"][k])
            v_am = alpha_value(pol_mp2_h4, b; remaining = 4)
            @test v_am <= v_r + 1.0e-6
            @test isapprox(v_am, v_r; atol = 0.05)
        end

        # Textbook Cassandra Tiger POMDP (gamma = 0.75) vs R exact incprune
        cas = EcologicalPOMDP(
            [:tiger_left, :tiger_right],
            [:listen, :open_left, :open_right],
            [:hear_left, :hear_right],
            [[1.0 0.0; 0.0 1.0], [0.5 0.5; 0.5 0.5], [0.5 0.5; 0.5 0.5]],
            [
                [0.85 0.15; 0.15 0.85], [0.5 0.5; 0.5 0.5],
                [0.5 0.5; 0.5 0.5],
            ],
            [-1.0 -1.0; -100.0 10.0; 10.0 -100.0]; discount = 0.75,
            signal_of = :next
        )
        sars_cas = solve_sarsop(cas, [0.5, 0.5]; tol = 1.0e-4, max_iter = 400, rng = Xoshiro(1))
        pbvi_cas = solve_pbvi(
            cas; b0 = [0.5, 0.5], n_beliefs = 40, max_iter = 150,
            rng = Xoshiro(1)
        )
        ref_cas = r_ref["pomdps"]["cassandra_tiger"]
        for (k, b_raw) in enumerate(ref_cas["beliefs"])
            b = Float64.(b_raw)
            v_r = Float64(ref_cas["exact_incprune_values"][k])
            @test isapprox(alpha_value(sars_cas, b), v_r; atol = 1.0e-3)
            @test isapprox(alpha_value(pbvi_cas, b), v_r; atol = 1.0e-3)
        end
    end

    # ==========================================================================
    # 3. Python SciPy/NumPy parity: CMDPs, Exact POMDP Tree, QMDP/FIB, Reed SDP, Real Options
    # ==========================================================================
    @testset "Python SciPy/NumPy parity: ConstrainedMDPs" begin
        # 3-state habitat CMDP
        T3 = [
            [0.85 0.3 0.1; 0.15 0.55 0.3; 0.0 0.15 0.6],
            [0.4 0.1 0.02; 0.45 0.55 0.18; 0.15 0.35 0.8],
            [0.1 0.02 0.0; 0.35 0.28 0.08; 0.55 0.7 0.92],
        ]
        R3 = [5.0 30.0 80.0; 5.0 30.0 80.0; 5.0 30.0 80.0]
        C3_b = [0.0 0.0 0.0; 10.0 10.0 10.0; 30.0 30.0 30.0]
        C3_d = [1.0 0.0 0.0; 1.0 0.0 0.0; 1.0 0.0 0.0]
        mdp3 = EcologicalMDP(
            [:degraded, :recovering, :healthy],
            [:do_nothing, :moderate, :intensive], T3, R3; discount = 0.9
        )
        cmdp3 = ConstrainedMDP(mdp3, [0.5, 0.3, 0.2], [C3_b, C3_d], [120.0, 3.5])
        sol3 = solve_cmdp(cmdp3; optimizer = HiGHS.Optimizer)
        ref3 = py_ref["cmdps"]["habitat_3state"]
        @test isapprox(sol3.objective, Float64(ref3["objective"]); atol = 1.0e-7)
        @test isapprox(
            sol3.constraint_values, Float64.(ref3["constraint_values"]);
            atol = 1.0e-7
        )
        @test sol3.policy.is_randomized == Bool(ref3["is_randomized"])

        # Marescot 4-state CMDP frontier
        Tm = [
            [
                1.0 0.32 0.05 0.0; 0.0 0.56 0.35 0.1; 0.0 0.12 0.48 0.35;
                0.0 0.0 0.12 0.55
            ],
            [
                1.0 0.14 0.02 0.0; 0.0 0.44 0.18 0.04; 0.0 0.32 0.52 0.24;
                0.0 0.1 0.28 0.72
            ],
            [
                1.0 0.1 0.01 0.0; 0.0 0.4 0.14 0.03; 0.0 0.36 0.5 0.2;
                0.0 0.14 0.35 0.77
            ],
            [
                1.0 0.03 0.0 0.0; 0.0 0.22 0.05 0.01; 0.0 0.45 0.38 0.12;
                0.0 0.3 0.57 0.87
            ],
        ]
        Rm = repeat([0.0 25.0 70.0 120.0], 4, 1)
        Cm_e = [fill(0.0, 4)'; fill(10.0, 4)'; fill(16.0, 4)'; fill(30.0, 4)']
        Cm_q = repeat([1.0 1.0 0.0 0.0], 4, 1)
        mdpm = EcologicalMDP(
            [:extinct, :low, :medium, :high],
            [:do_nothing, :hab, :pred, :int], Tm, Rm; discount = 0.95
        )
        for B in (120.0, 280.0, 380.0, 520.0)
            ref_b = py_ref["cmdps"]["marescot_4state"][string(Int(B))]
            cm = ConstrainedMDP(mdpm, [0.0, 0.5, 0.35, 0.15], [Cm_e, Cm_q], [B, 5.0])
            sol = solve_cmdp(cm; optimizer = HiGHS.Optimizer, check_feasible = false)
            @test sol.feasible == Bool(ref_b["feasible"])
            if sol.feasible
                @test isapprox(sol.objective, Float64(ref_b["objective"]); atol = 1.0e-6)
                @test isapprox(
                    sol.constraint_values, Float64.(ref_b["constraint_values"]);
                    atol = 1.0e-6
                )
            end
        end

        # GuardrailedCMDP LP objective & exact dual shadow prices parity (< 1e-8) with SciPy
        Rg3 = [25.0 65.0 120.0; 10.0 44.0 88.0; -10.0 22.0 65.0]
        Res3 = [0.1 0.4 0.7; 0.5 0.8 0.95; 0.85 0.95 1.0]
        mdp_g3 = EcologicalMDP(
            [:degraded, :recovering, :healthy],
            [:exploit, :moderate, :intensive], T3, Rg3; discount = 0.9
        )
        for (c_str, c_val) in (
                ("0.35", 0.35), ("0.70", 0.7), ("0.85", 0.85), ("0.95", 0.95), ("1.00", 1.0),
            )
            ref_g = py_ref["guardrailed_cmdps"]["habitat_3state"][c_str]
            gcmdp = GuardrailedCMDP(
                mdp_g3, [ResilienceGuardrailSpec(:resilience, Res3, 0.75, c_val)];
                initial_belief = [0.5, 0.3, 0.2]
            )
            sol_g = solve_guardrailed_cmdp(gcmdp, HiGHS.Optimizer; check_feasible = false)
            @test sol_g.feasible == Bool(ref_g["feasible"])
            @test isapprox(
                sol_g.unconstrained_value, Float64(ref_g["unconstrained_value"]);
                atol = 1.0e-8
            )
            if sol_g.feasible
                @test isapprox(
                    sol_g.guardrailed_value, Float64(ref_g["guardrailed_value"]);
                    atol = 1.0e-8
                )
                @test isapprox(
                    sol_g.shadow_cost, Float64(ref_g["shadow_cost"]); atol = 1.0e-8
                )
                @test isapprox(
                    sol_g.shadow_prices, Float64.(ref_g["shadow_prices"]); atol = 1.0e-8
                )
                @test isapprox(
                    sol_g.flow_duals, Float64.(ref_g["flow_duals"]); atol = 1.0e-8
                )
                @test isapprox(
                    sol_g.satisfaction_probabilities,
                    Float64.(ref_g["satisfaction_probabilities"]); atol = 1.0e-8
                )
                @test sol_g.policy.is_randomized == Bool(ref_g["is_randomized"])
            end
        end

        # Dual-guardrail 4-state Marescot CMDP (both shadow prices > 0 simultaneously!)
        Rm_g = [
            0.0 40.0 90.0 140.0;
            -12.0 24.0 72.0 120.0;
            -18.0 20.0 66.0 114.0;
            -45.0 -10.0 28.0 75.0
        ]
        Res_m1 = [
            0.0 0.2 0.4 0.6;
            0.0 0.85 0.9 0.95;
            0.0 0.3 0.45 0.6;
            0.0 0.9 0.95 1.0
        ]
        Res_m2 = [
            0.0 0.2 0.4 0.55;
            0.0 0.25 0.45 0.6;
            0.0 0.85 0.9 0.95;
            0.0 0.9 0.95 1.0
        ]
        mdp_mg = EcologicalMDP(
            [:extinct, :low, :medium, :high],
            [:do_nothing, :hab, :pred, :int], Tm, Rm_g; discount = 0.95
        )
        gcmdp_dual = GuardrailedCMDP(
            mdp_mg,
            [
                ResilienceGuardrailSpec(:habitat_buffer, Res_m1, 0.75, 0.7),
                ResilienceGuardrailSpec(:recruitment_buffer, Res_m2, 0.75, 0.65),
            ];
            initial_belief = [0.0, 0.5, 0.35, 0.15]
        )
        sol_dual = solve_guardrailed_cmdp(gcmdp_dual, HiGHS.Optimizer)
        ref_dual = py_ref["guardrailed_cmdps"]["marescot_4state_dual"]
        @test sol_dual.feasible == Bool(ref_dual["feasible"])
        @test isapprox(
            sol_dual.guardrailed_value, Float64(ref_dual["guardrailed_value"]);
            atol = 1.0e-8
        )
        @test isapprox(
            sol_dual.shadow_cost, Float64(ref_dual["shadow_cost"]); atol = 1.0e-8
        )
        @test isapprox(
            sol_dual.shadow_prices, Float64.(ref_dual["shadow_prices"]); atol = 1.0e-8
        )
        @test all(>(1.0), sol_dual.shadow_prices)
        @test isapprox(
            sol_dual.flow_duals, Float64.(ref_dual["flow_duals"]); atol = 1.0e-8
        )
        @test isapprox(
            sol_dual.satisfaction_probabilities,
            Float64.(ref_dual["satisfaction_probabilities"]); atol = 1.0e-8
        )

        # Risk-sensitive MDP (entropic & CVaR) parity with independent Python solver
        ref_rs = py_ref["risk_sensitive_mdps"]["habitat_3state"]
        for (key, θ) in (
                ("entropic_-0.05", -0.05), ("entropic_-0.01", -0.01),
                ("entropic_0.00", 0.0), ("entropic_0.01", 0.01),
            )
            r_e = solve_risk_sensitive_mdp(
                mdp_g3; mode = :entropic, risk_param = θ, tol = 1.0e-11
            )
            @test isapprox(r_e.values, Float64.(ref_rs[key]["values"]); atol = 1.0e-8)
            @test r_e.policy.policy == Int.(ref_rs[key]["policy"])
        end
        for (key, α) in (("cvar_0.20", 0.2), ("cvar_0.50", 0.5), ("cvar_1.00", 1.0))
            r_c = solve_risk_sensitive_mdp(
                mdp_g3; mode = :cvar, cvar_alpha = α, tol = 1.0e-11
            )
            @test isapprox(r_c.values, Float64.(ref_rs[key]["values"]); atol = 1.0e-8)
            @test r_c.policy.policy == Int.(ref_rs[key]["policy"])
        end
    end

    @testset "Python parity: 3-state POMDP tree, QMDP, FIB, Reed SDP, and Real Options" begin
        Tp = [
            [0.8 0.25 0.05; 0.15 0.55 0.25; 0.05 0.2 0.7],
            [0.3 0.05 0.0; 0.45 0.4 0.1; 0.25 0.55 0.9],
            [0.8 0.25 0.05; 0.15 0.55 0.25; 0.05 0.2 0.7],
        ]
        Ow = [0.6 0.3 0.1; 0.3 0.4 0.3; 0.1 0.3 0.6]
        Os = [0.92 0.06 0.02; 0.06 0.88 0.06; 0.02 0.06 0.92]
        Rp = [0.0 15.0 40.0; -10.0 5.0 30.0; -4.0 11.0 36.0]
        b0 = [0.5, 0.3, 0.2]

        for (sig, fh_key, inf_key) in (
                (:next, "fh5_next", "inf_bounds_next"),
                (:current, "fh5_current", "inf_bounds_current"),
            )
            pomdp = EcologicalPOMDP(
                [:poor, :fair, :good], [:wait, :restore, :survey],
                [:o1, :o2, :o3], Tp, [Ow, Ow, Os], Rp; discount = 0.9,
                signal_of = sig
            )
            # Finite-horizon H = 5 decomposition vs independent exact Python belief tree
            ref_fh = py_ref["pomdp_3state"][fh_key]
            d5 = adaptive_value_decomposition(
                pomdp, b0; horizon = 5, n_beliefs = 64,
                rng = Xoshiro(1)
            )
            @test isapprox(d5.perfect, Float64(ref_fh["perfect"]); atol = 1.0e-9)
            @test isapprox(d5.fixed_plan, Float64(ref_fh["fixed_plan"]); atol = 1.0e-3)
            @test isapprox(d5.active, Float64(ref_fh["active"]); atol = 2.0e-2)
            @test d5.active <= Float64(ref_fh["active"]) + 1.0e-8

            # Infinite-horizon QMDP & FIB exact parity with Python
            ref_inf = py_ref["pomdp_3state"][inf_key]
            @test isapprox(
                solve_qmdp(pomdp; b0).upper_bound, Float64(ref_inf["qmdp"]);
                atol = 1.0e-7
            )
            @test isapprox(
                solve_fib(pomdp; b0).upper_bound, Float64(ref_inf["fib"]);
                atol = 1.0e-7
            )
        end

        # Reed (1979) analytical & continuous SDP parity with Python SciPy
        ref_reed = py_ref["continuous_sdp"]["reed_beverton_holt"]
        f_bh(S) = 3.0 * S / (1.0 + 0.02 * S)
        df_bh(S) = 3.0 / (1.0 + 0.02 * S)^2
        @test isapprox(
            reed_optimal_escapement(f_bh, df_bh, 0.95),
            Float64(ref_reed["analytical_S_star"]); atol = 1.0e-11
        )
        sdp_bh = ContinuousSDP(;
            state_bounds = (0.0, 120.0), action_feasible = x -> (0.0, x),
            transition = (x, h, z) -> clamp(
                z * f_bh(max(0.0, x - h)), 0.0,
                120.0
            ), reward = (x, h) -> h,
            noise_dist = Uniform(0.75, 1.25), discount = 0.95
        )
        res_bh = solve_continuous_sdp(
            sdp_bh; n_grid = 81, n_quad = 9, interpolation = :linear,
            tol = 1.0e-7, max_iter = 500
        )
        for (k, x) in enumerate(Float64.(ref_reed["test_stocks"]))
            ev = evaluate_continuous_policy(res_bh, x; greedy = true)
            @test isapprox(
                x - ev.action, Float64(ref_reed["sdp_escapements"][k]);
                atol = 1.0e-3
            )
            @test isapprox(ev.value, Float64(ref_reed["sdp_values"][k]); atol = 1.0e-3)
        end
        r_rk, K_rk, g_rk = 0.8, 100.0, 0.92
        @test isapprox(
            reed_optimal_escapement(
                S -> S * exp(r_rk * (1.0 - S / K_rk)),
                S -> (1.0 - r_rk * S / K_rk) *
                    exp(r_rk * (1.0 - S / K_rk)), g_rk
            ),
            Float64(py_ref["continuous_sdp"]["reed_ricker_analytical_S_star"]);
            atol = 1.0e-11
        )

        # Binomial-lattice real options exact parity across 5 volatilities
        for case in py_ref["real_options"]["cases"]
            vol = Float64(case["volatility"])
            res = geometric_binomial_stopping(;
                x0 = 105.0, drift = 0.0, volatility = vol,
                horizon = 25, stop_payoff = x -> x - 100.0,
                discount = 0.95
            )
            @test isapprox(res.total_value, Float64(case["total_value"]); atol = 1.0e-10)
            @test isapprox(res.immediate_npv, Float64(case["immediate_npv"]); atol = 1.0e-10)
            @test isapprox(res.continue_value, Float64(case["continue_value"]); atol = 1.0e-10)
            @test isapprox(res.option_value, Float64(case["option_value"]); atol = 1.0e-10)
            @test string(res.action) == String(case["action"])
        end
    end
end
