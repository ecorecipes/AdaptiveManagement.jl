using Test
using HiGHS: HiGHS
using JuMP: JuMP
using LinearAlgebra: dot
using Random: Xoshiro
using Statistics: mean
using AdaptiveManagement

@testset "Guardrailed CMDP, Risk-Sensitive MDPs, and Guardrailed MPC" begin
    # --------------------------------------------------------------------------
    # 1. ResilienceGuardrailSpec & GuardrailedCMDP
    # --------------------------------------------------------------------------
    @testset "GuardrailedCMDP LP, dual shadow prices, and coerced-resilience detection" begin
        T3 = [
            [0.85 0.3 0.1; 0.15 0.55 0.3; 0.0 0.15 0.6],
            [0.4 0.1 0.02; 0.45 0.55 0.18; 0.15 0.35 0.8],
            [0.1 0.02 0.0; 0.35 0.28 0.08; 0.55 0.7 0.92],
        ]
        R3 = [25.0 65.0 120.0; 10.0 44.0 88.0; -10.0 22.0 65.0]
        Res3 = [0.1 0.4 0.7; 0.5 0.8 0.95; 0.85 0.95 1.0]
        b0 = [0.5, 0.3, 0.2]

        mdp = EcologicalMDP(
            [:degraded, :recovering, :healthy],
            [:exploit, :moderate, :intensive],
            T3, R3; discount = 0.9
        )

        # Input validation
        @test_throws MDPDomainError ResilienceGuardrailSpec(:empty, zeros(0, 0), 0.5, 0.8)
        @test_throws MDPDomainError ResilienceGuardrailSpec(:nan, [NaN 1.0; 0.0 1.0], 0.5, 0.8)
        @test_throws ArgumentError ResilienceGuardrailSpec(:bad_t, Res3, Inf, 0.8)
        @test_throws ArgumentError ResilienceGuardrailSpec(:bad_p, Res3, 0.5, 1.2)
        @test_throws ArgumentError ResilienceGuardrailSpec(:bad_p2, Res3, 0.5, -0.1)

        g_ok = ResilienceGuardrailSpec(:resilience, Res3, 0.75, 0.85)
        @test_throws MDPDomainError GuardrailedCMDP(mdp, ResilienceGuardrailSpec[])
        @test_throws MDPDomainError GuardrailedCMDP(mdp, [g_ok, g_ok])
        @test_throws MDPDomainError GuardrailedCMDP(
            mdp, [ResilienceGuardrailSpec(:wrong_dim, ones(2, 2), 0.5, 0.8)]
        )
        mdp_undisc = EcologicalMDP(
            [:degraded, :recovering, :healthy],
            [:exploit, :moderate, :intensive],
            T3, R3; discount = 1.0
        )
        @test_throws MDPDomainError GuardrailedCMDP(mdp_undisc, [g_ok])

        # Default uniform initial_belief when omitted
        gcmdp_unif = GuardrailedCMDP(mdp, [g_ok])
        @test isapprox(gcmdp_unif.initial_belief, fill(1.0 / 3, 3); atol = 1.0e-12)

        # Solver-agnostic JuMP model construction
        gcmdp = GuardrailedCMDP(mdp, [g_ok]; initial_belief = b0)
        prog = guardrailed_cmdp_program(gcmdp)
        @test prog isa GuardrailedCMDPProgram
        @test prog.model isa JuMP.Model
        @test size(prog.occupation) == (3, 3)
        @test length(prog.flow_constraints) == 3
        @test length(prog.guardrail_constraints) == 1
        @test JuMP.num_variables(prog.model) == 9

        # Binding guardrail: coerced resilience detected, randomised optimal policy, positive dual
        res = solve_guardrailed_cmdp(gcmdp, HiGHS.Optimizer)
        res_kw = solve_guardrailed_cmdp(gcmdp; optimizer = HiGHS.Optimizer)
        @test res isa GuardrailedCMDPResult
        @test res.feasible && res.status === :optimal
        @test isapprox(res.guardrailed_value, res_kw.guardrailed_value; atol = 1.0e-12)
        @test res.coerced_detected
        @test res.guardrail_breach_detected
        @test !res.baseline_erosion_detected
        @test res.unconstrained_violates == [:resilience]
        @test res.policy.is_randomized
        @test res.policy.action_probabilities !== nothing
        @test res.shadow_cost > 0.0
        @test isapprox(
            res.shadow_cost, res.unconstrained_value - res.guardrailed_value; atol = 1.0e-11
        )
        @test res.shadow_prices[1] > 0.0
        @test res.satisfaction_probabilities[1] >= 0.85 - 1.0e-9
        @test res.unconstrained_satisfaction[1] < 0.85

        # Strong LP duality: V*_guard == μ0 ⋅ v* - c ⋅ y*
        dual_obj = dot(b0, res.flow_duals) - dot(res.min_probs, res.shadow_prices)
        @test isapprox(res.guardrailed_value, dual_obj; atol = 1.0e-9)

        # Exact marginal sensitivity: y_1 == -dV*/dc_1
        eps_c = 1.0e-5
        g_pert = ResilienceGuardrailSpec(:resilience, Res3, 0.75, 0.85 + eps_c)
        res_pert = solve_guardrailed_cmdp(
            GuardrailedCMDP(mdp, [g_pert]; initial_belief = b0), HiGHS.Optimizer
        )
        fd_price = (res.guardrailed_value - res_pert.guardrailed_value) / eps_c
        @test isapprox(res.shadow_prices[1], fd_price; rtol = 1.0e-5)

        # Non-binding guardrail: zero shadow cost, zero dual, no coercion
        g_loose = ResilienceGuardrailSpec(:resilience, Res3, 0.75, 0.35)
        res_loose = solve_guardrailed_cmdp(
            GuardrailedCMDP(mdp, [g_loose]; initial_belief = b0), HiGHS.Optimizer
        )
        @test res_loose.feasible
        @test !res_loose.coerced_detected
        @test isapprox(res_loose.shadow_cost, 0.0; atol = 1.0e-9)
        @test isapprox(res_loose.shadow_prices[1], 0.0; atol = 1.0e-9)
        @test isapprox(res_loose.guardrailed_value, res_loose.unconstrained_value; atol = 1.0e-9)

        # Monotonicity along guardrail probability frontier
        vals = Float64[]
        for c in (0.35, 0.6, 0.75, 0.85, 0.92)
            rc = solve_guardrailed_cmdp(
                GuardrailedCMDP(
                    mdp, [ResilienceGuardrailSpec(:resilience, Res3, 0.75, c)];
                    initial_belief = b0
                ), HiGHS.Optimizer
            )
            @test rc.feasible
            push!(vals, rc.guardrailed_value)
        end
        for k in 1:(length(vals) - 1)
            @test vals[k] >= vals[k + 1] - 1.0e-9
        end

        # Infeasible guardrail: raises MDPDomainError when check_feasible=true, graceful otherwise
        g_imposs = ResilienceGuardrailSpec(:impossible, fill(0.0, 3, 3), 0.5, 0.5)
        gcmdp_inf = GuardrailedCMDP(mdp, [g_imposs]; initial_belief = b0)
        @test_throws MDPDomainError solve_guardrailed_cmdp(gcmdp_inf, HiGHS.Optimizer)
        res_inf = solve_guardrailed_cmdp(
            gcmdp_inf, HiGHS.Optimizer; check_feasible = false
        )
        @test !res_inf.feasible
        @test isnan(res_inf.guardrailed_value)
        @test res_inf.coerced_detected

        # Baseline erosion detection when MDP carries a baseline action
        mdp_base = EcologicalMDP(
            [:degraded, :recovering, :healthy],
            [:exploit, :moderate, :intensive],
            T3, R3; discount = 0.9, baseline = :intensive
        )
        res_base = solve_guardrailed_cmdp(
            GuardrailedCMDP(mdp_base, [g_loose]; initial_belief = b0), HiGHS.Optimizer
        )
        @test !res_base.guardrail_breach_detected
        @test res_base.baseline_erosion_detected
        @test res_base.coerced_detected

        # Compact show
        @test occursin("GuardrailedCMDPResult", sprint(show, res))
    end

    # --------------------------------------------------------------------------
    # 2. Risk-Sensitive MDPs (Entropic & Coherent CVaR)
    # --------------------------------------------------------------------------
    @testset "RiskSensitiveMDP: entropic & coherent CVaR Bellman backups" begin
        # 3-state ecosystem with a high-mean/crash-risk action vs a safe precautionary action
        # States: :collapsed, :moderate, :thriving
        T_safe = [
            1.0 0.0 0.0;
            0.0 0.7 0.2;
            0.0 0.3 0.8
        ]
        T_risky = [
            1.0 0.15 0.1;
            0.0 0.15 0.1;
            0.0 0.7 0.8
        ]
        R_rs = [
            0.0 14.0 22.0;   # :safe (moderate reward, zero collapse risk)
            0.0 38.0 46.0    # :risky (much higher mean reward, 10–15% collapse risk)
        ]
        mdp = EcologicalMDP(
            [:collapsed, :moderate, :thriving], [:safe, :risky],
            [T_safe, T_risky], R_rs; discount = 0.9
        )
        vi = value_iteration(mdp; tol = 1.0e-11)
        @test policy_action(vi, :moderate) === :risky

        # Entropic risk-neutral limit (risk_param = 0.0) matches value_iteration exactly
        rs_e0 = solve_risk_sensitive_mdp(mdp; mode = :entropic, risk_param = 0.0, tol = 1.0e-10)
        @test rs_e0 isa RiskSensitiveMDPResult
        @test rs_e0.converged
        @test isapprox(rs_e0.values, vi.values; atol = 1.0e-8)
        @test isapprox(rs_e0.certainty_equivalent_diff, zeros(3); atol = 1.0e-8)
        @test !any(rs_e0.policy_differs)

        # Entropic risk-averse vs risk-seeking ordering & policy shift
        rs_e_hi = solve_risk_sensitive_mdp(mdp; mode = :entropic, risk_param = -0.2, tol = 1.0e-10)
        rs_e_lo = solve_risk_sensitive_mdp(mdp; mode = :entropic, risk_param = -0.02, tol = 1.0e-10)
        rs_e_seek = solve_risk_sensitive_mdp(mdp; mode = :entropic, risk_param = 0.02, tol = 1.0e-10)
        @test rs_e_hi.converged && rs_e_lo.converged && rs_e_seek.converged
        for s in 1:3
            @test rs_e_hi.values[s] <= rs_e_lo.values[s] + 1.0e-9
            @test rs_e_lo.values[s] <= vi.values[s] + 1.0e-9
            @test vi.values[s] <= rs_e_seek.values[s] + 1.0e-9
            # Double inequality for risk-averse control: V*_rs <= V_rn(π_rs) <= V*_rn
            @test rs_e_hi.values[s] <= rs_e_hi.expected_values_under_policy[s] + 1.0e-9
            @test rs_e_hi.expected_values_under_policy[s] <= rs_e_hi.risk_neutral_values[s] + 1.0e-9
        end
        # Strong risk aversion switches away from :risky toward :safe in :moderate or :thriving
        @test any(rs_e_hi.policy_differs)
        @test policy_action(rs_e_hi.policy, :moderate) === :safe

        # Extreme risk aversion stability (log-sum-exp must never overflow/NaN)
        rs_extreme = solve_risk_sensitive_mdp(mdp; mode = :entropic, risk_param = -20.0, tol = 1.0e-9)
        @test all(isfinite, rs_extreme.values)
        @test rs_extreme.converged

        # Coherent CVaR mode: alpha = 1.0 matches value_iteration exactly
        rs_c1 = solve_risk_sensitive_mdp(mdp; mode = :cvar, cvar_alpha = 1.0, tol = 1.0e-10)
        @test rs_c1.converged
        @test isapprox(rs_c1.values, vi.values; atol = 1.0e-8)
        @test isapprox(rs_c1.risk_premium, zeros(3); atol = 1.0e-8)

        # CVaR monotonicity in alpha and policy shift to :safe
        rs_c01 = solve_risk_sensitive_mdp(mdp; mode = :cvar, cvar_alpha = 0.1, tol = 1.0e-10)
        rs_c02 = solve_risk_sensitive_mdp(mdp; mode = :cvar, cvar_alpha = 0.15, tol = 1.0e-10)
        rs_c05 = solve_risk_sensitive_mdp(mdp; mode = :cvar, cvar_alpha = 0.5, tol = 1.0e-10)
        for s in 1:3
            @test rs_c01.values[s] <= rs_c02.values[s] + 1.0e-9
            @test rs_c02.values[s] <= rs_c05.values[s] + 1.0e-9
            @test rs_c05.values[s] <= vi.values[s] + 1.0e-9
            @test rs_c02.values[s] <= rs_c02.expected_values_under_policy[s] + 1.0e-9
            @test rs_c02.expected_values_under_policy[s] <= vi.values[s] + 1.0e-9
        end
        @test any(rs_c02.policy_differs)
        @test policy_action(rs_c02.policy, :moderate) === :safe

        # Translation equivariance of one-step risk-sensitive backup (cash invariance)
        V_test = [0.0, 15.0, 42.0]
        shift = 17.5
        for kw in ((; mode = :entropic, risk_param = -0.3), (; mode = :cvar, cvar_alpha = 0.3))
            b1 = risk_sensitive_bellman_backup(mdp, V_test; kw...)
            b2 = risk_sensitive_bellman_backup(mdp, V_test .+ shift; kw...)
            @test isapprox(b2.values, b1.values .+ mdp.discount * shift; atol = 1.0e-10)
            @test b1.policy == b2.policy
        end

        # Finite-horizon & RiskSensitiveMDP wrapper (works with undiscounted discount = 1.0)
        mdp_fh = EcologicalMDP(
            [:collapsed, :moderate, :thriving], [:safe, :risky],
            [T_safe, T_risky], R_rs; discount = 1.0
        )
        rs_wrap = RiskSensitiveMDP(mdp_fh; mode = :cvar, cvar_alpha = 0.25, horizon = 12)
        res_fh = solve_risk_sensitive_mdp(rs_wrap)
        @test res_fh.converged && res_fh.horizon == 12
        @test all(res_fh.values .<= res_fh.risk_neutral_values .+ 1.0e-9)
        res_fh_rn = solve_risk_sensitive_mdp(
            mdp_fh; mode = :entropic, risk_param = 0.0, horizon = 12
        )
        @test isapprox(res_fh_rn.values, res_fh_rn.risk_neutral_values; atol = 1.0e-10)

        # Validation & strict ConvergenceError
        @test_throws ArgumentError RiskSensitiveMDP(mdp; mode = :bad)
        @test_throws ArgumentError RiskSensitiveMDP(mdp; mode = :cvar, cvar_alpha = 0.0)
        @test_throws ArgumentError RiskSensitiveMDP(mdp; mode = :cvar, cvar_alpha = 1.5)
        @test_throws ArgumentError RiskSensitiveMDP(mdp; mode = :entropic, risk_param = NaN)
        @test_throws MDPDomainError solve_risk_sensitive_mdp(mdp_fh)
        @test_throws ConvergenceError solve_risk_sensitive_mdp(
            mdp; mode = :entropic, risk_param = -0.1, tol = 1.0e-12, max_iter = 2, strict = true
        )

        # Compact show
        @test occursin("RiskSensitiveMDPResult", sprint(show, rs_e_hi))
        @test occursin("RiskSensitiveMDPResult", sprint(show, rs_c02))
    end

    # --------------------------------------------------------------------------
    # 3. Guardrailed Ecological MPC with Particle Belief Filter
    # --------------------------------------------------------------------------
    @testset "guardrailed_mpc_action & simulate_guardrailed_mpc" begin
        r, K = 0.55, 100.0
        dyn(x, u) = max(0.0, (x - u) + r * (x - u) * (1.0 - (x - u) / K))
        mpc = EcologicalMPC(;
            dynamics = dyn, stage_reward = (x, u) -> u,
            terminal_value = x -> 1.1 * x, horizon = 4, discount = 0.95,
            control_bounds = (0.0, 45.0), state_floor = nothing,
            feasible_control = (x, u) -> min(u, 0.85 * x)
        )
        # Latent resilience metric: post-harvest escapement (x - u)
        res_fn(x, u) = x - u

        # Particle cloud centred around 65 with uncertainty σ = 8
        rng = Xoshiro(42)
        n_p = 200
        pts = reshape(Float64[max(10.0, 65.0 + 8.0 * randn(rng)) for _ in 1:n_p], 1, n_p)
        ps = ParticleState(pts, fill(1.0 / n_p, n_p), Float64(n_p))

        # Tight guardrail: P(x - u >= 42) >= 0.90 forces lower harvest than unconstrained MPC
        ga = guardrailed_mpc_action(
            mpc, ps; resilience_fn = res_fn, threshold = 42.0, min_prob = 0.9
        )
        ga_pos = guardrailed_mpc_action(mpc, ps, res_fn, 42.0, 0.9)
        @test isapprox(ga.action, ga_pos.action; atol = 1.0e-12)
        @test ga.guardrail_feasible
        @test !ga.fallback_used
        @test ga.coerced_detected
        @test ga.min_satisfaction_prob >= 0.9 - 1.0e-9
        @test ga.action < ga.unconstrained_action
        @test ga.shadow_cost >= 0.0

        # Loose guardrail: unconstrained action already satisfies guardrail -> zero shadow cost
        ga_loose = guardrailed_mpc_action(
            mpc, ps; resilience_fn = res_fn, threshold = 5.0, min_prob = 0.8
        )
        @test ga_loose.guardrail_feasible
        @test !ga_loose.fallback_used
        @test !ga_loose.coerced_detected
        @test isapprox(ga_loose.shadow_cost, 0.0; atol = 1.0e-12)
        @test isapprox(ga_loose.action, ga_loose.unconstrained_action; atol = 1.0e-12)

        # Graceful fallback when depleted stock cannot satisfy guardrail under any harvest u >= 0
        pts_low = reshape(Float64[max(5.0, 22.0 + 4.0 * randn(rng)) for _ in 1:n_p], 1, n_p)
        ps_low = ParticleState(pts_low, fill(1.0 / n_p, n_p), Float64(n_p))
        ga_fb = guardrailed_mpc_action(
            mpc, ps_low; resilience_fn = res_fn, threshold = 45.0, min_prob = 0.9
        )
        @test !ga_fb.guardrail_feasible
        @test ga_fb.fallback_used
        @test ga_fb.coerced_detected
        @test ga_fb.action <= 1.0e-3  # maximum-safety fallback halts harvesting!

        # Closed-loop particle-filtered simulate_guardrailed_mpc vs unconstrained MPC
        pf = ParticleBeliefFilter(
            (x, u, rng_p) -> Float64[max(1.0, dyn(x[1], u) * exp(0.06 * randn(rng_p)))],
            (y, x, u) -> -0.5 * ((log(max(y, 1.0e-6)) - log(max(x[1], 1.0e-6))) / 0.14)^2;
            n_particles = 120
        )
        sim_g = simulate_guardrailed_mpc(
            mpc, 68.0; steps = 10, resilience_fn = res_fn, threshold = 42.0, min_prob = 0.85,
            true_dynamics = (x, u, rng_d) -> max(1.0, dyn(x, u) * exp(0.06 * randn(rng_d))),
            obs_model = (x, rng_o) -> max(1.0, x * exp(0.14 * randn(rng_o))),
            filter = pf,
            prior_sampler = rng_s -> Float64[max(10.0, 68.0 + 6.0 * randn(rng_s))],
            rng = Xoshiro(9)
        )
        @test length(sim_g.states) == 11
        @test length(sim_g.resilience) == 10
        @test 0.0 <= sim_g.guardrail_breach_rate <= 1.0
        @test isapprox(
            sim_g.guardrail_breach_rate + sim_g.guardrail_satisfaction_rate, 1.0;
            atol = 1.0e-12
        )
        @test sim_g.guardrail_breach_rate < sim_g.unconstrained_breach_rate
        @test isapprox(
            sim_g.shadow_cost,
            sim_g.unconstrained_discounted_return - sim_g.discounted_return; atol = 1.0e-12
        )
    end
end
