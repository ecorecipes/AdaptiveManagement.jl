using Test
using Random: Xoshiro
using Statistics: mean
using Tables: Tables
using AdaptiveManagement

@testset "EcologicalMPC, ParticleBeliefFilter, HCRs, MSE, and Interfaces" begin
    @testset "ParticleBeliefFilter tracking under lognormal observation noise" begin
        r, K = 0.5, 100.0
        pf = ParticleBeliefFilter(
            (x, u, rng) -> Float64[
                max(
                    1.0,
                    (
                        x[1] - u +
                            r * (x[1] - u) *
                            (1.0 - (x[1] - u) / K)
                    ) *
                        exp(0.05 * randn(rng))
                ),
            ],
            (y, x, u) -> -0.5 *
                (
                (
                    log(max(y, 1.0e-6)) -
                        log(max(x[1], 1.0e-6))
                ) / 0.15
            )^2;
            n_particles = 300
        )
        rng = Xoshiro(101)
        ps = init_particle_filter(pf, r -> Float64[50.0 + 15.0 * randn(r)]; rng)
        @test isapprox(sum(ps.weights), 1.0; atol = 1.0e-12)
        @test ps.ess == 300.0
        # Feed observations centred near 65 -> posterior mean converges toward 65
        for _ in 1:6
            ps = update_particle_filter(pf, ps, 5.0, 65.0; rng)
        end
        m = particle_mean(ps)[1]
        q25 = particle_quantile(ps, 0.25)
        q75 = particle_quantile(ps, 0.75)
        @test 50.0 < m < 80.0
        @test q25 <= m <= q75
    end

    @testset "EcologicalMPC with viability state floor and particle filter" begin
        r, K = 0.55, 100.0
        dyn(x, u) = max(0.0, (x - u) + r * (x - u) * (1.0 - (x - u) / K))
        mpc = EcologicalMPC(;
            dynamics = dyn, stage_reward = (x, u) -> u,
            terminal_value = x -> 1.5 * x, horizon = 6, discount = 0.95,
            control_bounds = (0.0, 45.0), state_floor = 35.0,
            floor_penalty = 5.0e3, action_rate_limit = 15.0,
            feasible_control = (x, u) -> min(u, 0.8 * x)
        )

        # From healthy stock (80), MPC harvests while respecting viability floor >= 35
        act_hi = mpc_action(mpc, 80.0)
        @test act_hi.feasible
        @test act_hi.action > 0.0
        @test minimum(act_hi.predicted_states) >= 35.0 - 1.0e-3

        # From depleted stock (30 < floor 35), MPC halts harvest to rebuild!
        act_lo = mpc_action(mpc, 30.0)
        @test act_lo.action < 1.0

        # Deterministic & particle-filtered closed-loop MPC simulations
        sim_det = simulate_mpc(mpc, 70.0; steps = 12, rng = Xoshiro(1))
        @test length(sim_det.states) == 13
        @test sim_det.floor_violations == 0
        @test sim_det.total_return > 0.0

        pf = ParticleBeliefFilter(
            (x, u, rng) -> Float64[
                max(
                    1.0,
                    dyn(x[1], u) *
                        exp(0.05 * randn(rng))
                ),
            ],
            (y, x, u) -> -0.5 *
                (
                (
                    log(max(y, 1.0e-6)) -
                        log(max(x[1], 1.0e-6))
                ) / 0.15
            )^2;
            n_particles = 150
        )
        sim_pf = simulate_mpc(
            mpc, 70.0; steps = 10,
            true_dynamics = (x, u, rng) -> max(
                1.0,
                dyn(x, u) *
                    exp(0.05 * randn(rng))
            ),
            obs_model = (x, rng) -> max(1.0, x * exp(0.15 * randn(rng))),
            filter = pf,
            prior_sampler = r -> Float64[max(5.0, 70.0 + 8.0 * randn(r))],
            rng = Xoshiro(2)
        )
        @test length(sim_pf.estimates) == 11
        @test sim_pf.total_return > 0.0
    end

    @testset "Harvest Control Rules (HCRs)" begin
        ce = ConstantEscapementHCR(40.0; max_rate = 0.8)
        @test apply_hcr(ce, 30.0) == 0.0
        @test apply_hcr(ce, 60.0) == 20.0
        @test apply_hcr(ce, 250.0) == 200.0 # capped at 0.8 * 250

        cr = ConstantRateHCR(0.25)
        @test apply_hcr(cr, 80.0) == 20.0

        hs = HockeyStickHCR(20.0, 50.0, 0.3; f_min = 0.0)
        @test apply_hcr(hs, 15.0) == 0.0
        @test isapprox(apply_hcr(hs, 35.0), 0.15 * 35.0; atol = 1.0e-12)
        @test isapprox(apply_hcr(hs, 80.0), 0.3 * 80.0; atol = 1.0e-12)

        tt = ThresholdTriggerHCR(50.0, 0.0, 12.0; mode = :harvest)
        @test apply_hcr(tt, 40.0) == 0.0
        @test apply_hcr(tt, 60.0) == 12.0
        tt_r = ThresholdTriggerHCR(50.0, 0.05, 0.25; mode = :rate)
        @test isapprox(apply_hcr(tt_r, 40.0), 2.0; atol = 1.0e-12)
        @test isapprox(apply_hcr(tt_r, 60.0), 15.0; atol = 1.0e-12)
    end

    @testset "Closed-loop MSE, compare_procedures, EcologicalInterfaces, Tables & show" begin
        function schaefer_step(B, harvest, p, rng)
            esc = max(0.0, B - harvest)
            σ = p.sigma_proc
            noise = exp(σ * randn(rng) - 0.5 * σ^2)
            return max(0.0, (esc + p.r * esc * (1.0 - esc / p.K)) * noise)
        end
        om = OperatingModel(;
            name = :schaefer_fishery, step = schaefer_step,
            initial_state = 60.0,
            params = [
                (r = 0.45, K = 100.0, sigma_proc = 0.12),
                (r = 0.6, K = 110.0, sigma_proc = 0.12),
            ],
            model_weights = [0.5, 0.5], b_msy = 50.0, b_lim = 20.0,
            collapse_threshold = 10.0
        )
        obs = ObservationErrorModel(; cv = 0.2, bias = 1.05)
        impl = ImplementationErrorModel(; cv = 0.08, bias = 1.02)

        mpc = EcologicalMPC(;
            dynamics = (x, u) -> max(
                0.0,
                (x - u) +
                    0.5 * (x - u) *
                    (1.0 - (x - u) / 100.0)
            ),
            stage_reward = (x, u) -> u, terminal_value = x -> 1.2 * x,
            horizon = 4, discount = 0.95, control_bounds = (0.0, 35.0),
            state_floor = 25.0, feasible_control = (x, u) -> min(u, 0.7 * x)
        )

        # Tiny 2-state POMDP procedure inside MSE
        p_mdp = EcologicalMDP(
            [:low, :high], [:light, :normal],
            [[0.6 0.2; 0.4 0.8], [0.8 0.4; 0.2 0.6]],
            [2.0 8.0; 4.0 16.0]; discount = 0.9
        )
        p_pomdp = EcologicalPOMDP(p_mdp, [:o_low, :o_high], [0.8 0.2; 0.2 0.8])
        p_pol = solve_pbvi(
            p_pomdp; b0 = [0.5, 0.5], n_beliefs = 12, max_iter = 20,
            rng = Xoshiro(1)
        )
        pomdp_proc = POMDPProcedure(
            p_pomdp, p_pol, [0.5, 0.5],
            y -> y < 45.0 ? :o_low : :o_high,
            (a, y) -> a === :light ? 0.08 * y : 0.22 * y
        )

        procs = [
            :constant_f => ConstantRateHCR(0.24),
            :hockey_stick => HockeyStickHCR(20.0, 50.0, 0.26),
            :escapement => ConstantEscapementHCR(45.0),
            :mpc => MPCProcedure(mpc), :pomdp => pomdp_proc,
        ]
        comp = compare_procedures(
            om, procs; obs_model = obs, impl_model = impl, horizon = 20,
            n_replicates = 24, seed = 77
        )
        @test length(comp.results) == 5
        for r in comp.results
            @test r.mean_yield >= 0.0 && r.yield_se >= 0.0
            @test 0.0 <= r.p_above_bmsy <= 1.0
            @test 0.0 <= r.p_below_blim <= 1.0
            @test 0.0 <= r.collapse_probability <= 1.0
            @test r.aav >= 0.0
        end

        # Orientation-safe MSEResult trajectory accessors
        r_hs = comp.results[2]
        mb = mean_biomass_trajectory(r_hs)
        mc = mean_catch_trajectory(r_hs)
        bq = biomass_quantiles(r_hs, [0.1, 0.5, 0.9])
        @test mb isa Vector{Float64} && length(mb) == r_hs.horizon + 1
        @test mc isa Vector{Float64} && length(mc) == r_hs.horizon
        @test isapprox(mb, vec(mean(r_hs.biomass; dims = 1)); atol = 1.0e-13)
        @test isapprox(mc, vec(mean(r_hs.catches; dims = 1)); atol = 1.0e-13)
        @test isapprox(mean(mc), r_hs.mean_yield; atol = 1.0e-12)
        @test bq isa Matrix{Float64} && size(bq) == (3, r_hs.horizon + 1)
        @test all(bq[1, t] <= bq[2, t] <= bq[3, t] for t in axes(bq, 2))
        @test_throws ArgumentError biomass_quantiles(r_hs, Float64[])
        @test_throws ArgumentError biomass_quantiles(r_hs, [-0.1, 0.5])
        @test_throws ArgumentError biomass_quantiles(r_hs, [0.5, 1.1])

        # EcologicalInterfaces verbs on OperatingModel
        om_p = with_parameters(om, (; r = 0.52))
        @test om_p.params[1].r == 0.52
        mom = apply_action(om, HockeyStickHCR(20.0, 50.0, 0.25))
        traj = simulate(mom; rng = Xoshiro(12))
        o = outcome(mom, traj)
        @test haskey(o, :mean_yield) && haskey(o, :terminal_biomass) && haskey(o, :aav)
        mom_no = apply_action(om, no_intervention)
        @test outcome(mom_no, simulate(mom_no; rng = Xoshiro(12))).total_yield == 0.0
        @test parameter_draws(om).r == [0.45, 0.6]
        @test draw_weights(om) == [0.5, 0.5]

        # Tables.jl & Base.show (plain, markdown, html)
        @test Tables.istable(MSEComparison)
        @test length(collect(Tables.rows(comp))) == 5
        @test length(collect(Tables.rows(comp.results[1]))) == 24
        @test occursin("hockey_stick", sprint(show, MIME("text/plain"), comp))
        @test occursin("| procedure |", sprint(show, MIME("text/markdown"), comp))
        @test occursin("<table>", sprint(show, MIME("text/html"), comp))

        # Latent-resilience guardrail tracking inside closed-loop MSE
        @testset "MSE latent-resilience guardrail tracking & backward compatibility" begin
            # Untracked MSEResult defaults
            @test r_hs.resilience_trajectories === nothing
            @test r_hs.guardrail_satisfaction_prob === nothing
            @test !r_hs.coerced_resilience_flag
            untracked_sum = mse_resilience_summary(r_hs)
            @test !untracked_sum.tracked
            @test untracked_sum.guardrail_satisfaction_prob === nothing
            @test !untracked_sum.coerced_resilience_flag

            # Backward-compatible 22-argument positional MSEResult constructor
            r_legacy = MSEResult(
                r_hs.procedure_name, r_hs.om_name, r_hs.horizon, r_hs.n_replicates,
                r_hs.biomass, r_hs.catches, r_hs.observations,
                r_hs.mean_yield, r_hs.yield_se, r_hs.aav,
                r_hs.p_above_bmsy, r_hs.p_below_blim, r_hs.collapse_probability,
                r_hs.terminal_biomass, r_hs.terminal_biomass_se,
                r_hs.replicate_yields, r_hs.replicate_aavs,
                r_hs.replicate_p_above_bmsy, r_hs.replicate_p_below_blim,
                r_hs.replicate_collapsed, r_hs.replicate_terminal_biomass,
                r_hs.replicate_model_index
            )
            @test r_legacy.resilience_trajectories === nothing
            @test !r_legacy.coerced_resilience_flag

            # 2-arg resilience_fn(state, catch): relative escapement (B - c) / 100
            res_2arg(B, c) = (B - c) / 100.0
            r_base = run_mse(
                om, ConstantRateHCR(0.1); obs_model = obs, impl_model = impl,
                horizon = 15, n_replicates = 20, seed = 17
            )
            r_safe = run_mse(
                om, ConstantRateHCR(0.1); obs_model = obs, impl_model = impl,
                horizon = 15, n_replicates = 20, seed = 17,
                resilience_fn = res_2arg, guardrail_threshold = 0.4,
                guardrail_min_prob = 0.85
            )
            # CRN stream invariance: biomass & catches identical with or without resilience_fn
            @test r_safe.biomass == r_base.biomass
            @test r_safe.catches == r_base.catches
            @test r_safe.resilience_trajectories !== nothing
            @test size(r_safe.resilience_trajectories) == (20, 15)
            @test r_safe.guardrail_satisfaction_prob !== nothing
            @test r_safe.guardrail_satisfaction_prob >= 0.85
            @test !r_safe.coerced_resilience_flag

            # Aggressive harvesting triggers coerced_resilience_flag
            r_aggr = run_mse(
                om, ConstantRateHCR(0.45); obs_model = obs, impl_model = impl,
                horizon = 15, n_replicates = 20, seed = 17,
                resilience_fn = res_2arg, guardrail_threshold = 0.4,
                guardrail_min_prob = 0.85
            )
            @test r_aggr.guardrail_satisfaction_prob < 0.85
            @test r_aggr.coerced_resilience_flag
            s_aggr = mse_resilience_summary(r_aggr)
            @test s_aggr.tracked
            @test s_aggr.coerced_resilience_flag
            @test isapprox(
                s_aggr.guardrail_satisfaction_prob + s_aggr.guardrail_breach_prob, 1.0;
                atol = 1.0e-12
            )
            @test length(s_aggr.mean_resilience_trajectory) == 15
            @test length(s_aggr.step_satisfaction_probs) == 15
            @test length(s_aggr.replicate_satisfaction_probs) == 20

            # 1-arg and 3-arg resilience_fn signatures & compare_procedures forwarding
            r_1arg = run_mse(
                om, ConstantRateHCR(0.1); horizon = 10, n_replicates = 6, seed = 3,
                resilience_fn = B -> B / 100.0, guardrail_threshold = 0.5,
                guardrail_min_prob = 0.8
            )
            @test isapprox(
                r_1arg.resilience_trajectories, r_1arg.biomass[:, 2:end] ./ 100.0;
                atol = 1.0e-12
            )
            r_3arg = run_mse(
                om, ConstantRateHCR(0.1); horizon = 10, n_replicates = 6, seed = 3,
                resilience_fn = (B, c, p) -> (B - c) / p.K, guardrail_threshold = 0.4,
                guardrail_min_prob = 0.8
            )
            @test size(r_3arg.resilience_trajectories) == (6, 10)
            @test all(isfinite, r_3arg.resilience_trajectories)

            comp_res = compare_procedures(
                om, [:safe => ConstantRateHCR(0.1), :aggr => ConstantRateHCR(0.45)];
                horizon = 15, n_replicates = 12, seed = 17,
                resilience_fn = res_2arg, guardrail_threshold = 0.4,
                guardrail_min_prob = 0.85
            )
            @test !comp_res.results[1].coerced_resilience_flag
            @test comp_res.results[2].coerced_resilience_flag
            @test_throws ArgumentError run_mse(
                om, ConstantRateHCR(0.1); horizon = 5, n_replicates = 2,
                guardrail_min_prob = 1.5
            )
        end
    end
end
