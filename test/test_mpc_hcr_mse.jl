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

    @testset "ParticleBeliefFilter evidence handling, exact HMM loglik, pre-resampling RB, and RNG hygiene" begin
        # 1. Impossible evidence throws POMDPDomainError; NaN/+Inf throw POMDPDomainError;
        #    individual -Inf particles get exact 0.0 weight and are excluded from quantiles.
        pf_imp = ParticleBeliefFilter(
            (x, u, rng) -> x,
            (y, x, u) -> x[1] == y ? 0.0 : -Inf;
            n_particles = 20, ess_threshold = 0.0
        )
        ps_init = init_particle_filter(
            pf_imp,
            r -> Float64[rand(r) < 0.5 ? 0.0 : 1.0];
            rng = Xoshiro(31)
        )
        # All particles impossible (y = 99 matches neither 0.0 nor 1.0)
        @test_throws POMDPDomainError update_particle_filter(
            pf_imp, ps_init, 0.0, 99.0; rng = Xoshiro(32)
        )
        # Partial impossible particles: x == 0.0 gets exact weight 0.0, x == 1.0 gets uniform weight
        ps_part = update_particle_filter(pf_imp, ps_init, 0.0, 1.0; rng = Xoshiro(33))
        for i in 1:(pf_imp.n_particles)
            if ps_part.particles[1, i] == 0.0
                @test ps_part.weights[i] == 0.0
            else
                @test ps_part.weights[i] > 0.0
            end
        end
        @test isapprox(particle_mean(ps_part)[1], 1.0; atol = 1.0e-14)
        @test particle_quantile(ps_part, 0.0) == 1.0
        @test particle_quantile(ps_part, 1.0) == 1.0

        pf_nan = ParticleBeliefFilter((x, u, rng) -> x, (y, x, u) -> NaN; n_particles = 10)
        ps_n0 = init_particle_filter(pf_nan, _ -> Float64[1.0]; rng = Xoshiro(1))
        @test_throws POMDPDomainError update_particle_filter(pf_nan, ps_n0, 0.0, 0.0)

        pf_pinf = ParticleBeliefFilter((x, u, rng) -> x, (y, x, u) -> Inf; n_particles = 10)
        ps_p0 = init_particle_filter(pf_pinf, _ -> Float64[1.0]; rng = Xoshiro(1))
        @test_throws POMDPDomainError update_particle_filter(pf_pinf, ps_p0, 0.0, 0.0)

        # 2. Exact SMC marginal log-likelihood vs exact 2-state HMM forward filter
        T_hmm = [0.85 0.25; 0.15 0.75] # column-stochastic: T[s', s]
        O_hmm = [0.9 0.2; 0.1 0.8]     # O[y, s']
        b0_hmm = [0.6, 0.4]
        ys_hmm = [1, 2, 1, 1, 2, 2]

        # Exact HMM forward log-likelihood increments & cumulative log-likelihood
        b_ex = copy(b0_hmm)
        exact_inc = Float64[]
        exact_means = Float64[]
        for y in ys_hmm
            b_pred = T_hmm * b_ex
            unnorm = O_hmm[y, :] .* b_pred
            z_t = sum(unnorm)
            push!(exact_inc, log(z_t))
            b_ex = unnorm ./ z_t
            push!(exact_means, b_ex[1] * 1.0 + b_ex[2] * 2.0)
        end
        exact_ll = sum(exact_inc)
        exact_Z = exp(exact_ll)

        trans_hmm = (x, u, r) -> begin
            s = x[1] < 1.5 ? 1 : 2
            p1 = T_hmm[1, s]
            Float64[rand(r) < p1 ? 1.0 : 2.0]
        end
        obs_hmm = (y, x, u) -> begin
            s = x[1] < 1.5 ? 1 : 2
            log(O_hmm[y, s])
        end
        prior_hmm = r -> Float64[rand(r) < b0_hmm[1] ? 1.0 : 2.0]

        # 2a. Exact 1e-14 machine-precision verification of non-resampling log-likelihood
        #     recursion (static 2-state HMM with exact 50/50 initial particle support)
        pf_static = ParticleBeliefFilter(
            (x, u, r) -> x, obs_hmm; n_particles = 20, ess_threshold = 0.0
        )
        P_static = reshape(Float64[i <= 10 ? 1.0 : 2.0 for i in 1:20], 1, 20)
        ps_st = ParticleState(P_static, fill(0.05, 20), 20.0)
        b_st = [0.5, 0.5]
        ll_st_exact = 0.0
        for y in ys_hmm
            unnorm = O_hmm[y, :] .* b_st
            z_t = sum(unnorm)
            ll_inc_ex = log(z_t)
            ll_st_exact += ll_inc_ex
            b_st = unnorm ./ z_t
            ps_st = update_particle_filter(pf_static, ps_st, 0.0, y; rng = Xoshiro(1))
            @test !ps_st.resampled
            @test isapprox(ps_st.loglik_increment, ll_inc_ex; atol = 1.0e-13)
            @test isapprox(particle_loglikelihood(ps_st), ll_st_exact; atol = 1.0e-13)
            @test isapprox(particle_mean(ps_st)[1], b_st[1] * 1.0 + b_st[2] * 2.0; atol = 1.0e-13)
        end

        # 2b. Full stochastic 2-state HMM with systematic resampling (ess_threshold = 0.5)
        pf_hmm = ParticleBeliefFilter(
            trans_hmm, obs_hmm; n_particles = 10_000, ess_threshold = 0.5
        )
        rng_hmm = Xoshiro(707)
        ps = init_particle_filter(pf_hmm, prior_hmm; rng = rng_hmm)
        @test particle_loglikelihood(ps) == 0.0
        @test ps.loglik_increment == 0.0
        inc_sum = 0.0
        for (t, y) in enumerate(ys_hmm)
            ps = update_particle_filter(pf_hmm, ps, 0.0, y; rng = rng_hmm)
            inc_sum += ps.loglik_increment
            @test abs(ps.loglik_increment - exact_inc[t]) < 0.025
            @test abs(particle_mean(ps)[1] - exact_means[t]) < 0.025
        end
        @test isapprox(particle_loglikelihood(ps), inc_sum; atol = 1.0e-13)
        @test isapprox(ps.loglik, exact_ll; atol = 0.035)

        # Unbiasedness of SMC marginal likelihood Z_hat = exp(loglik) for both resampling and SIS
        for thr in (0.5, 0.0)
            n_reps = 150
            z_hats = Vector{Float64}(undef, n_reps)
            pf_unb = ParticleBeliefFilter(
                trans_hmm, obs_hmm; n_particles = 150, ess_threshold = thr
            )
            for rep in 1:n_reps
                rr = Xoshiro(9000 + rep)
                ps_u = init_particle_filter(pf_unb, prior_hmm; rng = rr)
                for y in ys_hmm
                    ps_u = update_particle_filter(pf_unb, ps_u, 0.0, y; rng = rr)
                end
                z_hats[rep] = exp(particle_loglikelihood(ps_u))
            end
            z_se = sqrt(sum(abs2, z_hats .- mean(z_hats)) / (n_reps * (n_reps - 1)))
            @test abs(mean(z_hats) - exact_Z) < 4.0 * z_se
        end

        # 3. Pre-resampling Rao-Blackwellised summary strictly reduces variance over resampled mean
        pf_rb = ParticleBeliefFilter(
            (x, u, r) -> Float64[x[1] + randn(r)],
            (y, x, u) -> -0.5 * ((y - x[1]) / 0.6)^2;
            n_particles = 30, ess_threshold = 1.0
        )
        n_trials = 400
        pre_means = Vector{Float64}(undef, n_trials)
        post_means = Vector{Float64}(undef, n_trials)
        for rep in 1:n_trials
            rr = Xoshiro(5000 + rep)
            ps0 = init_particle_filter(pf_rb, r -> Float64[randn(r)]; rng = rr)
            ps1 = update_particle_filter(pf_rb, ps0, 0.0, 1.5; rng = rr)
            @test ps1.resampled
            @test ps1.pre_resample_ess < 30.0
            @test ps1.ess == 30.0
            @test isapprox(
                particle_mean(ps1), ps1.pre_resample_particles * ps1.pre_resample_weights;
                atol = 1.0e-14
            )
            pre_means[rep] = particle_mean(ps1)[1]
            post_means[rep] = (ps1.particles * ps1.weights)[1]
        end
        var_pre = sum(abs2, pre_means .- mean(pre_means)) / (n_trials - 1)
        var_post = sum(abs2, post_means .- mean(post_means)) / (n_trials - 1)
        @test var_pre < var_post

        # 4. RNG stream hygiene: omitted `rng` advances internal `pf.rng` rather than repeating
        #    identical draws across sequential calls, while remaining reproducible per filter.
        pf_rng1 = ParticleBeliefFilter(
            (x, u, r) -> Float64[randn(r)],
            (y, x, u) -> -0.5 * (x[1] - y)^2;
            n_particles = 25, ess_threshold = 0.0, rng = Xoshiro(77)
        )
        s0_a = init_particle_filter(pf_rng1, r -> Float64[randn(r)])
        s1_a = update_particle_filter(pf_rng1, s0_a, 0.0, 0.0)
        s2_a = update_particle_filter(pf_rng1, s1_a, 0.0, 0.0)
        @test s1_a.particles != s2_a.particles

        pf_rng2 = ParticleBeliefFilter(
            (x, u, r) -> Float64[randn(r)],
            (y, x, u) -> -0.5 * (x[1] - y)^2;
            n_particles = 25, ess_threshold = 0.0, rng = Xoshiro(77)
        )
        s0_b = init_particle_filter(pf_rng2, r -> Float64[randn(r)])
        s1_b = update_particle_filter(pf_rng2, s0_b, 0.0, 0.0)
        s2_b = update_particle_filter(pf_rng2, s1_b, 0.0, 0.0)
        @test s1_a.particles == s1_b.particles
        @test s2_a.particles == s2_b.particles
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
