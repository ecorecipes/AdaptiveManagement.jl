using Test
using Random: Xoshiro
using LinearAlgebra: norm
using Distributions: Uniform
using HiGHS: HiGHS
using FiniteKernels: FiniteAxis, FiniteKernel, FiniteSpace, invert_kernel, kernel_matrix,
                     state
using DecisionAnalysis: DecisionProblem, Experiment, PayoffTable, adaptive_management
using AdaptiveManagement

@testset "Algebraic Laws and Published Study Replications" begin
    @testset "Bellman operator contraction, monotonicity, and constant-shift invariance" begin
        rng = Xoshiro(2026)
        ns, na = 6, 3
        Ts = Vector{Matrix{Float64}}(undef, na)
        for a in 1:na
            M = rand(rng, ns, ns) .+ 0.05
            for j in 1:ns
                M[:, j] ./= sum(view(M, :, j))
            end
            Ts[a] = M
        end
        R = 20.0 .* randn(rng, na, ns)
        γ = 0.85
        mdp = EcologicalMDP([Symbol(:s, i) for i in 1:ns], [Symbol(:a, i) for i in 1:na],
                            Ts, R; discount=γ)

        for _ in 1:20
            V1 = 10.0 .* randn(rng, ns)
            V2 = 10.0 .* randn(rng, ns)
            TV1 = bellman_backup(mdp, V1).values
            TV2 = bellman_backup(mdp, V2).values
            # Contraction: ‖T V1 - T V2‖_∞ ≤ γ ‖V1 - V2‖_∞
            @test maximum(abs, TV1 .- TV2) <= γ * maximum(abs, V1 .- V2) + 1e-12

            # Monotonicity: V_lo ≤ V_hi => T V_lo ≤ T V_hi
            V_lo = min.(V1, V2)
            V_hi = max.(V1, V2)
            @test all(bellman_backup(mdp, V_lo).values .<=
                      bellman_backup(mdp, V_hi).values .+ 1e-12)

            # Constant-shift invariance: T(V + c 1) = T V + γ c 1
            c = 7.25
            @test isapprox(bellman_backup(mdp, V1 .+ c).values, TV1 .+ γ * c; atol=1e-11)
        end
    end

    @testset "Full POMDP value ordering chain" begin
        # 3-state conservation monitoring POMDP
        T_wait = [0.80 0.25 0.05; 0.15 0.55 0.25; 0.05 0.20 0.70]
        T_act = [0.30 0.05 0.00; 0.45 0.40 0.10; 0.25 0.55 0.90]
        O_wait = [0.60 0.30 0.10; 0.30 0.40 0.30; 0.10 0.30 0.60]
        O_surv = [0.92 0.06 0.02; 0.06 0.88 0.06; 0.02 0.06 0.92]
        R = [0.0 15.0 40.0; -10.0 5.0 30.0; -4.0 11.0 36.0]
        pomdp = EcologicalPOMDP([:poor, :fair, :good], [:wait, :restore, :survey],
                                [:obs_poor, :obs_fair, :obs_good], [T_wait, T_act, T_wait],
                                [O_wait, O_wait, O_surv], R; discount=0.9)
        b0 = [0.5, 0.3, 0.2]
        d = adaptive_value_decomposition(pomdp, b0; tol=1e-2, rng=Xoshiro(17))
        @test d.fixed_plan <= d.passive + 1e-6
        @test d.passive <= d.active + 1e-6
        @test d.active <= d.active_upper + 1e-6
        @test d.active_upper <= d.fib_upper + 1e-6
        @test d.fib_upper <= d.qmdp_upper + 1e-6
        @test d.qmdp_upper <= d.perfect + 1e-6
    end

    @testset "Bayesian belief-update coherence with FiniteKernels.invert_kernel" begin
        X = FiniteSpace(FiniteAxis(:state, [:s1, :s2, :s3]))
        Y = FiniteSpace(FiniteAxis(:obs, [:y1, :y2]))
        T_mat = Rational{BigInt}[1//2 1//4 0//1; 1//2 1//2 1//3; 0//1 1//4 2//3]
        O_mat = Rational{BigInt}[3//4 1//2 1//5; 1//4 1//2 4//5]
        b_vec = Rational{BigInt}[1//6, 1//3, 1//2]
        kT = FiniteKernel(X, X, T_mat)
        kO = FiniteKernel(X, Y, O_mat)
        k_prior = state(X, b_vec)

        for sig in (:next, :current)
            pomdp = EcologicalPOMDP([:s1, :s2, :s3], [:a], [:y1, :y2], [T_mat], [O_mat],
                                    Rational{BigInt}[1 2 3]; discount=9//10, signal_of=sig)
            for oi in 1:2
                b_am, p_am = belief_update(pomdp, b_vec, :a, oi)
                k_fk, p_fk = belief_update(pomdp, k_prior, :a, oi)
                @test p_am == p_fk
                @test b_am == vec(kernel_matrix(k_fk))
            end
        end
    end

    @testset "Chadès et al. (2008, PNAS) Sumatran tiger exact parity with DecisionAnalysis" begin
        V, C_m, C_s = 175_133.0, 18_784.0, 10_840.0
        q_u, q_m = 0.1, 0.05816
        d_p, d_s = 0.01, 0.78193
        actions = [:nothing, :manage, :survey]
        states = [:extant, :extinct]
        obs = [:absent, :present]
        dies(q) = [1.0 - q 0.0; q 1.0]
        looks(d) = [1.0 - d 1.0; d 0.0]
        R = [V 0.0; V - C_m -C_m; V - C_s -C_s]

        pomdp_100 = EcologicalPOMDP(states, actions, obs,
                                    [dies(q_u), dies(q_m), dies(q_u)],
                                    [looks(d_p), looks(d_p), looks(d_s)], R; discount=1.0,
                                    horizon=100, baseline=:nothing, signal_of=:next)
        pol_100 = solve_pbvi(pomdp_100; b0=[1.0, 0.0], horizon=100, exact_2d=true)

        function unobserved_schedule(pomdp, pol, years)
            b = [1.0, 0.0]
            path = Symbol[]
            for n in years:-1:1
                a = alpha_action(pol, b; remaining=n)
                push!(path, a)
                b, _ = belief_update(pomdp, b, a, :absent)
            end
            return path
        end

        # Exact published schedule at H=100 (and H=60): 12 years managing, 3 years surveying!
        path_100 = unobserved_schedule(pomdp_100, pol_100, 100)
        @test count(==(:manage), path_100) == 12
        @test count(==(:survey), path_100) == 3
        @test path_100 == vcat(fill(:manage, 12), fill(:survey, 3), fill(:nothing, 85))

        path_60 = unobserved_schedule(pomdp_100, pol_100, 60)
        @test count(==(:manage), path_60) == 12
        @test count(==(:survey), path_60) == 3

        # Exact 30-year schedule: 11 years managing, 2 years surveying (matches DecisionAnalysis!)
        path_30 = unobserved_schedule(pomdp_100, pol_100, 30)
        @test count(==(:manage), path_30) == 11
        @test count(==(:survey), path_30) == 2

        # Exact value parity against DecisionAnalysis.adaptive_management at H=30 and H=100!
        bundle = to_decision_analysis(pomdp_100, [1.0, 0.0])
        da_30 = adaptive_management(bundle.problem, bundle.experiments;
                                    transitions=bundle.transitions, signal_of=:next,
                                    horizon=30, method=:vectors, passive=false, depth=0)
        da_100 = adaptive_management(bundle.problem, bundle.experiments;
                                     transitions=bundle.transitions, signal_of=:next,
                                     horizon=100, method=:vectors, passive=false, depth=0)
        @test isapprox(alpha_value(pol_100, [1.0, 0.0]; remaining=30), da_30.active;
                       rtol=1e-10)
        @test isapprox(alpha_value(pol_100, [1.0, 0.0]; remaining=100), da_100.active;
                       rtol=1e-10)

        # Perfect detection (Fig. S2): survey exactly 1 year before surrendering!
        pomdp_perf = EcologicalPOMDP(states, actions, obs,
                                     [dies(q_u), dies(q_m), dies(q_u)],
                                     [looks(d_p), looks(d_p), looks(1.0)], R; discount=1.0,
                                     horizon=100, baseline=:nothing, signal_of=:next)
        pol_perf = solve_pbvi(pomdp_perf; b0=[1.0, 0.0], horizon=100, exact_2d=true)
        path_perf = unobserved_schedule(pomdp_perf, pol_perf, 100)
        @test count(==(:survey), path_perf) == 1

        # Discounted infinite-horizon Chadès 2008 via SARSOP: tight certified Bellman gap < 1e-2!
        pomdp_disc = EcologicalPOMDP(states, actions, obs,
                                     [dies(q_u), dies(q_m), dies(q_u)],
                                     [looks(d_p), looks(d_p), looks(d_s)], R; discount=0.95,
                                     baseline=:nothing, signal_of=:next)
        sars_tiger = solve_sarsop(pomdp_disc, [1.0, 0.0]; tol=1e-2, max_iter=300,
                                  rng=Xoshiro(1))
        @test sars_tiger.bellman_gap < 1e-2
        @test sars_tiger.converged
    end

    @testset "Reed (1979) analytical escapement parity & CMDP constraint law" begin
        a, b, γ = 2.8, 0.018, 0.94
        f(S) = a * S / (1.0 + b * S)
        df(S) = a / (1.0 + b * S)^2
        S_star = reed_optimal_escapement(f, df, γ)
        sdp = ContinuousSDP(; state_bounds=(0.0, 120.0), action_feasible=x -> (0.0, x),
                            transition=(x, h, z) -> clamp(z * f(max(0.0, x - h)), 0.0,
                                                          120.0),
                            reward=(x, h) -> h, noise_dist=Uniform(0.8, 1.2), discount=γ)
        res = solve_continuous_sdp(sdp; n_grid=81, n_quad=9, interpolation=:linear,
                                   tol=1e-6)
        ev = evaluate_continuous_policy(res, 75.0; greedy=true)
        @test isapprox(75.0 - ev.action, S_star; atol=0.35)

        # CMDP constraint satisfaction and exact occupation-measure flow balance
        mdp = EcologicalMDP([:s1, :s2], [:cheap, :costly],
                            [[0.8 0.3; 0.2 0.7], [0.2 0.1; 0.8 0.9]],
                            [1.0 10.0; 1.0 10.0]; discount=0.9)
        C = [0.0 0.0; 5.0 5.0]
        μ0 = [0.6, 0.4]
        cmdp = ConstrainedMDP(mdp, μ0, [C], [20.0])
        sol = solve_cmdp(cmdp; optimizer=HiGHS.Optimizer)
        @test sol.constraint_values[1] <= 20.0 + 1e-7
        # Flow conservation: ∑_a x[a, s'] - γ ∑_{a,s} T[a][s', s] x[a, s] == μ0[s']
        X = sol.occupation_measure
        for s2 in 1:2
            lhs = sum(X[a, s2] for a in 1:2) -
                  0.9 * sum(mdp.transitions[a][s2, s] * X[a, s] for a in 1:2, s in 1:2)
            @test isapprox(lhs, μ0[s2]; atol=1e-8)
        end
    end
end
