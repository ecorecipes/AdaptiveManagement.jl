using Test
using Random: Xoshiro
using AdaptiveManagement

@testset "EcologicalPOMDP, scalable solvers, and AdaptiveModelPOMDP" begin
    @testset "POMDP validation and exact belief_update" begin
        states = [:extant, :extinct]
        actions = [:nothing, :manage, :survey]
        obs = [:absent, :present]
        T_u = Rational{BigInt}[9 // 10 0 // 1; 1 // 10 1 // 1]
        T_m = Rational{BigInt}[95 // 100 0 // 1; 5 // 100 1 // 1]
        O_p = Rational{BigInt}[99 // 100 1 // 1; 1 // 100 0 // 1]
        O_s = Rational{BigInt}[2 // 10 1 // 1; 8 // 10 0 // 1]
        R = Rational{BigInt}[100 // 1 0 // 1; 80 // 1 -20 // 1; 90 // 1 -10 // 1]

        pomdp_next = EcologicalPOMDP(
            states, actions, obs, [T_u, T_m, T_u],
            [O_p, O_p, O_s], R; discount = 9 // 10, signal_of = :next
        )
        pomdp_curr = EcologicalPOMDP(
            states, actions, obs, [T_u, T_m, T_u],
            [O_p, O_p, O_s], R; discount = 9 // 10, signal_of = :current
        )
        @test n_states(pomdp_next) == 2
        @test n_observations(pomdp_next) == 2
        @test observation_labels(pomdp_next) == obs

        # Exact rational update on sighting (:present) with signal_of=:next -> certain extant!
        b_next, p_pres = belief_update(
            pomdp_next, Rational{BigInt}[1 // 2, 1 // 2], :survey,
            :present
        )
        @test b_next == Rational{BigInt}[1 // 1, 0 // 1]
        @test p_pres == (9 // 20) * (8 // 10)
        # Exact rational update on sighting with signal_of=:current -> moves one step to [9/10, 1/10]
        b_curr, p_curr = belief_update(
            pomdp_curr, Rational{BigInt}[1 // 2, 1 // 2], :survey,
            :present
        )
        @test b_curr == Rational{BigInt}[9 // 10, 1 // 10]
        @test p_curr == (1 // 2) * (8 // 10)
        # Zero-probability observation returns zero vector and 0 probability
        b_zero, p_zero = belief_update(
            pomdp_next, Rational{BigInt}[0 // 1, 1 // 1], :survey,
            :present
        )
        @test p_zero == 0 // 1 && b_zero == Rational{BigInt}[0 // 1, 0 // 1]

        @test_throws POMDPDomainError EcologicalPOMDP(
            pomdp_next.mdp, obs, [O_p, O_p, O_s];
            signal_of = :invalid
        )
        @test_throws POMDPDomainError belief_update(
            pomdp_next, [0.6, 0.6], :survey,
            :present
        )

        # Deterministic exact finite-horizon open-loop & passive evaluation (including H > 15)
        pomdp_f64 = EcologicalPOMDP(
            states, actions, obs,
            [Float64.(T_u), Float64.(T_m), Float64.(T_u)],
            [Float64.(O_p), Float64.(O_p), Float64.(O_s)],
            Float64.(R); discount = 0.9, signal_of = :next
        )
        d20_a = adaptive_value_decomposition(
            pomdp_f64, [0.5, 0.5]; horizon = 20, rng = Xoshiro(1)
        )
        d20_b = adaptive_value_decomposition(
            pomdp_f64, [0.5, 0.5]; horizon = 20, rng = Xoshiro(999)
        )
        @test d20_a.open_loop_policy.method === :finite_horizon_exact
        @test isapprox(d20_a.fixed_plan, d20_b.fixed_plan; atol = 1.0e-14)
        @test isapprox(d20_a.passive, d20_b.passive; atol = 1.0e-14)
        @test d20_a.fixed_plan <= d20_a.passive + 1.0e-12
        @test d20_a.passive <= d20_a.active + 1.0e-12
        @test d20_a.active <= d20_a.perfect + 1.0e-12

        # Exact multi-state (3-state) finite-horizon open-loop DP matches brute-force enumeration
        T3 = [
            [0.7 0.2 0.0; 0.25 0.6 0.25; 0.05 0.2 0.75],
            [0.3 0.05 0.0; 0.45 0.45 0.15; 0.25 0.5 0.85],
            [0.7 0.2 0.0; 0.25 0.6 0.25; 0.05 0.2 0.75],
        ]
        O3_w = [0.6 0.3 0.1; 0.3 0.4 0.3; 0.1 0.3 0.6]
        O3_s = [0.9 0.08 0.02; 0.08 0.84 0.08; 0.02 0.08 0.9]
        R3 = [0.0 12.0 35.0; -8.0 6.0 28.0; -3.0 9.0 32.0]
        p3 = EcologicalPOMDP(
            [:poor, :fair, :good], [:wait, :restore, :survey],
            [:o1, :o2, :o3], T3, [O3_w, O3_w, O3_s], R3; discount = 0.9
        )
        b3 = [0.5, 0.3, 0.2]
        d3_a = adaptive_value_decomposition(p3, b3; horizon = 5, rng = Xoshiro(1))
        d3_b = adaptive_value_decomposition(p3, b3; horizon = 5, rng = Xoshiro(77))
        @test d3_a.open_loop_policy.method === :finite_horizon_exact
        @test isapprox(d3_a.fixed_plan, d3_b.fixed_plan; atol = 1.0e-14)
        # Brute-force over all 3^5 = 243 open-loop action sequences
        best_ol = -Inf
        for a1 in 1:3, a2 in 1:3, a3 in 1:3, a4 in 1:3, a5 in 1:3
            b = copy(b3)
            val = 0.0
            disc = 1.0
            for a in (a1, a2, a3, a4, a5)
                val += disc * sum(R3[a, s] * b[s] for s in 1:3)
                b = T3[a] * b
                disc *= 0.9
            end
            val > best_ol && (best_ol = val)
        end
        @test isapprox(d3_a.fixed_plan, best_ol; atol = 1.0e-12)
    end

    @testset "3-patch cryptic metapopulation POMDP (8 states): QMDP, FIB, PBVI, Perseus, SARSOP" begin
        # 8 joint occupancy states of 3 patches (core, corridor, satellite)
        bits = [(i >> 2 & 1, i >> 1 & 1, i & 1) for i in 0:7]
        states = [Symbol("p", b[1], b[2], b[3]) for b in bits]
        actions = [:do_nothing, :manage_core, :manage_corridor, :survey_all]
        observations = [Symbol("o", b[1], b[2], b[3]) for b in bits]

        function patch_transition(ext_rates, col_rate)
            T = zeros(Float64, 8, 8)
            for (j, s) in enumerate(bits)
                n_occ = s[1] + s[2] + s[3]
                # Independent patch transitions given current occupancy
                p_next = ntuple(3) do p
                    if s[p] == 1
                        return 1.0 - ext_rates[p]
                    else
                        # Colonisation from occupied neighbours
                        nb = p == 2 ? (s[1] + s[3]) : s[2]
                        return 1.0 - (1.0 - col_rate)^nb
                    end
                end
                for (i, sp) in enumerate(bits)
                    prob = 1.0
                    for p in 1:3
                        prob *= sp[p] == 1 ? p_next[p] : (1.0 - p_next[p])
                    end
                    T[i, j] = prob
                end
            end
            return T
        end

        function patch_obs(det_prob)
            O = zeros(Float64, 8, 8)
            for (j, s) in enumerate(bits), (i, o) in enumerate(bits)
                prob = 1.0
                for p in 1:3
                    if s[p] == 0
                        prob *= o[p] == 0 ? 1.0 : 0.0
                    else
                        prob *= o[p] == 1 ? det_prob : (1.0 - det_prob)
                    end
                end
                O[i, j] = prob
            end
            return O
        end

        T_none = patch_transition((0.18, 0.25, 0.3), 0.2)
        T_core = patch_transition((0.05, 0.25, 0.3), 0.25)
        T_corr = patch_transition((0.18, 0.08, 0.25), 0.35)
        T_surv = T_none
        O_pass = patch_obs(0.15)
        O_surv = patch_obs(0.85)
        patch_vals = [10.0 * (b[1] + b[2] + b[3]) for b in bits]
        R = [patch_vals'; (patch_vals .- 3.5)'; (patch_vals .- 4.0)'; (patch_vals .- 2.0)']

        pomdp = EcologicalPOMDP(
            states, actions, observations,
            [T_none, T_core, T_corr, T_surv],
            [O_pass, O_pass, O_pass, O_surv], R; discount = 0.9,
            baseline = :do_nothing
        )
        b0 = fill(1.0 / 8.0, 8)

        qmdp = solve_qmdp(pomdp; b0)
        fib = solve_fib(pomdp; b0)
        pbvi = solve_pbvi(pomdp; b0, n_beliefs = 60, max_iter = 80, rng = Xoshiro(11))
        pers = solve_perseus(pomdp; b0, n_beliefs = 60, max_iter = 80, rng = Xoshiro(11))
        sars = solve_sarsop(pomdp, b0; tol = 0.25, max_iter = 200, rng = Xoshiro(11))

        @test pbvi.lower_bound <= sars.upper_bound + 1.0e-6
        @test pers.lower_bound <= sars.upper_bound + 1.0e-6
        @test sars.lower_bound <= sars.upper_bound + 1.0e-9
        @test sars.upper_bound <= fib.upper_bound + 1.0e-6
        @test fib.upper_bound <= qmdp.upper_bound + 1.0e-6
        @test alpha_action(sars, b0) in actions

        decomp = adaptive_value_decomposition(pomdp, b0; tol = 0.25, rng = Xoshiro(12))
        @test decomp.fixed_plan <= decomp.passive + 1.0e-6
        @test decomp.passive <= decomp.active + 1.0e-6
        @test decomp.active <= decomp.active_upper + 1.0e-6
        @test decomp.active_upper <= decomp.fib_upper + 1.0e-6
        @test decomp.fib_upper <= decomp.qmdp_upper + 1.0e-6
        @test decomp.qmdp_upper <= decomp.perfect + 1.0e-6

        sim = simulate_pomdp(pomdp, sars, b0; horizon = 15, rng = Xoshiro(99))
        @test length(sim.states) == 16
        @test length(sim.beliefs) == 16
        @test all(b -> isapprox(sum(b), 1.0; atol = 1.0e-9), sim.beliefs)
    end

    @testset "Scalable 50-state ecological POMDP via PBVI" begin
        ns = 50
        states = [Symbol(:n_, i) for i in 1:ns]
        actions = [:conserve, :harvest]
        observations = [:low, :mid, :high]
        # Discretised birth-death chain on 50 abundance levels
        function bd_matrix(p_up, p_down)
            T = zeros(Float64, ns, ns)
            for s in 1:ns
                if s == 1
                    T[1, 1] = 1.0
                elseif s == ns
                    T[ns - 1, ns] = p_down
                    T[ns, ns] = 1.0 - p_down
                else
                    T[s + 1, s] = p_up
                    T[s - 1, s] = p_down
                    T[s, s] = 1.0 - p_up - p_down
                end
            end
            return T
        end
        T_cons = bd_matrix(0.4, 0.2)
        T_harv = bd_matrix(0.2, 0.45)
        O = zeros(Float64, 3, ns)
        for s in 1:ns
            if s <= 15
                O[:, s] = [0.75, 0.2, 0.05]
            elseif s <= 35
                O[:, s] = [0.15, 0.7, 0.15]
            else
                O[:, s] = [0.05, 0.2, 0.75]
            end
        end
        R = [Float64[0.1 * s for s in 1:ns]'; Float64[0.35 * s for s in 1:ns]']
        pomdp50 = EcologicalPOMDP(
            states, actions, observations, [T_cons, T_harv], O, R;
            discount = 0.9
        )
        b0 = fill(1.0 / ns, ns)
        pbvi50 = solve_pbvi(pomdp50; b0, n_beliefs = 30, max_iter = 35, rng = Xoshiro(5))
        fib50 = solve_fib(pomdp50; b0)
        @test size(pbvi50.vectors, 2) == 50
        @test pbvi50.lower_bound <= fib50.upper_bound + 1.0e-6
        @test alpha_action(pbvi50, b0) in actions
    end

    @testset "AdaptiveModelPOMDP (4-model North American Mallard AHM)" begin
        # 6 discrete breeding population bins (millions: 3, 5, 7, 9, 11, 13)
        pops = [3.0, 5.0, 7.0, 9.0, 11.0, 13.0]
        p_labels = [:N3, :N5, :N7, :N9, :N11, :N13]
        packages = [:closed, :restrictive, :moderate, :liberal]
        h_rates = [0.0, 0.06, 0.11, 0.16]

        function build_mallard_mdp(additive::Bool, strong_dd::Bool)
            nx, na = length(pops), length(packages)
            Ts = [zeros(Float64, nx, nx) for _ in 1:na]
            R = zeros(Float64, na, nx)
            for (ai, h) in enumerate(h_rates), (xi, N) in enumerate(pops)
                # Survival under additive vs compensatory mortality
                surv = additive ? 0.78 * (1.0 - h) :
                    0.78 * (h <= 0.14 ? 1.0 : 1.0 - (h - 0.14))
                # Recruitment under strong vs weak density dependence
                rec = strong_dd ? max(0.25, 1.35 * exp(-0.11 * N)) :
                    max(0.25, 0.8 * exp(-0.03 * N))
                mean_next = clamp(N * (surv + 0.55 * rec * (1.0 - 0.5 * h)), 2.0, 14.0)
                # Discretised Gaussian transition over population bins
                σ = 1.0
                probs = [exp(-0.5 * ((pj - mean_next) / σ)^2) for pj in pops]
                Ts[ai][:, xi] = probs ./ sum(probs)
                # USFWS shouldered harvest utility (NAWMP goal = 8.5M)
                shoulder = min(1.0, N / 8.5)
                R[ai, xi] = h * N * shoulder
            end
            return EcologicalMDP(
                p_labels, packages, Ts, R; discount = 0.92,
                baseline = :closed
            )
        end

        models = (;
            AS = build_mallard_mdp(true, true), AW = build_mallard_mdp(true, false),
            CS = build_mallard_mdp(false, true), CW = build_mallard_mdp(false, false),
        )
        am = AdaptiveModelPOMDP(models)
        @test n_states(am) == 24
        @test n_actions(am) == 4

        w0 = fill(0.25, 4)
        b0 = joint_belief(am, :N7, w0)
        @test isapprox(belief_over_models(am, b0), w0; atol = 1.0e-12)
        @test isapprox(belief_over_physical_states(am, b0)[3], 1.0; atol = 1.0e-12)

        ev = evpi_structural_uncertainty(am, :N7, w0)
        @test ev.evpi >= 0.0
        @test ev.perfect_value >= ev.no_learning_value - 1.0e-12

        # AdaptiveManagement-001: verify exact mixture optimum across all 2^3 = 8 stationary
        # policies on random 3-state, 2-action, 2-model MDPs (strictly improving on averaged-MDP policy)
        rng_ev = Xoshiro(2026)
        states3 = [:s1, :s2, :s3]
        acts2 = [:a1, :a2]
        for _ in 1:25
            mdps = map(1:2) do _
                Ts = map(1:2) do _
                    M = rand(rng_ev, 3, 3) .+ 0.05
                    M ./ sum(M; dims = 1)
                end
                R = rand(rng_ev, 2, 3) .* 2.0 .- 0.5
                EcologicalMDP(states3, acts2, Ts, R; discount = 0.9)
            end
            am3 = AdaptiveModelPOMDP((; m1 = mdps[1], m2 = mdps[2]))
            res3 = evpi_structural_uncertainty(am3, :s1, [0.5, 0.5])
            best_bf = -Inf
            for a1 in 1:2, a2 in 1:2, a3 in 1:2
                pol = [a1, a2, a3]
                v1 = evaluate_policy(mdps[1], pol)[1]
                v2 = evaluate_policy(mdps[2], pol)[1]
                best_bf = max(best_bf, 0.5 * (v1 + v2))
            end
            @test res3.no_learning_value ≈ best_bf atol = 1.0e-8
            @test res3.evpi ≈ max(0.0, res3.perfect_value - best_bf) atol = 1.0e-8
        end

        passive_pol = passive_adaptive_policy(am)
        @test passive_pol(b0, 1) in packages
        active_pol = active_adaptive_policy(
            am; b0, solver = :pbvi, n_beliefs = 48, max_iter = 40,
            rng = Xoshiro(7)
        )
        @test alpha_action(active_pol, b0) in packages

        # Simulate ensemble under true model :CS -> mean posterior weight on :CS rises strongly
        cs_weights = Float64[]
        for rep in 1:12
            sim = simulate_pomdp(
                am.pomdp, passive_pol, b0; horizon = 25,
                initial_state = :N7_CS, rng = Xoshiro(100 + rep)
            )
            w_end = belief_over_models(am, sim.beliefs[end])
            @test isapprox(sum(w_end), 1.0; atol = 1.0e-9)
            push!(cs_weights, w_end[3])
        end
        @test sum(cs_weights) / length(cs_weights) > w0[3]
    end
end
