using Test
using Random: Xoshiro
using LinearAlgebra: norm
using HiGHS: HiGHS
using JuMP: JuMP
using AdaptiveManagement

@testset "EcologicalMDP and ConstrainedMDP" begin
    @testset "domain validation and exceptions" begin
        @test_throws MDPDomainError EcologicalMDP(Symbol[], [:a], [ones(1, 1)], ones(1, 1))
        @test_throws MDPDomainError EcologicalMDP(
            [:s1, :s1], [:a], [ones(2, 2)],
            ones(1, 2)
        )
        @test_throws MDPDomainError EcologicalMDP(
            [:s1, :s2], [:a], [[0.5 0.5; 0.3 0.5]],
            ones(1, 2)
        )
        @test_throws MDPDomainError EcologicalMDP(
            [:s1, :s2], [:a], [[1.0 0.0; 0.0 1.0]],
            [1.0 NaN]
        )
        @test_throws MDPDomainError EcologicalMDP(
            [:s1, :s2], [:a], [[1.0 0.0; 0.0 1.0]],
            [1.0 0.0]; discount = 1.2
        )
        @test_throws MDPDomainError EcologicalMDP(
            [:s1, :s2], [:a], [[1.0 0.0; 0.0 1.0]],
            [1.0 0.0]; baseline = :missing
        )
        # Error formatting
        e1 = MDPDomainError("bad")
        @test occursin("MDPDomainError", sprint(showerror, e1))
        e2 = POMDPDomainError("bad obs")
        @test occursin("POMDPDomainError", sprint(showerror, e2))
        e3 = ConvergenceError(:vi, 10, 0.1, 1.0e-6, "slow")
        @test occursin("ConvergenceError", sprint(showerror, e3))
        e4 = MissingAdaptiveExtensionError(:foo, :Bar)
        @test occursin("Bar", sprint(showerror, e4))
    end

    @testset "Marescot et al. (2013)-style conservation MDP" begin
        states = [:extinct, :low, :medium, :high]
        actions = [:do_nothing, :restore, :intensive]
        # Column-stochastic transitions T[next, current]
        T_none = [
            1.0 0.35 0.05 0.0;
            0.0 0.55 0.35 0.1;
            0.0 0.1 0.5 0.35;
            0.0 0.0 0.1 0.55
        ]
        T_rest = [
            1.0 0.12 0.01 0.0;
            0.0 0.43 0.14 0.03;
            0.0 0.35 0.55 0.22;
            0.0 0.1 0.3 0.75
        ]
        T_int = [
            1.0 0.04 0.0 0.0;
            0.0 0.26 0.05 0.01;
            0.0 0.45 0.4 0.14;
            0.0 0.25 0.55 0.85
        ]
        R = [
            0.0 20.0 60.0 100.0;
            -12.0 8.0 48.0 88.0;
            -30.0 -10.0 30.0 70.0
        ]
        mdp = EcologicalMDP(
            states, actions,
            (; do_nothing = T_none, restore = T_rest, intensive = T_int), R;
            discount = 0.95, baseline = :do_nothing
        )
        @test n_states(mdp) == 4
        @test n_actions(mdp) == 3
        @test state_labels(mdp) == states
        @test action_labels(mdp) == actions
        @test transition_matrix(mdp, :restore) == T_rest

        vi = value_iteration(mdp; tol = 1.0e-11)
        pi_sol = policy_iteration(mdp)
        @test vi.converged && pi_sol.converged
        @test policy_actions(vi) == policy_actions(pi_sol)
        @test vi.policy_actions == policy_actions(vi)
        @test pi_sol.policy_actions == policy_actions(pi_sol)
        @test :policy_actions in propertynames(vi)
        @test :policy in propertynames(vi)
        @test isapprox(vi.values, pi_sol.values; atol = 1.0e-9)
        @test policy_action(pi_sol, :extinct) === :do_nothing
        @test policy_action(pi_sol, :low) in (:restore, :intensive)

        # Evaluate policy matches solved values exactly
        @test isapprox(evaluate_policy(mdp, pi_sol), pi_sol.values; atol = 1.0e-10)
        @test isapprox(
            evaluate_policy(mdp, policy_actions(pi_sol)), pi_sol.values;
            atol = 1.0e-10
        )

        # Stationary distribution: extinct is absorbing under any policy with extinction > 0
        stat = stationary_policy_distribution(mdp, pi_sol)
        @test isapprox(sum(stat), 1.0; atol = 1.0e-10)
        @test all(>=(-1.0e-12), stat)
        P_pi = policy_transition_matrix(mdp, pi_sol)
        @test norm(P_pi * stat - stat, 1) < 1.0e-8

        # Expected hitting time to extinction is finite from extant states and larger under
        # optimal management than under doing nothing!
        ht_opt = expected_hitting_time(mdp, pi_sol, :extinct)
        ht_none = expected_hitting_time(mdp, fill(:do_nothing, 4), :extinct)
        @test ht_opt[1] == 0.0
        @test all(isfinite, ht_opt)
        @test all(ht_opt[2:4] .> ht_none[2:4])

        # Finite-horizon MDP converges to infinite-horizon as H grows
        fh_short = finite_horizon_mdp(mdp; horizon = 5)
        fh_long = finite_horizon_mdp(mdp; horizon = 300)
        @test policy_actions(fh_long, 1) == policy_actions(pi_sol)
        @test isapprox(fh_long.values[1, :], pi_sol.values; atol = 1.0e-3)
        @test all(fh_short.values[1, :] .<= pi_sol.values .+ 1.0e-9)

        # Simulation reproducibility with seeded Xoshiro
        sim1 = simulate_mdp(mdp, pi_sol, :medium; horizon = 25, rng = Xoshiro(42))
        sim2 = simulate_mdp(mdp, pi_sol, :medium; horizon = 25, rng = Xoshiro(42))
        @test sim1.states == sim2.states
        @test sim1.actions == sim2.actions
        @test sim1.discounted_return == sim2.discounted_return

        # Strict convergence error when max_iter is tiny
        @test_throws ConvergenceError value_iteration(
            mdp; tol = 1.0e-12, max_iter = 2,
            strict = true
        )
    end

    @testset "Exact Rational policy_iteration and finite_horizon_mdp" begin
        T1 = Rational{BigInt}[1 // 1 1 // 2; 0 // 1 1 // 2]
        T2 = Rational{BigInt}[3 // 4 1 // 4; 1 // 4 3 // 4]
        R = Rational{BigInt}[0 // 1 10 // 1; -2 // 1 8 // 1]
        mdp_r = EcologicalMDP([:low, :high], [:wait, :boost], [T1, T2], R; discount = 1 // 2)
        pi_r = policy_iteration(mdp_r)
        @test eltype(pi_r.values) == Rational{BigInt}
        @test pi_r.converged
        fh_r = finite_horizon_mdp(mdp_r; horizon = 4)
        @test eltype(fh_r.values) == Rational{BigInt}
    end

    @testset "ConstrainedMDP (Altman 1999) via JuMP + HiGHS" begin
        states = [:degraded, :recovering, :healthy]
        actions = [:do_nothing, :moderate, :intensive]
        T_none = [0.85 0.3 0.1; 0.15 0.55 0.3; 0.0 0.15 0.6]
        T_mod = [0.4 0.1 0.02; 0.45 0.55 0.18; 0.15 0.35 0.8]
        T_int = [0.1 0.02 0.0; 0.35 0.28 0.08; 0.55 0.7 0.92]
        R = [5.0 30.0 80.0; 5.0 30.0 80.0; 5.0 30.0 80.0] # Ecological habitat score
        C_budget = [0.0 0.0 0.0; 10.0 10.0 10.0; 30.0 30.0 30.0] # Management expenditure
        C_degraded = [1.0 0.0 0.0; 1.0 0.0 0.0; 1.0 0.0 0.0] # Time spent degraded

        mdp = EcologicalMDP(states, actions, [T_none, T_mod, T_int], R; discount = 0.9)
        μ0 = [0.5, 0.3, 0.2]

        # Tight budget forces trade-off (may randomize!)
        cmdp = ConstrainedMDP(
            mdp, μ0, [C_budget, C_degraded], [120.0, 3.5];
            constraint_names = [:budget, :degraded_time]
        )
        prog = cmdp_program(cmdp)
        @test JuMP.num_variables(prog.model) == 9
        @test length(prog.flow_constraints) == 3
        @test length(prog.budget_constraints) == 2

        res = solve_cmdp(cmdp; optimizer = HiGHS.Optimizer)
        @test res.feasible && res.status === :optimal
        @test res.constraint_values[1] <= 120.0 + 1.0e-6
        @test res.constraint_values[2] <= 3.5 + 1.0e-6
        # Verify extracted policy achieves exact LP objective
        @test isapprox(sum(μ0 .* res.policy.values), res.objective; atol = 1.0e-6)
        # Unconstrained optimal value dominates constrained value
        unconstrained = value_iteration(mdp; tol = 1.0e-11)
        @test sum(μ0 .* unconstrained.values) >= res.objective - 1.0e-6
        # Infeasible budget throws MDPDomainError when check_feasible=true
        cmdp_infeas = ConstrainedMDP(mdp, μ0, [C_budget, C_degraded], [0.0, 0.1])
        @test_throws MDPDomainError solve_cmdp(cmdp_infeas; optimizer = HiGHS.Optimizer)
        res_infeas = solve_cmdp(
            cmdp_infeas; optimizer = HiGHS.Optimizer,
            check_feasible = false
        )
        @test !res_infeas.feasible
    end
end
