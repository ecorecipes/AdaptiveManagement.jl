using Test
using Distributions: LogNormal
using AdaptiveManagement

@testset "Conservation Real Options & Optimal Stopping" begin
    @testset "Discrete Markov optimal stopping" begin
        states = [:low, :mid, :high]
        T = [0.7 0.2 0.05; 0.25 0.6 0.25; 0.05 0.2 0.7]
        stop_payoff = [-5.0, 8.0, 30.0]
        cont_payoff = [0.0, 0.0, 0.0]
        prob = OptimalStoppingProblem(states, T, stop_payoff, cont_payoff; discount=0.9,
                                      state_values=[10.0, 20.0, 30.0])
        res = solve_optimal_stopping(prob)
        @test res.converged
        @test all(res.values .>= res.stop_values .- 1e-12)
        @test all(res.option_values .>= 0.0)
        # In :low, immediate NPV is -5 so waiting is strictly better with positive option value!
        ov_low = option_value_of_waiting(res, :low)
        @test ov_low.action === :wait
        @test ov_low.option_value > 0.0
        @test isapprox(ov_low.total_value, ov_low.immediate_npv + ov_low.option_value;
                       atol=1e-12)
        # In :high, stopping immediately is optimal (option value == 0)
        ov_high = option_value_of_waiting(res, :high)
        @test ov_high.action === :act_now
        @test isapprox(ov_high.option_value, 0.0; atol=1e-10)
    end

    @testset "Binomial lattice: option value of waiting rises with volatility" begin
        # Reserve acquisition: benefit X minus irreversible cost K = 100
        K = 100.0
        low_vol = geometric_binomial_stopping(; x0=105.0, drift=0.0, volatility=0.10,
                                              horizon=25, stop_payoff=x -> x - K,
                                              discount=0.95)
        high_vol = geometric_binomial_stopping(; x0=105.0, drift=0.0, volatility=0.30,
                                               horizon=25, stop_payoff=x -> x - K,
                                               discount=0.95)
        @test low_vol.immediate_npv == 5.0
        @test high_vol.immediate_npv == 5.0
        @test high_vol.option_value > low_vol.option_value
        @test high_vol.action === :wait
        @test isapprox(high_vol.total_value, high_vol.immediate_npv + high_vol.option_value;
                       atol=1e-12)
    end

    @testset "Continuous-state optimal stopping" begin
        σ = 0.20
        prob = OptimalStoppingProblem(; state_bounds=(20.0, 200.0),
                                      transition=(x, z) -> x * z,
                                      noise_dist=LogNormal(-0.5 * σ^2, σ),
                                      stop_payoff=x -> x - 100.0,
                                      continue_payoff=x -> 0.0, discount=0.95)
        res = solve_optimal_stopping(prob; n_grid=91, n_quad=11)
        @test res.converged
        @test res.stopping_threshold !== nothing
        # Under uncertainty, optimal trigger exceeds naive NPV break-even (100.0)!
        @test res.stopping_threshold > 105.0
        ov = option_value_of_waiting(res, 100.0)
        @test ov.action === :wait
        @test ov.option_value > 0.0
        @test isapprox(ov.total_value, ov.immediate_npv + ov.option_value; atol=1e-10)
    end
end
