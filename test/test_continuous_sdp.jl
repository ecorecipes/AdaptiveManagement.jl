using Test
using Distributions: Dirac, LogNormal, Normal, Uniform
using Random: Xoshiro
using AdaptiveManagement

@testset "ContinuousSDP and Reed (1979) optimal escapement" begin
    @testset "quadrature_rule exact polynomial moments" begin
        # Gauss-Hermite integrates up to degree 2n-1 exactly
        zn, zw = quadrature_rule(Normal(2.0, 0.5), 5)
        @test isapprox(sum(zw), 1.0; atol=1e-12)
        @test isapprox(sum(zw .* zn), 2.0; atol=1e-12)
        @test isapprox(sum(zw .* (zn .- 2.0) .^ 2), 0.25; atol=1e-12)
        @test isapprox(sum(zw .* (zn .- 2.0) .^ 4), 3 * 0.25^2; atol=1e-11)

        # LogNormal mean E[Z] = 1 when μ = -σ²/2
        σ = 0.25
        ln_n, ln_w = quadrature_rule(LogNormal(-0.5 * σ^2, σ), 9)
        @test isapprox(sum(ln_w .* ln_n), 1.0; atol=1e-10)

        # Uniform Gauss-Legendre
        un, uw = quadrature_rule(Uniform(0.8, 1.2), 4)
        @test isapprox(sum(uw .* un), 1.0; atol=1e-12)
        @test isapprox(sum(uw .* (un .- 1.0) .^ 2), 0.4^2 / 12; atol=1e-12)

        # Dirac
        dn, dw = quadrature_rule(Dirac(1.0), 5)
        @test dn == [1.0] && dw == [1.0]
    end

    @testset "Reed (1979) / Clark (1990) Beverton-Holt optimal constant escapement" begin
        a, b, γ = 3.0, 0.02, 0.95
        f(S) = a * S / (1.0 + b * S)
        df(S) = a / (1.0 + b * S)^2
        S_analytic = (sqrt(a * γ) - 1.0) / b
        S_reed = reed_optimal_escapement(f, df, γ)
        @test isapprox(S_reed, S_analytic; rtol=1e-11)

        # Self-sustaining uniform multiplicative noise Z ~ Uniform(0.75, 1.25): E[Z]=1,
        # 0.75 * f(S*) = 45.86 > S* = 34.41 => Reed's theorem is EXACT!
        sdp = ContinuousSDP(; state_bounds=(0.0, 120.0),
                            action_feasible=x -> (0.0, x),
                            transition=(x, h, z) -> clamp(z * f(max(0.0, x - h)), 0.0,
                                                          120.0),
                            reward=(x, h) -> h, noise_dist=Uniform(0.75, 1.25), discount=γ,
                            state_names=[:biomass], action_name=:harvest)

        res_lin = solve_continuous_sdp(sdp; n_grid=81, n_quad=9, interpolation=:linear,
                                       tol=1e-6, max_iter=400)
        # Positive stock domain avoids the absorbing extinction jump at x = 0 so global
        # Chebyshev collocation achieves spectral accuracy!
        sdp_pos = ContinuousSDP(; state_bounds=(5.0, 120.0),
                                action_feasible=x -> (0.0, max(0.0, x - 5.0)),
                                transition=(x, h, z) -> clamp(z * f(max(0.0, x - h)), 5.0,
                                                              120.0),
                                reward=(x, h) -> h, noise_dist=Uniform(0.75, 1.25),
                                discount=γ, state_names=[:biomass], action_name=:harvest)
        res_cheb = solve_continuous_sdp(sdp_pos; n_grid=25, n_quad=9,
                                        interpolation=:chebyshev, tol=1e-6, max_iter=400)
        @test res_lin.converged && res_cheb.converged

        # Above S*, optimal escapement x - h*(x) equals S_reed!
        for x in (45.0, 60.0, 80.0, 100.0)
            ev_lin = evaluate_continuous_policy(res_lin, x; greedy=true)
            ev_cheb = evaluate_continuous_policy(res_cheb, x; greedy=true)
            @test isapprox(x - ev_lin.action, S_reed; atol=0.35)
            @test isapprox(x - ev_cheb.action, S_reed; atol=0.10)
        end
        # Below S*, optimal harvest is 0 (moratorium)
        @test evaluate_continuous_policy(res_lin, 20.0; greedy=true).action < 0.25

        # Simulation runs cleanly and reproducibly
        sim1 = simulate_continuous_sdp(res_lin, 70.0; horizon=25, rng=Xoshiro(3))
        sim2 = simulate_continuous_sdp(res_lin, 70.0; horizon=25, rng=Xoshiro(3))
        @test sim1.states == sim2.states
        @test sim1.total_return > 0.0
    end

    @testset "Ricker stock-recruitment Reed escapement and 2D ContinuousSDP" begin
        r, K, γ = 0.8, 100.0, 0.92
        f_ricker(S) = S * exp(r * (1.0 - S / K))
        df_ricker(S) = (1.0 - r * S / K) * exp(r * (1.0 - S / K))
        S_ricker = reed_optimal_escapement(f_ricker, df_ricker, γ)
        @test isapprox(df_ricker(S_ricker), 1.0 / γ; atol=1e-10)
        @test 0.0 < S_ricker < K

        # 2D continuous SDP: (stock biomass, habitat quality)
        sdp2d = ContinuousSDP(; state_bounds=[(0.0, 100.0), (0.5, 1.5)],
                              action_feasible=s -> (0.0, 0.8 * s[1]),
                              transition=(s, h, ε) -> (clamp(s[2] * 2.2 *
                                                             max(0.0, s[1] - h) /
                                                             (1.0 +
                                                              0.015 * max(0.0, s[1] - h)),
                                                             0.0, 100.0),
                                                       clamp(0.7 * s[2] + 0.3 * 1.0 + ε,
                                                             0.5, 1.5)),
                              reward=(s, h) -> h, noise_dist=Normal(0.0, 0.08),
                              discount=0.85, state_names=[:biomass, :habitat],
                              action_name=:harvest)
        res2d = solve_continuous_sdp(sdp2d; n_grid=(11, 7), n_quad=5, n_actions=15,
                                     interpolation=:linear, tol=1e-3, max_iter=100)
        @test res2d.converged
        @test size(res2d.values) == (11, 7)
        ev = evaluate_continuous_policy(res2d, (60.0, 1.0))
        @test isfinite(ev.value) && 0.0 <= ev.action <= 48.0
        sim2d = simulate_continuous_sdp(res2d, (60.0, 1.0); horizon=10, rng=Xoshiro(8))
        @test length(sim2d.states) == 11
    end
end
