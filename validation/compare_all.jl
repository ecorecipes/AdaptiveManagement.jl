# Print exact side-by-side cross-validation metrics comparing AdaptiveManagement.jl
# against R MDPtoolbox/pomdp, Python NumPy/SciPy, DiscreteValueIteration.jl, and NativeSARSOP.jl.
#
# Run from package root with test environment (e.g. via `julia +1.13`).

using AdaptiveManagement
using Distributions: Uniform
using HiGHS: HiGHS
using JSON: JSON
using Printf: @printf
using Random: Xoshiro
using POMDPs: POMDPs
using POMDPTools: POMDPTools
using DiscreteValueIteration: ValueIterationSolver
using NativeSARSOP: SARSOPSolver

const FIX_DIR = joinpath(@__DIR__, "..", "test", "fixtures", "validation")
r_ref = JSON.parsefile(joinpath(FIX_DIR, "r_mdp_pomdp_reference.json"))
py_ref = JSON.parsefile(joinpath(FIX_DIR, "py_cmdp_sdp_reference.json"))

println("=== 1. MDPs: AdaptiveManagement.jl vs R MDPtoolbox 4.0.4 & DiscreteValueIteration.jl ===")
m_T = [[1.00 0.32 0.05 0.00; 0.00 0.56 0.35 0.10; 0.00 0.12 0.48 0.35; 0.00 0.00 0.12 0.55],
       [1.00 0.14 0.02 0.00; 0.00 0.44 0.18 0.04; 0.00 0.32 0.52 0.24; 0.00 0.10 0.28 0.72],
       [1.00 0.10 0.01 0.00; 0.00 0.40 0.14 0.03; 0.00 0.36 0.50 0.20; 0.00 0.14 0.35 0.77],
       [1.00 0.03 0.00 0.00; 0.00 0.22 0.05 0.01; 0.00 0.45 0.38 0.12; 0.00 0.30 0.57 0.87]]
m_R = [0.0 25.0 70.0 120.0; -15.0 10.0 55.0 105.0; -24.0 1.0 46.0 96.0;
       -45.0 -20.0 25.0 75.0]
mdp_m = EcologicalMDP([:extinct, :low, :medium, :high],
                      [:do_nothing, :habitat_restoration, :predator_control,
                       :intensive_management], m_T, m_R; discount=0.95)
vi_m = value_iteration(mdp_m; tol=1e-12)
pi_m = policy_iteration(mdp_m)
fh25_m = finite_horizon_mdp(mdp_m; horizon=25)
dvi_m = POMDPs.solve(ValueIterationSolver(; max_iterations=10_000, belres=1e-12),
                     as_pomdps_mdp(mdp_m))
dvi_vals_m = [POMDPs.value(dvi_m, s) for s in mdp_m.states]
@printf("Marescot PI max|AM - MDPtoolbox|:       %.2e\n",
        maximum(abs,
                pi_m.values .-
                Float64.(r_ref["mdps"]["marescot_conservation"]["pi_values"])))
@printf("Marescot VI max|AM - MDPtoolbox|:       %.2e\n",
        maximum(abs,
                vi_m.values .-
                Float64.(r_ref["mdps"]["marescot_conservation"]["vi_values"])))
@printf("Marescot FH25 max|AM - MDPtoolbox|:     %.2e\n",
        maximum(abs,
                fh25_m.values[1, :] .-
                Float64.(r_ref["mdps"]["marescot_conservation"]["fh25_values_t1"])))
@printf("Marescot VI max|AM - DiscreteVI.jl|:    %.2e\n",
        maximum(abs, vi_m.values .- dvi_vals_m))

f_T = [[1.00 0.10 0.00 0.00 0.00; 0.00 0.45 0.10 0.00 0.00; 0.00 0.35 0.40 0.10 0.00;
        0.00 0.10 0.40 0.50 0.15; 0.00 0.00 0.10 0.40 0.85],
       [1.00 0.20 0.02 0.00 0.00; 0.00 0.50 0.20 0.05 0.00; 0.00 0.25 0.48 0.25 0.05;
        0.00 0.05 0.25 0.50 0.35; 0.00 0.00 0.05 0.20 0.60],
       [1.00 0.45 0.15 0.03 0.00; 0.00 0.40 0.40 0.17 0.05; 0.00 0.15 0.35 0.45 0.25;
        0.00 0.00 0.10 0.30 0.45; 0.00 0.00 0.00 0.05 0.25]]
f_R = [0.0 0.0 0.0 0.0 0.0; 0.0 4.0 12.0 22.0 30.0; 0.0 7.0 20.0 36.0 50.0]
mdp_f = EcologicalMDP([:collapsed, :low, :medium, :high, :abundant],
                      [:closed, :moderate, :heavy], f_T, f_R; discount=0.90)
vi_f = value_iteration(mdp_f; tol=1e-12)
pi_f = policy_iteration(mdp_f)
dvi_f = POMDPs.solve(ValueIterationSolver(; max_iterations=10_000, belres=1e-12),
                     as_pomdps_mdp(mdp_f))
@printf("Fishery PI max|AM - MDPtoolbox|:        %.2e\n",
        maximum(abs,
                pi_f.values .- Float64.(r_ref["mdps"]["stochastic_fishery"]["pi_values"])))
@printf("Fishery VI max|AM - MDPtoolbox|:        %.2e\n",
        maximum(abs,
                vi_f.values .- Float64.(r_ref["mdps"]["stochastic_fishery"]["vi_values"])))
fh15_f = finite_horizon_mdp(mdp_f; horizon=15)
@printf("Fishery FH15 max|AM - MDPtoolbox|:      %.2e\n",
        maximum(abs,
                fh15_f.values[1, :] .-
                Float64.(r_ref["mdps"]["stochastic_fishery"]["fh15_values_t1"])))
@printf("Fishery VI max|AM - DiscreteVI.jl|:     %.2e\n",
        maximum(abs, vi_f.values .- [POMDPs.value(dvi_f, s) for s in mdp_f.states]))

V_c, Cm_c, Cs_c = 175_133.0, 18_784.0, 10_840.0
dies_c(q) = [1.0 - q 0.0; q 1.0]
mdp_c = EcologicalMDP([:extant, :extinct], [:nothing, :manage, :survey],
                      [dies_c(0.1), dies_c(0.05816), dies_c(0.1)],
                      [V_c 0.0; V_c - Cm_c -Cm_c; V_c - Cs_c -Cs_c]; discount=0.95)
pi_c = policy_iteration(mdp_c)
vi_c = value_iteration(mdp_c; tol=1e-12)
mdp_c1 = EcologicalMDP([:extant, :extinct], [:nothing, :manage, :survey],
                       [dies_c(0.1), dies_c(0.05816), dies_c(0.1)],
                       [V_c 0.0; V_c - Cm_c -Cm_c; V_c - Cs_c -Cs_c]; discount=1.0)
fh30_c = finite_horizon_mdp(mdp_c1; horizon=30)
@printf("Chadès MDP PI max|AM - MDPtoolbox|:     %.2e\n",
        maximum(abs,
                pi_c.values .-
                Float64.(r_ref["mdps"]["chades_underlying_mdp"]["pi_values"])))
@printf("Chadès MDP FH30 max|AM - MDPtoolbox|:   %.2e\n",
        maximum(abs,
                fh30_c.values[1, :] .-
                Float64.(r_ref["mdps"]["chades_underlying_mdp"]["fh30_undiscounted_values_t1"])))

println("\n=== 2. POMDPs: AdaptiveManagement.jl vs R pomdp (pomdp-solve 5.3) & NativeSARSOP.jl ===")
V_t, Cm_t, Cs_t = 175_133.0, 18_784.0, 10_840.0
dies(q) = [1.0 - q 0.0; q 1.0]
looks(d) = [1.0 - d 1.0; d 0.0]
tiger = EcologicalPOMDP([:extant, :extinct], [:nothing, :manage, :survey],
                        [:absent, :present], [dies(0.1), dies(0.05816), dies(0.1)],
                        [looks(0.01), looks(0.01), looks(0.78193)],
                        [V_t 0.0; V_t - Cm_t -Cm_t; V_t - Cs_t -Cs_t]; discount=0.95,
                        signal_of=:next)
sars_t = solve_sarsop(tiger, [1.0, 0.0]; tol=1e-2, max_iter=350, rng=Xoshiro(1))
pbvi_t = solve_pbvi(tiger; b0=[1.0, 0.0], n_beliefs=64, max_iter=150, rng=Xoshiro(1))
ns_t = POMDPs.solve(SARSOPSolver(; precision=1e-2, max_time=10.0, verbose=false),
                    as_pomdps_pomdp(tiger; initial_belief=[1.0, 0.0]))
v_ns_t = POMDPs.value(ns_t, POMDPTools.SparseCat([:extant, :extinct], [1.0, 0.0]))
v_r_t = Float64(r_ref["pomdps"]["chades2008_discounted"]["exact_incprune_values"][1])
@printf("Chadès disc b0=[1,0]: AM SARSOP=[%.4f, %.4f], AM PBVI=%.4f, R incprune=%.4f, NativeSARSOP=%.4f\n",
        sars_t.lower_bound, sars_t.upper_bound, pbvi_t.lower_bound, v_r_t, v_ns_t)
tiger_h10 = EcologicalPOMDP([:extant, :extinct], [:nothing, :manage, :survey],
                            [:absent, :present], [dies(0.1), dies(0.05816), dies(0.1)],
                            [looks(0.01), looks(0.01), looks(0.78193)],
                            [V_t 0.0; V_t - Cm_t -Cm_t; V_t - Cs_t -Cs_t]; discount=1.0,
                            horizon=10, signal_of=:next)
pol_h10 = solve_pbvi(tiger_h10; b0=[1.0, 0.0], horizon=10, exact_2d=true)
v_am_h10 = alpha_value(pol_h10, [1.0, 0.0]; remaining=10)
v_r_h10 = Float64(r_ref["pomdps"]["chades2008_finite_h10"]["exact_incprune_values"][1])
@printf("Chadès H=10 b0=[1,0]: AM exact_2d=%.4f, R incprune=%.4f, diff=%.2e\n", v_am_h10,
        v_r_h10, abs(v_am_h10 - v_r_h10))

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
mp2 = EcologicalPOMDP([:p00, :p01, :p10, :p11], [:do_nothing, :manage_p1, :survey],
                      [:o00, :o01, :o10, :o11],
                      [build_mp2_T(0.20, 0.25, 0.25), build_mp2_T(0.05, 0.25, 0.35),
                       build_mp2_T(0.20, 0.25, 0.25)],
                      [build_mp2_O(0.15, 0.15), build_mp2_O(0.15, 0.15),
                       build_mp2_O(0.90, 0.85)],
                      [0.0 10.0 12.0 22.0; -3.5 6.5 8.5 18.5; -2.0 8.0 10.0 20.0];
                      discount=0.85, signal_of=:next)
b0_mp2 = fill(0.25, 4)
sars_mp2 = solve_sarsop(mp2, b0_mp2; tol=1e-2, max_iter=350, rng=Xoshiro(3))
pbvi_mp2 = solve_pbvi(mp2; b0=b0_mp2, n_beliefs=80, max_iter=120, rng=Xoshiro(3))
ns_mp2 = POMDPs.solve(SARSOPSolver(; precision=1e-2, max_time=10.0, verbose=false),
                      as_pomdps_pomdp(mp2; initial_belief=b0_mp2))
v_ns_mp2 = POMDPs.value(ns_mp2, POMDPTools.SparseCat(mp2.mdp.states, b0_mp2))
v_r_mp2 = Float64(r_ref["pomdps"]["twopatch_metapop"]["grid_values"][1])
@printf("2-patch metapop b0=unif: AM SARSOP=[%.6f, %.6f], AM PBVI=%.6f, R grid=%.6f, NativeSARSOP=%.6f\n",
        sars_mp2.lower_bound, sars_mp2.upper_bound, pbvi_mp2.lower_bound, v_r_mp2, v_ns_mp2)
pol_mp2_h4 = solve_pbvi(mp2; b0=b0_mp2, horizon=4, n_beliefs=80, rng=Xoshiro(3))
v_am_mp2_h4 = alpha_value(pol_mp2_h4, b0_mp2; remaining=4)
v_r_mp2_h4 = Float64(r_ref["pomdps"]["twopatch_metapop"]["fh4_exact_incprune_values"][1])
@printf("2-patch H=4 b0=unif: AM PBVI=%.6f, R incprune=%.6f, diff=%.2e\n", v_am_mp2_h4,
        v_r_mp2_h4, abs(v_am_mp2_h4 - v_r_mp2_h4))

cas = EcologicalPOMDP([:tiger_left, :tiger_right], [:listen, :open_left, :open_right],
                      [:hear_left, :hear_right],
                      [[1.0 0.0; 0.0 1.0], [0.5 0.5; 0.5 0.5], [0.5 0.5; 0.5 0.5]],
                      [[0.85 0.15; 0.15 0.85], [0.5 0.5; 0.5 0.5], [0.5 0.5; 0.5 0.5]],
                      [-1.0 -1.0; -100.0 10.0; 10.0 -100.0]; discount=0.75, signal_of=:next)
sars_cas = solve_sarsop(cas, [0.5, 0.5]; tol=1e-4, max_iter=400, rng=Xoshiro(1))
pbvi_cas = solve_pbvi(cas; b0=[0.5, 0.5], n_beliefs=40, max_iter=150, rng=Xoshiro(1))
ns_cas = POMDPs.solve(SARSOPSolver(; precision=1e-4, max_time=10.0, verbose=false),
                      as_pomdps_pomdp(cas; initial_belief=[0.5, 0.5]))
v_ns_cas = POMDPs.value(ns_cas,
                        POMDPTools.SparseCat([:tiger_left, :tiger_right], [0.5, 0.5]))
v_r_cas = Float64(r_ref["pomdps"]["cassandra_tiger"]["exact_incprune_values"][1])
@printf("Cassandra tiger b0=[.5,.5]: AM SARSOP=[%.6f, %.6f], AM PBVI=%.6f, R incprune=%.6f, NativeSARSOP=%.6f\n",
        sars_cas.lower_bound, sars_cas.upper_bound, pbvi_cas.lower_bound, v_r_cas, v_ns_cas)

println("\n=== 3. CMDPs, QMDP/FIB, Reed SDP, Real Options: AdaptiveManagement.jl vs Python SciPy ===")
T3 = [[0.85 0.30 0.10; 0.15 0.55 0.30; 0.00 0.15 0.60],
      [0.40 0.10 0.02; 0.45 0.55 0.18; 0.15 0.35 0.80],
      [0.10 0.02 0.00; 0.35 0.28 0.08; 0.55 0.70 0.92]]
R3 = [5.0 30.0 80.0; 5.0 30.0 80.0; 5.0 30.0 80.0]
C3_b = [0.0 0.0 0.0; 10.0 10.0 10.0; 30.0 30.0 30.0]
C3_d = [1.0 0.0 0.0; 1.0 0.0 0.0; 1.0 0.0 0.0]
cmdp3 = ConstrainedMDP(EcologicalMDP([:d, :r, :h], [:a, :b, :c], T3, R3; discount=0.9),
                       [0.5, 0.3, 0.2], [C3_b, C3_d], [120.0, 3.5])
sol3 = solve_cmdp(cmdp3; optimizer=HiGHS.Optimizer)
@printf("3-state CMDP obj: AM=%.8f, SciPy=%.8f, diff=%.2e\n", sol3.objective,
        Float64(py_ref["cmdps"]["habitat_3state"]["objective"]),
        abs(sol3.objective - Float64(py_ref["cmdps"]["habitat_3state"]["objective"])))

Rm_c = repeat([0.0 25.0 70.0 120.0], 4, 1)
Cm_e = [fill(0.0, 4)'; fill(10.0, 4)'; fill(16.0, 4)'; fill(30.0, 4)']
Cm_q = repeat([1.0 1.0 0.0 0.0], 4, 1)
mdpm_c = EcologicalMDP([:extinct, :low, :medium, :high], [:do_nothing, :hab, :pred, :int],
                       m_T, Rm_c; discount=0.95)
for B in (120.0, 280.0, 380.0, 520.0)
    ref_b = py_ref["cmdps"]["marescot_4state"][string(Int(B))]
    sol_b = solve_cmdp(ConstrainedMDP(mdpm_c, [0.0, 0.50, 0.35, 0.15], [Cm_e, Cm_q],
                                      [B, 5.0]); optimizer=HiGHS.Optimizer,
                       check_feasible=false)
    if sol_b.feasible
        @printf("Marescot CMDP B=%3.0f: AM=%.8f, SciPy=%.8f, diff=%.2e\n", B,
                sol_b.objective, Float64(ref_b["objective"]),
                abs(sol_b.objective - Float64(ref_b["objective"])))
    else
        @printf("Marescot CMDP B=%3.0f: AM feasible=%s, SciPy feasible=%s\n", B,
                sol_b.feasible, Bool(ref_b["feasible"]))
    end
end

Tp = [[0.80 0.25 0.05; 0.15 0.55 0.25; 0.05 0.20 0.70],
      [0.30 0.05 0.00; 0.45 0.40 0.10; 0.25 0.55 0.90],
      [0.80 0.25 0.05; 0.15 0.55 0.25; 0.05 0.20 0.70]]
Ow = [0.60 0.30 0.10; 0.30 0.40 0.30; 0.10 0.30 0.60]
Os = [0.92 0.06 0.02; 0.06 0.88 0.06; 0.02 0.06 0.92]
Rp = [0.0 15.0 40.0; -10.0 5.0 30.0; -4.0 11.0 36.0]
b0_p = [0.5, 0.3, 0.2]
for (sig, fh_key, inf_key) in
    ((:next, "fh5_next", "inf_bounds_next"),
     (:current, "fh5_current", "inf_bounds_current"))
    pp = EcologicalPOMDP([:poor, :fair, :good], [:wait, :restore, :survey], [:o1, :o2, :o3],
                         Tp, [Ow, Ow, Os], Rp; discount=0.9, signal_of=sig)
    d5 = adaptive_value_decomposition(pp, b0_p; horizon=5, n_beliefs=64, rng=Xoshiro(1))
    fh_py = py_ref["pomdp_3state"][fh_key]
    @printf("3-state POMDP (%s) FH5: active AM=%.6f vs Py=%.6f (diff=%.2e) | perfect diff=%.2e\n",
            sig, d5.active, Float64(fh_py["active"]),
            abs(d5.active - Float64(fh_py["active"])),
            abs(d5.perfect - Float64(fh_py["perfect"])))
    q_am = solve_qmdp(pp; b0=b0_p).upper_bound
    f_am = solve_fib(pp; b0=b0_p).upper_bound
    q_py = Float64(py_ref["pomdp_3state"][inf_key]["qmdp"])
    f_py = Float64(py_ref["pomdp_3state"][inf_key]["fib"])
    @printf("3-state POMDP (%s) QMDP: AM=%.8f, Py=%.8f, diff=%.2e | FIB: AM=%.8f, Py=%.8f, diff=%.2e\n",
            sig, q_am, q_py, abs(q_am - q_py), f_am, f_py, abs(f_am - f_py))
end

f_bh(S) = 3.0 * S / (1.0 + 0.02 * S)
df_bh(S) = 3.0 / (1.0 + 0.02 * S)^2
s_am = reed_optimal_escapement(f_bh, df_bh, 0.95)
s_py = Float64(py_ref["continuous_sdp"]["reed_beverton_holt"]["analytical_S_star"])
@printf("Reed BH S*: AM=%.12f, SciPy=%.12f, diff=%.2e\n", s_am, s_py, abs(s_am - s_py))
sdp_bh = ContinuousSDP(; state_bounds=(0.0, 120.0), action_feasible=x -> (0.0, x),
                       transition=(x, h, z) -> clamp(z * f_bh(max(0.0, x - h)), 0.0, 120.0),
                       reward=(x, h) -> h, noise_dist=Uniform(0.75, 1.25), discount=0.95)
res_bh = solve_continuous_sdp(sdp_bh; n_grid=81, n_quad=9, interpolation=:linear, tol=1e-7,
                              max_iter=500)
bh_ref = py_ref["continuous_sdp"]["reed_beverton_holt"]
max_e_diff = maximum(abs((x - evaluate_continuous_policy(res_bh, x; greedy=true).action) -
                         Float64(bh_ref["sdp_escapements"][k]))
                     for (k, x) in
                         enumerate(Float64.(bh_ref["test_stocks"])))
max_v_diff = maximum(abs(evaluate_continuous_policy(res_bh, x; greedy=true).value -
                         Float64(bh_ref["sdp_values"][k]))
                     for (k, x) in
                         enumerate(Float64.(bh_ref["test_stocks"])))
@printf("Reed BH ContinuousSDP: max|S_AM - S_SciPy|=%.2e, max|V_AM - V_SciPy|=%.2e\n",
        max_e_diff, max_v_diff)
r_rk, K_rk, g_rk = 0.8, 100.0, 0.92
sr_am = reed_optimal_escapement(S -> S * exp(r_rk * (1.0 - S / K_rk)),
                                S -> (1.0 - r_rk * S / K_rk) * exp(r_rk * (1.0 - S / K_rk)),
                                g_rk)
sr_py = Float64(py_ref["continuous_sdp"]["reed_ricker_analytical_S_star"])
@printf("Reed Ricker S*: AM=%.12f, SciPy=%.12f, diff=%.2e\n", sr_am, sr_py,
        abs(sr_am - sr_py))

ro_diffs = Float64[]
for c in py_ref["real_options"]["cases"]
    vol = Float64(c["volatility"])
    lat = geometric_binomial_stopping(; x0=105.0, drift=0.0, volatility=vol, horizon=25,
                                      stop_payoff=x -> x - 100.0, discount=0.95)
    d = abs(lat.option_value - Float64(c["option_value"]))
    push!(ro_diffs, d)
    @printf("Real Options (σ=%.2f) option_value: AM=%.10f, Python=%.10f, diff=%.2e\n", vol,
            lat.option_value, Float64(c["option_value"]), d)
end
@printf("Real Options max|AM - Python| across 5 volatilities: %.2e\n", maximum(ro_diffs))
