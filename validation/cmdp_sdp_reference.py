#!/usr/bin/env python3
"""Independent Python (NumPy + SciPy) reference computations for AdaptiveManagement.jl.

Covers:
1. Constrained MDPs via `scipy.optimize.linprog` (HiGHS) occupation-measure LP.
2. Exact finite-horizon belief-tree POMDP (fixed, passive, active, perfect) for both
   `signal_of = "next"` and `signal_of = "current"`, plus infinite-horizon QMDP and FIB.
3. Reed (1979) analytical optimal escapement (`scipy.optimize.brentq`) and independent
   continuous-state SDP fitted value iteration (`leggauss` + `interp1d` + `minimize_scalar`).
4. Exact Cox–Ross–Rubinstein binomial-lattice real options (`geometric_binomial_stopping`).

Writes `test/fixtures/validation/py_cmdp_sdp_reference.json`.
"""

import json
import math
import os
import sys
import numpy as np
from scipy.interpolate import interp1d
from scipy.optimize import brentq, linprog, minimize_scalar


def solve_cmdp_lp(T_list, R, mu0, C_list, budgets, gamma):
    """Independent Altman (1999) occupation-measure LP via scipy.optimize.linprog (HiGHS)."""
    na, ns = R.shape
    nvar = na * ns
    # Variable ordering: idx(a, s) = a * ns + s
    c = -R.reshape(nvar)  # maximize R . x <=> minimize -R . x

    # Flow conservation: sum_a x[a, s'] - gamma * sum_{a,s} T[a][s', s] x[a, s] = mu0[s']
    A_eq = np.zeros((ns, nvar))
    for s2 in range(ns):
        for a in range(na):
            A_eq[s2, a * ns + s2] += 1.0
            for s in range(ns):
                A_eq[s2, a * ns + s] -= gamma * T_list[a][s2, s]
    b_eq = np.asarray(mu0, dtype=float)

    # Budget constraints: sum_{a, s} C_k[a, s] x[a, s] <= budgets[k]
    A_ub = np.vstack([C.reshape(1, nvar) for C in C_list])
    b_ub = np.asarray(budgets, dtype=float)

    res = linprog(
        c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs"
    )
    if not res.success:
        return {"feasible": False, "status": res.message}

    X = np.maximum(res.x.reshape(na, ns), 0.0)
    cvals = [float(np.sum(C * X)) for C in C_list]
    pi_mat = np.zeros((na, ns))
    is_rand = False
    for s in range(ns):
        col_sum = float(np.sum(X[:, s]))
        if col_sum > 1e-12:
            pi_mat[:, s] = X[:, s] / col_sum
            if float(np.max(pi_mat[:, s])) < 1.0 - 1e-6:
                is_rand = True
        else:
            pi_mat[int(np.argmax(R[:, s])), s] = 1.0
    return {
        "feasible": True,
        "objective": float(-res.fun),
        "constraint_values": cvals,
        "occupation_measure": X.tolist(),
        "policy_probabilities": pi_mat.tolist(),
        "is_randomized": is_rand,
    }


def exact_pomdp_tree(T_list, O_list, R, b0, gamma, horizon, signal_of="next"):
    """Independent exact finite-horizon POMDP belief-tree oracle (no pruning, exact recursion)."""
    na, ns = R.shape
    no = O_list[0].shape[0]
    b0 = np.asarray(b0, dtype=float)

    def ao_kernel(a, o):
        if signal_of == "next":
            return np.diag(O_list[a][o, :]) @ T_list[a]
        return T_list[a] @ np.diag(O_list[a][o, :])

    K = [[ao_kernel(a, o) for o in range(no)] for a in range(na)]

    # 1. Active exact value
    memo_act = {}

    def v_active(n, b):
        if n == 0:
            return 0.0
        key = (n, tuple(np.round(b, 12)))
        if key in memo_act:
            return memo_act[key]
        best = -np.inf
        for a in range(na):
            val = float(R[a, :] @ b)
            if n > 1:
                for o in range(no):
                    w = K[a][o] @ b
                    p = float(np.sum(w))
                    if p > 1e-15:
                        val += gamma * p * v_active(n - 1, w / p)
            if val > best:
                best = val
        memo_act[key] = best
        return best

    # 2. Fixed open-loop plan exact value & first action
    memo_ol = {}

    def v_openloop(n, b):
        if n == 0:
            return 0.0, 0
        key = (n, tuple(np.round(b, 12)))
        if key in memo_ol:
            return memo_ol[key]
        best, best_a = -np.inf, 0
        for a in range(na):
            val = float(R[a, :] @ b)
            if n > 1:
                b_next = T_list[a] @ b
                val += gamma * v_openloop(n - 1, b_next)[0]
            if val > best:
                best, best_a = val, a
        memo_ol[key] = (best, best_a)
        return best, best_a

    # 3. Passive adaptive value (replan open-loop after every observation)
    memo_pas = {}

    def v_passive(n, b):
        if n == 0:
            return 0.0
        key = (n, tuple(np.round(b, 12)))
        if key in memo_pas:
            return memo_pas[key]
        _, a = v_openloop(n, b)
        val = float(R[a, :] @ b)
        if n > 1:
            for o in range(no):
                w = K[a][o] @ b
                p = float(np.sum(w))
                if p > 1e-15:
                    val += gamma * p * v_passive(n - 1, w / p)
        memo_pas[key] = val
        return val

    # 4. Perfect observation MDP exact finite-horizon value
    V_mdp = np.zeros(ns)
    for _ in range(horizon):
        Q_mdp = np.array([R[a, :] + gamma * (T_list[a].T @ V_mdp) for a in range(na)])
        V_mdp = np.max(Q_mdp, axis=0)
    perfect = float(b0 @ V_mdp)

    return {
        "fixed_plan": float(v_openloop(horizon, b0)[0]),
        "passive": float(v_passive(horizon, b0)),
        "active": float(v_active(horizon, b0)),
        "perfect": perfect,
    }


def solve_qmdp_fib_py(T_list, O_list, R, b0, gamma, signal_of="next"):
    """Independent Python QMDP and FIB upper bounds."""
    na, ns = R.shape
    no = O_list[0].shape[0]
    b0 = np.asarray(b0, dtype=float)

    # Exact MDP VI for QMDP
    V = np.zeros(ns)
    for _ in range(10000):
        Q = np.array([R[a, :] + gamma * (T_list[a].T @ V) for a in range(na)])
        V_new = np.max(Q, axis=0)
        if np.max(np.abs(V_new - V)) < 1e-13:
            V = V_new
            break
        V = V_new
    Q_star = np.array([R[a, :] + gamma * (T_list[a].T @ V) for a in range(na)])
    qmdp_val = float(np.max(Q_star @ b0))
    perfect_val = float(b0 @ V)

    # FIB
    K = [
        [
            (np.diag(O_list[a][o, :]) @ T_list[a])
            if signal_of == "next"
            else (T_list[a] @ np.diag(O_list[a][o, :]))
            for o in range(no)
        ]
        for a in range(na)
    ]
    alpha = Q_star.copy()
    for _ in range(5000):
        alpha_new = np.zeros_like(alpha)
        for a in range(na):
            alpha_new[a, :] = R[a, :]
            for o in range(no):
                cands = np.array([K[a][o].T @ alpha[a2, :] for a2 in range(na)])
                alpha_new[a, :] += gamma * np.max(cands, axis=0)
        if np.max(np.abs(alpha_new - alpha)) < 1e-12:
            alpha = alpha_new
            break
        alpha = alpha_new
    fib_val = float(np.max(alpha @ b0))
    return {
        "perfect": perfect_val,
        "qmdp": qmdp_val,
        "fib": fib_val,
        "fib_alpha": alpha.tolist(),
    }


def solve_reed_sdp_py(a, b, gamma, z_lo, z_hi, n_grid=81, n_quad=9):
    """Independent Python continuous-state SDP for Reed (1979) Beverton-Holt."""
    f = lambda s: a * s / (1.0 + b * s)
    df = lambda s: a / (1.0 + b * s) ** 2
    s_star = float(brentq(lambda s: df(s) - 1.0 / gamma, 1e-6, 1e4, xtol=1e-14))

    qx, qw = np.polynomial.legendre.leggauss(n_quad)
    z_nodes = 0.5 * (z_lo + z_hi) + 0.5 * (z_hi - z_lo) * qx
    z_weights = 0.5 * qw

    grid = np.linspace(0.0, 120.0, n_grid)
    V = np.zeros(n_grid)
    for _ in range(500):
        interp = interp1d(grid, V, kind="linear", bounds_error=False, fill_value=(V[0], V[-1]))
        V_new = np.zeros(n_grid)
        for i, x in enumerate(grid):
            if x <= 1e-12:
                V_new[i] = 0.0
                continue
            res = minimize_scalar(
                lambda h: -(h + gamma * float(np.sum(z_weights * interp(np.clip(z_nodes * f(max(0.0, x - h)), 0.0, 120.0))))),
                bounds=(0.0, x),
                method="bounded",
                options={"xatol": 1e-9},
            )
            V_new[i] = -res.fun
        if np.max(np.abs(V_new - V)) < 1e-7:
            V = V_new
            break
        V = V_new
    interp = interp1d(grid, V, kind="linear", bounds_error=False, fill_value=(V[0], V[-1]))
    test_stocks = [45.0, 60.0, 80.0, 100.0]
    escapements = []
    values = []
    for x in test_stocks:
        res = minimize_scalar(
            lambda h: -(h + gamma * float(np.sum(z_weights * interp(np.clip(z_nodes * f(max(0.0, x - h)), 0.0, 120.0))))),
            bounds=(0.0, x),
            method="bounded",
            options={"xatol": 1e-10},
        )
        escapements.append(float(x - res.x))
        values.append(float(-res.fun))
    return {
        "analytical_S_star": s_star,
        "test_stocks": test_stocks,
        "sdp_escapements": escapements,
        "sdp_values": values,
    }


def binomial_stopping_py(x0, drift, vol, dt, horizon, strike, discount):
    u = math.exp(vol * math.sqrt(dt)) if vol > 0 else math.exp(drift * dt)
    d = math.exp(-vol * math.sqrt(dt)) if vol > 0 else math.exp(drift * dt)
    p = 1.0 if vol == 0 else min(max((math.exp(drift * dt) - d) / (u - d), 0.0), 1.0)
    q = 1.0 - p
    V = [max(0.0, x0 * (u**j) * (d ** (horizon - j)) - strike) for j in range(horizon + 1)]
    cont0 = 0.0
    for t in range(horizon - 1, -1, -1):
        V_prev = []
        for j in range(t + 1):
            x = x0 * (u**j) * (d ** (t - j))
            sp = x - strike
            cv = discount * (p * V[j + 1] + q * V[j])
            if t == 0:
                cont0 = cv
            V_prev.append(max(sp, cv))
        V = V_prev
    imm = x0 - strike
    tot = V[0]
    return {
        "volatility": vol,
        "total_value": float(tot),
        "immediate_npv": float(imm),
        "continue_value": float(cont0),
        "option_value": float(max(0.0, tot - imm)),
        "action": "act_now" if imm >= cont0 else "wait",
    }


def solve_guardrailed_cmdp_lp(T_list, R, mu0, scores_list, thresholds, min_probs, gamma):
    """Independent chance-constrained guardrailed CMDP LP + exact duals via scipy.optimize.linprog."""
    na, ns = R.shape
    nvar = na * ns
    c = -R.reshape(nvar)

    # Flow conservation: sum_a x[a, s'] - gamma * sum_{a,s} T[a][s', s] x[a, s] = mu0[s']
    A_eq = np.zeros((ns, nvar))
    for s2 in range(ns):
        for a in range(na):
            A_eq[s2, a * ns + s2] += 1.0
            for s in range(ns):
                A_eq[s2, a * ns + s] -= gamma * T_list[a][s2, s]
    b_eq = np.asarray(mu0, dtype=float)

    # Unconstrained value via LP (no guardrails)
    res_unc = linprog(c, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs")
    unc_val = float(-res_unc.fun)

    # Guardrail chance constraints: (1 - gamma) * sum_{a,s} I(R_k[a,s] >= tau_k) x[a,s] >= c_k
    # <=> -(1 - gamma) * I_k . x <= -c_k
    inds = [(np.asarray(S, dtype=float) >= float(tau)).astype(float) for S, tau in zip(scores_list, thresholds)]
    A_ub = np.vstack([-(1.0 - gamma) * ind.reshape(1, nvar) for ind in inds])
    b_ub = -np.asarray(min_probs, dtype=float)

    res = linprog(
        c, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, None), method="highs"
    )
    if not res.success:
        return {
            "feasible": False,
            "unconstrained_value": unc_val,
            "status": res.message,
        }

    X = np.maximum(res.x.reshape(na, ns), 0.0)
    obj = float(-res.fun)
    sat_probs = [float((1.0 - gamma) * np.sum(ind * X)) for ind in inds]
    shadow_prices = [float(max(0.0, -m)) for m in res.ineqlin.marginals]
    flow_duals = [float(-m) for m in res.eqlin.marginals]
    pi_mat = np.zeros((na, ns))
    is_rand = False
    for s in range(ns):
        col_sum = float(np.sum(X[:, s]))
        if col_sum > 1e-12:
            pi_mat[:, s] = X[:, s] / col_sum
            if float(np.max(pi_mat[:, s])) < 1.0 - 1e-6:
                is_rand = True
        else:
            pi_mat[int(np.argmax(R[:, s])), s] = 1.0
    return {
        "feasible": True,
        "unconstrained_value": unc_val,
        "guardrailed_value": obj,
        "shadow_cost": float(max(0.0, unc_val - obj)),
        "shadow_prices": shadow_prices,
        "flow_duals": flow_duals,
        "satisfaction_probabilities": sat_probs,
        "occupation_measure": X.tolist(),
        "policy_probabilities": pi_mat.tolist(),
        "is_randomized": is_rand,
    }


def solve_risk_sensitive_py(T_list, R, gamma, mode="entropic", theta=-0.5, alpha=0.2, tol=1e-12):
    """Independent Python risk-sensitive Bellman value iteration (entropic & coherent lower CVaR)."""
    na, ns = R.shape
    V = np.zeros(ns, dtype=float)
    stop_tol = tol if gamma == 0.0 else min(tol, tol * (1.0 - gamma) / (2.0 * gamma))
    pol = np.zeros(ns, dtype=int)
    for _ in range(20000):
        Q = np.zeros((na, ns), dtype=float)
        order = np.argsort(V)
        for a in range(na):
            Ta = T_list[a]
            for s in range(ns):
                p = Ta[:, s]
                if mode == "entropic":
                    if abs(theta) <= 1e-12:
                        ce = float(p @ V)
                    else:
                        mask = p > 0.0
                        z = theta * V[mask]
                        m = float(np.max(z))
                        ce = (m + math.log(float(np.sum(p[mask] * np.exp(z - m))))) / theta
                else:
                    if alpha >= 1.0 - 1e-15:
                        ce = float(p @ V)
                    else:
                        rem = alpha
                        wsum = 0.0
                        for idx in order:
                            pi = float(p[idx])
                            if pi <= 0.0:
                                continue
                            take = min(pi, rem)
                            wsum += take * float(V[idx])
                            rem -= take
                            if rem <= 1e-15:
                                break
                        ce = wsum / alpha
                Q[a, s] = R[a, s] + gamma * ce
        V_new = np.max(Q, axis=0)
        pol = np.argmax(Q, axis=0) + 1
        if float(np.max(np.abs(V_new - V))) <= stop_tol:
            V = V_new
            break
        V = V_new
    return {"values": V.tolist(), "policy": [int(a) for a in pol]}


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    out_dir = os.path.join(root, "test", "fixtures", "validation")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "py_cmdp_sdp_reference.json")

    # 1. Constrained MDPs
    # 1a. 3-state habitat budget + degraded-time CMDP
    T3 = [
        np.array([[0.85, 0.30, 0.10], [0.15, 0.55, 0.30], [0.00, 0.15, 0.60]]),
        np.array([[0.40, 0.10, 0.02], [0.45, 0.55, 0.18], [0.15, 0.35, 0.80]]),
        np.array([[0.10, 0.02, 0.00], [0.35, 0.28, 0.08], [0.55, 0.70, 0.92]]),
    ]
    R3 = np.array([[5.0, 30.0, 80.0], [5.0, 30.0, 80.0], [5.0, 30.0, 80.0]])
    C3_b = np.array([[0.0, 0.0, 0.0], [10.0, 10.0, 10.0], [30.0, 30.0, 30.0]])
    C3_d = np.array([[1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0]])
    cmdp_3state = solve_cmdp_lp(T3, R3, [0.5, 0.3, 0.2], [C3_b, C3_d], [120.0, 3.5], 0.9)

    # 1b. Marescot 4-state CMDP at budgets [280, 380, 520] and d_qe = 5.0
    Tm = [
        np.array([[1.0, 0.32, 0.05, 0.00], [0.0, 0.56, 0.35, 0.10], [0.0, 0.12, 0.48, 0.35], [0.0, 0.00, 0.12, 0.55]]),
        np.array([[1.0, 0.14, 0.02, 0.00], [0.0, 0.44, 0.18, 0.04], [0.0, 0.32, 0.52, 0.24], [0.0, 0.10, 0.28, 0.72]]),
        np.array([[1.0, 0.10, 0.01, 0.00], [0.0, 0.40, 0.14, 0.03], [0.0, 0.36, 0.50, 0.20], [0.0, 0.14, 0.35, 0.77]]),
        np.array([[1.0, 0.03, 0.00, 0.00], [0.0, 0.22, 0.05, 0.01], [0.0, 0.45, 0.38, 0.12], [0.0, 0.30, 0.57, 0.87]]),
    ]
    Rm = np.tile(np.array([[0.0, 25.0, 70.0, 120.0]]), (4, 1))
    Cm_eff = np.array([[0.0]*4, [10.0]*4, [16.0]*4, [30.0]*4])
    Cm_qe = np.tile(np.array([[1.0, 1.0, 0.0, 0.0]]), (4, 1))
    cmdp_marescot = {
        str(int(B)): solve_cmdp_lp(Tm, Rm, [0.0, 0.50, 0.35, 0.15], [Cm_eff, Cm_qe], [B, 5.0], 0.95)
        for B in (120.0, 280.0, 380.0, 520.0)
    }

    # 2. Exact finite-horizon POMDP belief tree (3 states, 3 actions, 3 obs) + QMDP & FIB
    Tp = [
        np.array([[0.80, 0.25, 0.05], [0.15, 0.55, 0.25], [0.05, 0.20, 0.70]]),
        np.array([[0.30, 0.05, 0.00], [0.45, 0.40, 0.10], [0.25, 0.55, 0.90]]),
        np.array([[0.80, 0.25, 0.05], [0.15, 0.55, 0.25], [0.05, 0.20, 0.70]]),
    ]
    Op_wait = np.array([[0.60, 0.30, 0.10], [0.30, 0.40, 0.30], [0.10, 0.30, 0.60]])
    Op_surv = np.array([[0.92, 0.06, 0.02], [0.06, 0.88, 0.06], [0.02, 0.06, 0.92]])
    Op = [Op_wait, Op_wait, Op_surv]
    Rp = np.array([[0.0, 15.0, 40.0], [-10.0, 5.0, 30.0], [-4.0, 11.0, 36.0]])
    b0_p = [0.5, 0.3, 0.2]

    pomdp_fh5_next = exact_pomdp_tree(Tp, Op, Rp, b0_p, 0.9, 5, signal_of="next")
    pomdp_fh5_curr = exact_pomdp_tree(Tp, Op, Rp, b0_p, 0.9, 5, signal_of="current")
    pomdp_bounds_next = solve_qmdp_fib_py(Tp, Op, Rp, b0_p, 0.9, signal_of="next")
    pomdp_bounds_curr = solve_qmdp_fib_py(Tp, Op, Rp, b0_p, 0.9, signal_of="current")

    # 3. Reed (1979) continuous SDP
    reed_bh = solve_reed_sdp_py(3.0, 0.02, 0.95, 0.75, 1.25)
    # Ricker analytical S*
    r_rk, K_rk, g_rk = 0.8, 100.0, 0.92
    df_rk = lambda s: (1.0 - r_rk * s / K_rk) * math.exp(r_rk * (1.0 - s / K_rk))
    s_ricker = float(brentq(lambda s: df_rk(s) - 1.0 / g_rk, 1e-6, K_rk, xtol=1e-14))

    # 4. Binomial-lattice real options
    real_options = [
        binomial_stopping_py(105.0, 0.0, vol, 1.0, 25, 100.0, 0.95)
        for vol in (0.05, 0.12, 0.20, 0.30, 0.40)
    ]

    # 5. Guardrailed CMDPs (chance-constrained occupation-measure LP + exact duals)
    Rg3 = np.array([[25.0, 65.0, 120.0], [10.0, 44.0, 88.0], [-10.0, 22.0, 65.0]])
    Res3 = np.array([[0.10, 0.40, 0.70], [0.50, 0.80, 0.95], [0.85, 0.95, 1.00]])
    guardrail_3state = {
        f"{c:.2f}": solve_guardrailed_cmdp_lp(
            T3, Rg3, [0.5, 0.3, 0.2], [Res3], [0.75], [c], 0.9
        )
        for c in (0.35, 0.70, 0.85, 0.95, 1.00)
    }

    # Dual-guardrail 4-state Marescot-style CMDP (both guardrails simultaneously binding!)
    Rm_g = np.array([
        [0.0, 40.0, 90.0, 140.0],
        [-12.0, 24.0, 72.0, 120.0],
        [-18.0, 20.0, 66.0, 114.0],
        [-45.0, -10.0, 28.0, 75.0],
    ])
    Res_m1 = np.array([
        [0.0, 0.20, 0.40, 0.60],
        [0.0, 0.85, 0.90, 0.95],
        [0.0, 0.30, 0.45, 0.60],
        [0.0, 0.90, 0.95, 1.00],
    ])
    Res_m2 = np.array([
        [0.0, 0.20, 0.40, 0.55],
        [0.0, 0.25, 0.45, 0.60],
        [0.0, 0.85, 0.90, 0.95],
        [0.0, 0.90, 0.95, 1.00],
    ])
    guardrail_marescot_dual = solve_guardrailed_cmdp_lp(
        Tm, Rm_g, [0.0, 0.50, 0.35, 0.15],
        [Res_m1, Res_m2], [0.75, 0.75], [0.70, 0.65], 0.95
    )

    # 6. Risk-sensitive MDPs (entropic and coherent CVaR Bellman backups)
    risk_sensitive = {
        "entropic_-0.05": solve_risk_sensitive_py(T3, Rg3, 0.9, mode="entropic", theta=-0.05),
        "entropic_-0.01": solve_risk_sensitive_py(T3, Rg3, 0.9, mode="entropic", theta=-0.01),
        "entropic_0.00": solve_risk_sensitive_py(T3, Rg3, 0.9, mode="entropic", theta=0.0),
        "entropic_0.01": solve_risk_sensitive_py(T3, Rg3, 0.9, mode="entropic", theta=0.01),
        "cvar_0.20": solve_risk_sensitive_py(T3, Rg3, 0.9, mode="cvar", alpha=0.20),
        "cvar_0.50": solve_risk_sensitive_py(T3, Rg3, 0.9, mode="cvar", alpha=0.50),
        "cvar_1.00": solve_risk_sensitive_py(T3, Rg3, 0.9, mode="cvar", alpha=1.00),
    }

    payload = {
        "provenance": {
            "script": "validation/cmdp_sdp_reference.py",
            "python_version": sys.version.split()[0],
            "numpy_version": np.__version__,
            "scipy_version": __import__("scipy").__version__,
            "note": "Independent NumPy/SciPy reference implementations sharing no code with AdaptiveManagement.jl.",
        },
        "cmdps": {
            "habitat_3state": cmdp_3state,
            "marescot_4state": cmdp_marescot,
        },
        "guardrailed_cmdps": {
            "habitat_3state": guardrail_3state,
            "marescot_4state_dual": guardrail_marescot_dual,
        },
        "risk_sensitive_mdps": {
            "habitat_3state": risk_sensitive,
        },
        "pomdp_3state": {
            "discount": 0.9,
            "b0": b0_p,
            "fh5_next": pomdp_fh5_next,
            "fh5_current": pomdp_fh5_curr,
            "inf_bounds_next": pomdp_bounds_next,
            "inf_bounds_current": pomdp_bounds_curr,
        },
        "continuous_sdp": {
            "reed_beverton_holt": reed_bh,
            "reed_ricker_analytical_S_star": s_ricker,
        },
        "real_options": {
            "x0": 105.0,
            "strike": 100.0,
            "horizon": 25,
            "discount": 0.95,
            "cases": real_options,
        },
    }

    with open(out_path, "w") as f:
        json.dump(payload, f, indent=2)
    print(f"Wrote {out_path}")
    print(f"  3-state CMDP obj: {cmdp_3state['objective']:.6f}, rand={cmdp_3state['is_randomized']}")
    print(f"  Marescot CMDP(280): {cmdp_marescot['280']['objective']:.6f}, rand={cmdp_marescot['280']['is_randomized']}")
    print(f"  3-state Guardrailed(0.85): val={guardrail_3state['0.85']['guardrailed_value']:.6f}, y={guardrail_3state['0.85']['shadow_prices']}")
    print(f"  Marescot Dual Guardrailed: feasible={guardrail_marescot_dual['feasible']}, val={guardrail_marescot_dual.get('guardrailed_value')}, y={guardrail_marescot_dual.get('shadow_prices')}")
    print(f"  3-state POMDP H=5 next: {pomdp_fh5_next}")
    print(f"  3-state POMDP inf FIB(next): {pomdp_bounds_next['fib']:.6f}, QMDP: {pomdp_bounds_next['qmdp']:.6f}")
    print(f"  Reed BH S*: {reed_bh['analytical_S_star']:.6f}, SDP esc@60: {reed_bh['sdp_escapements'][1]:.6f}")


if __name__ == "__main__":
    main()
