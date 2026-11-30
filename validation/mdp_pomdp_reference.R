#!/usr/bin/env Rscript
# Independent cross-language reference outputs from R packages `MDPtoolbox` and `pomdp`
# (`pomdpSolve` / pomdp-solve 5.3) for AdaptiveManagement.jl.
#
# Writes `test/fixtures/validation/r_mdp_pomdp_reference.json`.
# Layout note:
# - AdaptiveManagement.jl uses column-stochastic T[a][s', s], O[a][o, s], and R[a, s].
# - R `MDPtoolbox` uses row-stochastic P[[a]][s, s'] = t(T[a]) and R_mdp[s, a] = t(R).
# - R `pomdp` uses row-stochastic transition_prob[[a]][s, s'] = t(T[a]),
#   observation_prob[[a]][s', o] = t(O[a]), and reward(a, s) (signal_of = :next).

suppressPackageStartupMessages({
  library(MDPtoolbox)
  library(pomdp)
  library(jsonlite)
})

# Locate package root regardless of cwd
args_all <- commandArgs(trailingOnly = FALSE)
file_arg <- grep("^--file=", args_all, value = TRUE)
script_dir <- if (length(file_arg) > 0) {
  dirname(normalizePath(sub("^--file=", "", file_arg[1])))
} else {
  getwd()
}
root_dir <- normalizePath(file.path(script_dir, ".."))
out_dir <- file.path(root_dir, "test", "fixtures", "validation")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
out_path <- file.path(out_dir, "r_mdp_pomdp_reference.json")

# Helper: evaluate a pomdp solution's alpha-vector matrix at a belief vector b
eval_alpha <- function(alpha_mat, b) {
  as.numeric(max(alpha_mat %*% b))
}

# Helper: convert column-stochastic transition matrix list (AM layout) -> MDPtoolbox P list
am_to_mdptoolbox_P <- function(T_list) {
  lapply(T_list, t)
}

# ==============================================================================
# 1. MDPs via MDPtoolbox
# ==============================================================================

# 1a. Marescot et al. (2013)-style 4-state, 4-action conservation MDP
marescot_T <- list(
  do_nothing = matrix(c(
    1.00, 0.32, 0.05, 0.00,
    0.00, 0.56, 0.35, 0.10,
    0.00, 0.12, 0.48, 0.35,
    0.00, 0.00, 0.12, 0.55
  ), nrow = 4, byrow = TRUE),
  habitat_restoration = matrix(c(
    1.00, 0.14, 0.02, 0.00,
    0.00, 0.44, 0.18, 0.04,
    0.00, 0.32, 0.52, 0.24,
    0.00, 0.10, 0.28, 0.72
  ), nrow = 4, byrow = TRUE),
  predator_control = matrix(c(
    1.00, 0.10, 0.01, 0.00,
    0.00, 0.40, 0.14, 0.03,
    0.00, 0.36, 0.50, 0.20,
    0.00, 0.14, 0.35, 0.77
  ), nrow = 4, byrow = TRUE),
  intensive_management = matrix(c(
    1.00, 0.03, 0.00, 0.00,
    0.00, 0.22, 0.05, 0.01,
    0.00, 0.45, 0.38, 0.12,
    0.00, 0.30, 0.57, 0.87
  ), nrow = 4, byrow = TRUE)
)
# R_am[a, s]: rows = actions, cols = states
marescot_R_am <- matrix(c(
    0.0,  25.0,  70.0, 120.0,
  -15.0,  10.0,  55.0, 105.0,
  -24.0,   1.0,  46.0,  96.0,
  -45.0, -20.0,  25.0,  75.0
), nrow = 4, byrow = TRUE)
marescot_P <- am_to_mdptoolbox_P(marescot_T)
marescot_R <- t(marescot_R_am)

m_vi <- mdp_value_iteration(marescot_P, marescot_R, discount = 0.95, epsilon = 1e-12, max_iter = 20000)
m_pi <- mdp_policy_iteration(marescot_P, marescot_R, discount = 0.95)
m_fh10 <- mdp_finite_horizon(marescot_P, marescot_R, discount = 0.95, N = 10)
m_fh25 <- mdp_finite_horizon(marescot_P, marescot_R, discount = 0.95, N = 25)

# 1b. 5-state, 3-action stochastic fishery harvest MDP
fish_T <- list(
  closed = matrix(c(
    1.00, 0.10, 0.00, 0.00, 0.00,
    0.00, 0.45, 0.10, 0.00, 0.00,
    0.00, 0.35, 0.40, 0.10, 0.00,
    0.00, 0.10, 0.40, 0.50, 0.15,
    0.00, 0.00, 0.10, 0.40, 0.85
  ), nrow = 5, byrow = TRUE),
  moderate = matrix(c(
    1.00, 0.20, 0.02, 0.00, 0.00,
    0.00, 0.50, 0.20, 0.05, 0.00,
    0.00, 0.25, 0.48, 0.25, 0.05,
    0.00, 0.05, 0.25, 0.50, 0.35,
    0.00, 0.00, 0.05, 0.20, 0.60
  ), nrow = 5, byrow = TRUE),
  heavy = matrix(c(
    1.00, 0.45, 0.15, 0.03, 0.00,
    0.00, 0.40, 0.40, 0.17, 0.05,
    0.00, 0.15, 0.35, 0.45, 0.25,
    0.00, 0.00, 0.10, 0.30, 0.45,
    0.00, 0.00, 0.00, 0.05, 0.25
  ), nrow = 5, byrow = TRUE)
)
fish_R_am <- matrix(c(
  0.0,  0.0,  0.0,  0.0,  0.0,
  0.0,  4.0, 12.0, 22.0, 30.0,
  0.0,  7.0, 20.0, 36.0, 50.0
), nrow = 3, byrow = TRUE)
fish_P <- am_to_mdptoolbox_P(fish_T)
fish_R <- t(fish_R_am)

f_vi <- mdp_value_iteration(fish_P, fish_R, discount = 0.90, epsilon = 1e-12, max_iter = 20000)
f_pi <- mdp_policy_iteration(fish_P, fish_R, discount = 0.90)
f_fh15 <- mdp_finite_horizon(fish_P, fish_R, discount = 0.90, N = 15)

# 1c. Chadès 2008 underlying fully-observed MDP (gamma = 0.95 & H = 30 undiscounted)
V_t <- 175133.0
Cm_t <- 18784.0
Cs_t <- 10840.0
qu_t <- 0.1
qm_t <- 0.05816
dies <- function(q) matrix(c(1 - q, 0, q, 1), nrow = 2, byrow = TRUE)
chades_T <- list(nothing = dies(qu_t), manage = dies(qm_t), survey = dies(qu_t))
chades_R_am <- matrix(c(
  V_t,        0.0,
  V_t - Cm_t, -Cm_t,
  V_t - Cs_t, -Cs_t
), nrow = 3, byrow = TRUE)
chades_P <- am_to_mdptoolbox_P(chades_T)
chades_R <- t(chades_R_am)

c_vi <- mdp_value_iteration(chades_P, chades_R, discount = 0.95, epsilon = 1e-10, max_iter = 20000)
c_pi <- mdp_policy_iteration(chades_P, chades_R, discount = 0.95)
c_fh30 <- mdp_finite_horizon(chades_P, chades_R, discount = 1.0, N = 30)

# ==============================================================================
# 2. POMDPs via R `pomdp` (`pomdp-solve` 5.3)
# ==============================================================================

# 2a. Chadès et al. (2008) discounted Sumatran tiger (gamma = 0.95)
dp_t <- 0.01
ds_t <- 0.78193
looks <- function(d) matrix(c(1 - d, 1.0, d, 0.0), nrow = 2, byrow = TRUE)
chades_O <- list(nothing = looks(dp_t), manage = looks(dp_t), survey = looks(ds_t))

chades_pomdp_model <- POMDP(
  name = "chades2008_tiger_disc",
  discount = 0.95,
  states = c("extant", "extinct"),
  actions = c("nothing", "manage", "survey"),
  observations = c("absent", "present"),
  transition_prob = lapply(chades_T, t),
  observation_prob = lapply(chades_O, t),
  reward = rbind(
    R_("nothing", "extant",  "*", "*", V_t),
    R_("nothing", "extinct", "*", "*", 0.0),
    R_("manage",  "extant",  "*", "*", V_t - Cm_t),
    R_("manage",  "extinct", "*", "*", -Cm_t),
    R_("survey",  "extant",  "*", "*", V_t - Cs_t),
    R_("survey",  "extinct", "*", "*", -Cs_t)
  ),
  start = c(1.0, 0.0)
)

sol_chades_grid <- solve_POMDP(chades_pomdp_model, method = "grid",
                               parameter = list(fg_points = 100), timeout = 30)
sol_chades_exact <- solve_POMDP(chades_pomdp_model, method = "incprune",
                                parameter = list(epsilon = 1e-2), timeout = 30)
chades_test_beliefs <- list(
  c(1.0, 0.0),
  c(0.8, 0.2),
  c(0.5, 0.5),
  c(0.2, 0.8),
  c(0.0, 1.0)
)
chades_alpha_exact <- sol_chades_exact$solution$alpha[[1]]
chades_alpha_grid <- sol_chades_grid$solution$alpha[[1]]
chades_vals_exact <- sapply(chades_test_beliefs, function(b) eval_alpha(chades_alpha_exact, b))
chades_vals_grid <- sapply(chades_test_beliefs, function(b) eval_alpha(chades_alpha_grid, b))

# 2b. Chadès et al. (2008) finite horizon H = 10, discount = 1.0 (exact incprune)
sol_chades_h10 <- solve_POMDP(chades_pomdp_model, horizon = 10, discount = 1.0,
                              method = "incprune", timeout = 30)
chades_h10_alpha <- sol_chades_h10$solution$alpha[[1]]
chades_h10_vals <- sapply(chades_test_beliefs, function(b) eval_alpha(chades_h10_alpha, b))

# 2c. 4-state, 3-action, 4-observation 2-patch cryptic metapopulation POMDP (gamma = 0.85)
bits2 <- list(c(0, 0), c(0, 1), c(1, 0), c(1, 1))
mp2_names <- c("p00", "p01", "p10", "p11")
mp2_obs <- c("o00", "o01", "o10", "o11")

build_mp2_T <- function(e1, e2, col) {
  Tmat <- matrix(0.0, nrow = 4, ncol = 4)
  for (j in 1:4) {
    s <- bits2[[j]]
    p1 <- if (s[1] == 1) 1 - e1 else if (s[2] == 1) col else 0.0
    p2 <- if (s[2] == 1) 1 - e2 else if (s[1] == 1) col else 0.0
    for (i in 1:4) {
      sp <- bits2[[i]]
      Tmat[i, j] <- (if (sp[1] == 1) p1 else 1 - p1) * (if (sp[2] == 1) p2 else 1 - p2)
    }
  }
  Tmat
}

build_mp2_O <- function(d1, d2) {
  Omat <- matrix(0.0, nrow = 4, ncol = 4)
  for (j in 1:4) {
    s <- bits2[[j]]
    for (i in 1:4) {
      o <- bits2[[i]]
      p1 <- if (s[1] == 0) as.numeric(o[1] == 0) else if (o[1] == 1) d1 else 1 - d1
      p2 <- if (s[2] == 0) as.numeric(o[2] == 0) else if (o[2] == 1) d2 else 1 - d2
      Omat[i, j] <- p1 * p2
    }
  }
  Omat
}

mp2_T <- list(
  do_nothing = build_mp2_T(0.20, 0.25, 0.25),
  manage_p1  = build_mp2_T(0.05, 0.25, 0.35),
  survey     = build_mp2_T(0.20, 0.25, 0.25)
)
mp2_O <- list(
  do_nothing = build_mp2_O(0.15, 0.15),
  manage_p1  = build_mp2_O(0.15, 0.15),
  survey     = build_mp2_O(0.90, 0.85)
)
mp2_R_am <- matrix(c(
   0.0, 10.0, 12.0, 22.0,
  -3.5,  6.5,  8.5, 18.5,
  -2.0,  8.0, 10.0, 20.0
), nrow = 3, byrow = TRUE)

rew_rows <- list()
act_names <- c("do_nothing", "manage_p1", "survey")
idx_r <- 1
for (a in 1:3) {
  for (s in 1:4) {
    rew_rows[[idx_r]] <- R_(act_names[a], mp2_names[s], "*", "*", mp2_R_am[a, s])
    idx_r <- idx_r + 1
  }
}

mp2_model <- POMDP(
  name = "twopatch_cryptic_metapop",
  discount = 0.85,
  states = mp2_names,
  actions = act_names,
  observations = mp2_obs,
  transition_prob = lapply(mp2_T, t),
  observation_prob = lapply(mp2_O, t),
  reward = do.call(rbind, rew_rows),
  start = c(0.25, 0.25, 0.25, 0.25)
)

sol_mp2_grid <- solve_POMDP(mp2_model, method = "grid",
                            parameter = list(fg_points = 150), timeout = 30)
sol_mp2_fh4 <- solve_POMDP(mp2_model, horizon = 4, method = "incprune", timeout = 30)
mp2_test_beliefs <- list(
  c(0.25, 0.25, 0.25, 0.25),
  c(0.10, 0.20, 0.30, 0.40),
  c(0.00, 0.00, 0.00, 1.00),
  c(0.40, 0.30, 0.20, 0.10)
)
mp2_alpha_grid <- sol_mp2_grid$solution$alpha[[1]]
mp2_alpha_fh4 <- sol_mp2_fh4$solution$alpha[[1]]
mp2_vals_grid <- sapply(mp2_test_beliefs, function(b) eval_alpha(mp2_alpha_grid, b))
mp2_vals_fh4 <- sapply(mp2_test_beliefs, function(b) eval_alpha(mp2_alpha_fh4, b))

# 2d. Textbook Cassandra Tiger POMDP (gamma = 0.75, built from published parameters)
cas_T <- list(
  listen     = matrix(c(1, 0, 0, 1), nrow = 2, byrow = TRUE),
  open_left  = matrix(c(0.5, 0.5, 0.5, 0.5), nrow = 2, byrow = TRUE),
  open_right = matrix(c(0.5, 0.5, 0.5, 0.5), nrow = 2, byrow = TRUE)
)
cas_O <- list(
  listen     = matrix(c(0.85, 0.15, 0.15, 0.85), nrow = 2, byrow = TRUE),
  open_left  = matrix(c(0.5, 0.5, 0.5, 0.5), nrow = 2, byrow = TRUE),
  open_right = matrix(c(0.5, 0.5, 0.5, 0.5), nrow = 2, byrow = TRUE)
)
cas_model <- POMDP(
  name = "cassandra_tiger",
  discount = 0.75,
  states = c("tiger_left", "tiger_right"),
  actions = c("listen", "open_left", "open_right"),
  observations = c("hear_left", "hear_right"),
  transition_prob = lapply(cas_T, t),
  observation_prob = lapply(cas_O, t),
  reward = rbind(
    R_("listen",     "*",           "*", "*", -1),
    R_("open_left",  "tiger_left",  "*", "*", -100),
    R_("open_left",  "tiger_right", "*", "*", 10),
    R_("open_right", "tiger_left",  "*", "*", 10),
    R_("open_right", "tiger_right", "*", "*", -100)
  ),
  start = c(0.5, 0.5)
)
sol_cas_exact <- solve_POMDP(cas_model, method = "incprune")
cas_beliefs <- list(c(0.5, 0.5), c(0.85, 0.15), c(0.95, 0.05), c(0.10, 0.90))
cas_vals_exact <- sapply(cas_beliefs, function(b) eval_alpha(sol_cas_exact$solution$alpha[[1]], b))

payload <- list(
  provenance = list(
    script = "validation/mdp_pomdp_reference.R",
    r_version = R.version.string,
    MDPtoolbox = as.character(packageVersion("MDPtoolbox")),
    pomdp = as.character(packageVersion("pomdp")),
    pomdpSolve = as.character(packageVersion("pomdpSolve")),
    jsonlite = as.character(packageVersion("jsonlite")),
    note = "All matrices defined from scratch in script; R packages invoked only as numerical reference oracles."
  ),
  mdps = list(
    marescot_conservation = list(
      discount = 0.95,
      vi_values = as.numeric(m_vi$V),
      vi_policy = as.integer(m_vi$policy),
      pi_values = as.numeric(m_pi$V),
      pi_policy = as.integer(m_pi$policy),
      fh10_values_t1 = as.numeric(m_fh10$V[, 1]),
      fh10_policy_t1 = as.integer(m_fh10$policy[, 1]),
      fh25_values_t1 = as.numeric(m_fh25$V[, 1]),
      fh25_policy_t1 = as.integer(m_fh25$policy[, 1])
    ),
    stochastic_fishery = list(
      discount = 0.90,
      vi_values = as.numeric(f_vi$V),
      vi_policy = as.integer(f_vi$policy),
      pi_values = as.numeric(f_pi$V),
      pi_policy = as.integer(f_pi$policy),
      fh15_values_t1 = as.numeric(f_fh15$V[, 1]),
      fh15_policy_t1 = as.integer(f_fh15$policy[, 1])
    ),
    chades_underlying_mdp = list(
      discount = 0.95,
      vi_values = as.numeric(c_vi$V),
      vi_policy = as.integer(c_vi$policy),
      pi_values = as.numeric(c_pi$V),
      pi_policy = as.integer(c_pi$policy),
      fh30_undiscounted_values_t1 = as.numeric(c_fh30$V[, 1]),
      fh30_undiscounted_policy_t1 = as.integer(c_fh30$policy[, 1])
    )
  ),
  pomdps = list(
    chades2008_discounted = list(
      discount = 0.95,
      beliefs = chades_test_beliefs,
      exact_incprune_values = as.numeric(chades_vals_exact),
      grid_values = as.numeric(chades_vals_grid),
      incprune_converged = isTRUE(sol_chades_exact$solution$converged),
      incprune_n_alpha = nrow(chades_alpha_exact)
    ),
    chades2008_finite_h10 = list(
      horizon = 10L,
      discount = 1.0,
      beliefs = chades_test_beliefs,
      exact_incprune_values = as.numeric(chades_h10_vals),
      incprune_n_alpha = nrow(chades_h10_alpha)
    ),
    twopatch_metapop = list(
      discount = 0.85,
      beliefs = mp2_test_beliefs,
      grid_values = as.numeric(mp2_vals_grid),
      grid_converged = isTRUE(sol_mp2_grid$solution$converged),
      grid_n_alpha = nrow(mp2_alpha_grid),
      fh4_exact_incprune_values = as.numeric(mp2_vals_fh4),
      fh4_n_alpha = nrow(mp2_alpha_fh4)
    ),
    cassandra_tiger = list(
      discount = 0.75,
      beliefs = cas_beliefs,
      exact_incprune_values = as.numeric(cas_vals_exact),
      incprune_converged = isTRUE(sol_cas_exact$solution$converged),
      incprune_n_alpha = nrow(sol_cas_exact$solution$alpha[[1]])
    )
  )
)

write_json(payload, out_path, auto_unbox = TRUE, digits = 12, pretty = TRUE)
cat("Wrote", out_path, "\n")
cat("  Marescot PI V:", round(m_pi$V, 4), "\n")
cat("  Fishery  PI V:", round(f_pi$V, 4), "\n")
cat("  Chades disc incprune V([1,0]):", sprintf("%.6f", chades_vals_exact[1]), "\n")
cat("  Chades H=10 incprune V([1,0]):", sprintf("%.6f", chades_h10_vals[1]), "\n")
cat("  2-patch metapop grid V(uniform):", sprintf("%.6f", mp2_vals_grid[1]),
    " | H=4 exact:", sprintf("%.6f", mp2_vals_fh4[1]), "\n")
cat("  Cassandra tiger incprune V([0.5,0.5]):", sprintf("%.6f", cas_vals_exact[1]), "\n")
