# Exceptions of AdaptiveManagement.
# Every exception the package defines lives in this file, carries structured context,
# defines `Base.showerror`, and subtypes `AdaptiveManagementError`.
# Library code never calls bare `error(...)`; invalid scalar/keyword arguments raise
# `ArgumentError`.

"""
    AdaptiveManagementError

Abstract supertype of every exception defined by AdaptiveManagement:
[`MDPDomainError`](@ref), [`POMDPDomainError`](@ref), [`ConvergenceError`](@ref), and
[`MissingAdaptiveExtensionError`](@ref). Invalid scalar arguments and keywords raise
`Base.ArgumentError` instead.
"""
abstract type AdaptiveManagementError <: Exception end

"""
    MDPDomainError(msg)

Thrown when an [`EcologicalMDP`](@ref) or [`ConstrainedMDP`](@ref) violates its domain
invariants: mismatched dimensions, duplicate state or action labels, a transition matrix
that is not column-stochastic, non-finite rewards, an invalid discount factor for an
infinite-horizon solver, an unknown baseline action, or an infeasible constrained MDP.
"""
struct MDPDomainError <: AdaptiveManagementError
    msg::String
end

function Base.showerror(io::IO, e::MDPDomainError)
    return print(io, "MDPDomainError: ", e.msg)
end

"""
    POMDPDomainError(msg)

Thrown when an [`EcologicalPOMDP`](@ref), [`AdaptiveModelPOMDP`](@ref), belief vector, or
[`ParticleBeliefFilter`](@ref) violates its domain invariants: an observation kernel that
is not column-stochastic, mismatched observation or state dimensions, an invalid
`signal_of` convention, a belief that does not lie on the probability simplex, incompatible
competing models, impossible particle-filter evidence (all particles have zero likelihood),
or a non-finite (`NaN` / `+Inf`) observation log-likelihood.
"""
struct POMDPDomainError <: AdaptiveManagementError
    msg::String
end

function Base.showerror(io::IO, e::POMDPDomainError)
    return print(io, "POMDPDomainError: ", e.msg)
end

"""
    ConvergenceError(algorithm, iterations, residual, tol, msg)

Thrown when an iterative solver (`value_iteration`, `policy_iteration`, `solve_pbvi`,
`solve_perseus`, `solve_sarsop`, `solve_continuous_sdp`, or `solve_optimal_stopping`)
fails to meet its convergence tolerance `tol` within `iterations` iterations when `strict = true`.
"""
struct ConvergenceError <: AdaptiveManagementError
    algorithm::Symbol
    iterations::Int
    residual::Float64
    tol::Float64
    msg::String
end

function Base.showerror(io::IO, e::ConvergenceError)
    return print(
        io, "ConvergenceError (", e.algorithm, "): ", e.msg, " (iterations=",
        e.iterations, ", residual=", e.residual, ", tol=", e.tol, ")"
    )
end

"""
    MissingAdaptiveExtensionError(method, package)

Thrown when an extension-backed function is called before the weak dependency `package`
has been loaded (for example `to_decision_analysis` before `using DecisionAnalysis`).
"""
struct MissingAdaptiveExtensionError <: AdaptiveManagementError
    method::Symbol
    package::Symbol
end

function Base.showerror(io::IO, e::MissingAdaptiveExtensionError)
    return print(
        io, "MissingAdaptiveExtensionError: ", e.method, " requires ", e.package,
        "; load it with `using ", e.package, "` first"
    )
end
