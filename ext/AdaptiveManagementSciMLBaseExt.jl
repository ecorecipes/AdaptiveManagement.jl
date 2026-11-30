"""
    AdaptiveManagementSciMLBaseExt

Bridge between `AdaptiveManagement.jl` and `SciMLBase.jl`:

- Wraps any `SciMLBase.ODEProblem`, `SciMLBase.SDEProblem`, or custom
  `SciMLBase.AbstractSciMLProblem` as a discrete-step [`OperatingModel`](@ref) for
  closed-loop Management Strategy Evaluation ([`run_mse`](@ref)) and as discrete-time
  dynamics for [`EcologicalMPC`](@ref).
- Uses `SciMLBase.solve(step_prob, alg)` whenever an algorithm `alg` (or a custom
  `AbstractSciMLProblem`) is provided, and includes a built-in RK4 (`ODEProblem`) and
  seeded Euler–Maruyama (`SDEProblem`) integrator when `alg === nothing`, so ecological
  ODE/SDE models work even with lightweight `SciMLBase` alone.
"""
module AdaptiveManagementSciMLBaseExt

using AdaptiveManagement: AdaptiveManagement, EcologicalMPC, OperatingModel
using Random: AbstractRNG
using SciMLBase: SciMLBase

function _eval_rhs(f, u, p, t, is_iip::Bool)
    if is_iip
        du = similar(u)
        f(du, u, p, t)
        return du
    end
    return f(u, p, t)
end

function _rk4_integrate(prob::SciMLBase.ODEProblem, u0, p, dt::Float64, n_substeps::Int)
    h = dt / n_substeps
    is_iip = SciMLBase.isinplace(prob)
    f = prob.f
    u = u0 isa AbstractArray ? copy(float.(u0)) : Float64(u0)
    t = 0.0
    for _ in 1:n_substeps
        k1 = _eval_rhs(f, u, p, t, is_iip)
        k2 = _eval_rhs(f, u .+ (0.5 * h) .* k1, p, t + 0.5 * h, is_iip)
        k3 = _eval_rhs(f, u .+ (0.5 * h) .* k2, p, t + 0.5 * h, is_iip)
        k4 = _eval_rhs(f, u .+ h .* k3, p, t + h, is_iip)
        u = u .+ (h / 6.0) .* (k1 .+ 2.0 .* k2 .+ 2.0 .* k3 .+ k4)
        t += h
    end
    return u
end

function _em_integrate(prob::SciMLBase.SDEProblem, u0, p, dt::Float64, n_substeps::Int,
                       rng::AbstractRNG)
    h = dt / n_substeps
    sqh = sqrt(h)
    is_iip = SciMLBase.isinplace(prob)
    f = prob.f
    g = prob.g
    u = u0 isa AbstractArray ? copy(float.(u0)) : Float64(u0)
    t = 0.0
    for _ in 1:n_substeps
        drift = _eval_rhs(f, u, p, t, is_iip)
        diff = _eval_rhs(g, u, p, t, is_iip)
        if u isa AbstractArray
            dW = sqh .* randn(rng, size(u)...)
            u = max.(0.0, u .+ h .* drift .+ diff .* dW)
        else
            dW = sqh * randn(rng)
            u = max(0.0, u + h * drift + diff * dW)
        end
        t += h
    end
    return u
end

function _set_param(p::NamedTuple, key::Symbol, val)
    return merge(p, NamedTuple{(key,)}((val,)))
end
function _set_param(p::AbstractDict, key::Symbol, val)
    q = copy(p)
    q[keytype(q) === String ? string(key) : key] = val
    return q
end

function _pulse_remove(state, catch_val::Float64)
    if state isa Real
        return max(0.0, Float64(state) - catch_val)
    end
    tot = sum(state)
    tot <= 1e-15 && return zeros(Float64, size(state))
    frac = clamp(1.0 - catch_val / tot, 0.0, 1.0)
    return float.(state) .* frac
end

struct _SciMLStepper{P<:SciMLBase.AbstractSciMLProblem,A,HF}
    prob::P
    dt::Float64
    harvest_param::Union{Nothing,Symbol}
    harvest_fn::HF
    alg::A
    n_substeps::Int
end

function (s::_SciMLStepper)(state, realized_catch::Float64, p, rng::AbstractRNG)
    eff_p = p === nothing ? s.prob.p : p
    u_start = state
    step_prob = if s.harvest_fn !== nothing
        s.harvest_fn(s.prob, u_start, realized_catch, eff_p, s.dt)
    elseif s.harvest_param !== nothing
        new_p = _set_param(eff_p, s.harvest_param, realized_catch)
        SciMLBase.remake(s.prob; u0=u_start, tspan=(0.0, s.dt), p=new_p)
    else
        u_post = _pulse_remove(u_start, realized_catch)
        SciMLBase.remake(s.prob; u0=u_post, tspan=(0.0, s.dt), p=eff_p)
    end
    if s.alg !== nothing
        sol = step_prob isa SciMLBase.SDEProblem ?
              SciMLBase.solve(step_prob, s.alg; seed=rand(rng, UInt64)) :
              SciMLBase.solve(step_prob, s.alg)
        return sol.u[end]
    elseif step_prob isa SciMLBase.ODEProblem
        return _rk4_integrate(step_prob, step_prob.u0, step_prob.p, s.dt, s.n_substeps)
    elseif step_prob isa SciMLBase.SDEProblem
        return _em_integrate(step_prob, step_prob.u0, step_prob.p, s.dt, s.n_substeps, rng)
    else
        sol = hasproperty(step_prob, :seed) ?
              SciMLBase.solve(step_prob; seed=rand(rng, UInt64)) :
              SciMLBase.solve(step_prob)
        return sol.u[end]
    end
end

function AdaptiveManagement.OperatingModel(prob::SciMLBase.AbstractSciMLProblem;
                                           name::Symbol=:sciml_om, dt::Real=1.0,
                                           harvest_param::Union{Nothing,Symbol}=nothing,
                                           harvest_fn=nothing, alg=nothing,
                                           n_substeps::Integer=10, params=nothing,
                                           model_weights=nothing, b_msy::Real=1.0,
                                           b_lim::Real=0.2,
                                           collapse_threshold::Real=0.1 * Float64(b_msy),
                                           biomass_fn=nothing)
    dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
    n_substeps >= 1 ||
        throw(ArgumentError("n_substeps must be at least 1, got $n_substeps"))
    stepper = _SciMLStepper(prob, Float64(dt), harvest_param, harvest_fn, alg,
                            Int(n_substeps))
    p_use = params === nothing ? prob.p : params
    return OperatingModel(; name, step=stepper, initial_state=deepcopy(prob.u0),
                          params=p_use, model_weights, b_msy, b_lim, collapse_threshold,
                          biomass_fn)
end

struct _SciMLDeterministicDynamics{P<:SciMLBase.ODEProblem,A,HF}
    prob::P
    dt::Float64
    harvest_param::Union{Nothing,Symbol}
    harvest_fn::HF
    alg::A
    n_substeps::Int
end

function (d::_SciMLDeterministicDynamics)(x, u)
    uf = Float64(u)
    step_prob = if d.harvest_fn !== nothing
        d.harvest_fn(d.prob, x, uf, d.prob.p, d.dt)
    elseif d.harvest_param !== nothing
        new_p = _set_param(d.prob.p, d.harvest_param, uf)
        SciMLBase.remake(d.prob; u0=x, tspan=(0.0, d.dt), p=new_p)
    else
        u_post = _pulse_remove(x, uf)
        SciMLBase.remake(d.prob; u0=u_post, tspan=(0.0, d.dt), p=d.prob.p)
    end
    if d.alg !== nothing
        return SciMLBase.solve(step_prob, d.alg).u[end]
    end
    return _rk4_integrate(step_prob, step_prob.u0, step_prob.p, d.dt, d.n_substeps)
end

function AdaptiveManagement.EcologicalMPC(prob::SciMLBase.ODEProblem; dt::Real=1.0,
                                          harvest_param::Union{Nothing,Symbol}=nothing,
                                          harvest_fn=nothing, alg=nothing,
                                          n_substeps::Integer=10, kwargs...)
    dt > 0 || throw(ArgumentError("dt must be positive, got $dt"))
    dyn = _SciMLDeterministicDynamics(prob, Float64(dt), harvest_param, harvest_fn, alg,
                                      Int(n_substeps))
    return EcologicalMPC(; dynamics=dyn, kwargs...)
end

end # module AdaptiveManagementSciMLBaseExt
