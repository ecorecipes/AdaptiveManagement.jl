using Test
using AdaptiveManagement

@testset "AdaptiveManagement.jl" begin
    # Test MissingAdaptiveExtensionError before loading optional extensions
    @testset "extension stubs before loading optional packages" begin
        mdp = EcologicalMDP([:a, :b], [:act], [[1.0 0.0; 0.0 1.0]], [1.0 0.0]; discount = 0.9)
        pomdp = EcologicalPOMDP(mdp, [:o1, :o2], [0.9 0.1; 0.1 0.9])
        am = AdaptiveModelPOMDP((; m1 = mdp, m2 = mdp))
        b_am = joint_belief(am, :a, [0.5, 0.5])
        @test_throws MissingAdaptiveExtensionError to_decision_analysis(pomdp, [0.5, 0.5])
        @test_throws MissingAdaptiveExtensionError dynamic_evpi(am, b_am)
        @test_throws MissingAdaptiveExtensionError value_of_probing(am, b_am)
        @test_throws MissingAdaptiveExtensionError static_vs_dynamic_voi(am, b_am)
        @test_throws MissingAdaptiveExtensionError as_pomdps_mdp(mdp)
        @test_throws MissingAdaptiveExtensionError as_pomdps_pomdp(pomdp)
    end

    include("test_aqua.jl")
    include("test_jet.jl")
    include("test_docstrings.jl")
    include("test_mdp.jl")
    include("test_guardrailed_control.jl")
    include("test_pomdp.jl")
    include("test_continuous_sdp.jl")
    include("test_mpc_hcr_mse.jl")
    include("test_real_options.jl")
    include("test_extensions.jl")
    include("test_algebraic_laws.jl")
    include("test_validation.jl")
end
