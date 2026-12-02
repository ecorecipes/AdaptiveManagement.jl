using JET
using AdaptiveManagement
using Test

@testset "JET static analysis" begin
    JET.test_package(AdaptiveManagement; target_modules = (AdaptiveManagement,), toplevel_logger = nothing)
end
