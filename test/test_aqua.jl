using Aqua: Aqua

@testset "Aqua and ADR 0009 hygiene" begin
    Aqua.test_all(AdaptiveManagement)
    # ADR 0009: strictly Catlab-free core (no Catlab, GATlab, or ACSets loaded or in Project.toml)
    proj = read(joinpath(@__DIR__, "..", "Project.toml"), String)
    for forbidden in ("Catlab", "GATlab", "ACSets")
        @test !occursin(forbidden, proj)
        @test !any(id -> id.name == forbidden, keys(Base.loaded_modules))
    end
end
