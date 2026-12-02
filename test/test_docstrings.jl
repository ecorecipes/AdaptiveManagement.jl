function _owned_undocumented(M; allow = Symbol[])
    return filter(
        n -> Base.which(M, n) === M && n ∉ allow,
        Base.Docs.undocumented_names(M)
    )
end

@testset "docstrings, reserved names, and zero Core.Box" begin
    @test isempty(_owned_undocumented(AdaptiveManagement))
    @test length(names(AdaptiveManagement)) > 50
    for reserved in (
            :regret, :regrets, :compose, :otimes, :id, :mcopy, :delete, :braid,
            :dom, :codom,
        )
        @test reserved ∉ names(AdaptiveManagement)
        @test !isdefined(AdaptiveManagement, reserved)
    end

    boxed = String[]
    for name in names(AdaptiveManagement; all = true)
        isdefined(AdaptiveManagement, name) || continue
        f = getfield(AdaptiveManagement, name)
        f isa Function || continue
        for method in methods(f)
            method.module === AdaptiveManagement || continue
            code = try
                Base.uncompressed_ir(method)
            catch
                continue
            end
            for statement in code.code
                statement isa Expr && statement.head === :(=) || continue
                target = statement.args[1]
                target isa Core.SlotNumber || continue
                occursin("Core.Box", string(statement.args[2])) || continue
                push!(
                    boxed,
                    string(
                        method.name, " (", basename(string(method.file)), ":",
                        method.line, "): ", code.slotnames[target.id]
                    )
                )
            end
        end
    end
    @test isempty(unique(boxed))
    isempty(boxed) || foreach(println, sort(unique(boxed)))
end
