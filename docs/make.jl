using Documenter
using EcologicalInterfaces
using AdaptiveManagement

DocMeta.setdocmeta!(AdaptiveManagement, :DocTestSetup, :(using AdaptiveManagement);
                    recursive=true)

function tutorial_pages()
    dir = joinpath(@__DIR__, "src", "tutorials")
    isdir(dir) || return Pair{String,String}[]
    files = sort(filter(f -> endswith(f, ".md"), readdir(dir)))
    return map(files) do f
        title = f
        for line in eachline(joinpath(dir, f))
            m = match(r"^#\s+(.*)", line)
            if m !== nothing
                title = String(strip(m.captures[1]))
                break
            end
        end
        return title => "tutorials/" * f
    end
end

pages = Any["Home" => "index.md"]
tutorials = tutorial_pages()
in_field(field) = page -> occursin(Regex("/\\d+_" * field * "_"), "/" * last(page))
ecology = filter(in_field("ecology"), tutorials)
other = filter(p -> !(p in ecology), tutorials)
isempty(other) || push!(pages, "Tutorials" => other)
isempty(ecology) || push!(pages, "Case studies" => ecology)
append!(pages,
        Any["Categorical architecture" => "categorical.md",
            "API Reference" => ["MDPs and Constrained MDPs" => "api/mdp.md",
                                "POMDPs and Multi-Model Adaptive Management" => "api/pomdp.md",
                                "Continuous-State SDP and Real Options" => "api/continuous_and_options.md",
                                "MPC, Particle Filtering, HCRs and MSE" => "api/control_and_mse.md",
                                "Interfaces, Extensions and Exceptions" => "api/interfaces.md"]])

has_commit = success(pipeline(`git -C $(@__DIR__) rev-parse HEAD`; stderr=devnull,
                              stdout=devnull))
ei_dir = pkgdir(EcologicalInterfaces)
remote_kw = if has_commit
    ei_remotes = ei_dir === nothing ? Dict{String,Any}() :
                 Dict{String,Any}(ei_dir => (Remotes.GitHub("ecorecipes",
                                                            "EcologicalInterfaces.jl"),
                                             "main"))
    (; repo=Remotes.GitHub("ecorecipes", "AdaptiveManagement.jl"), remotes=ei_remotes)
else
    (; remotes=nothing)
end

# Strict build: no `warnonly`, so any missing docstring, broken `@ref`, or failing doctest
# fails the build.
makedocs(; remote_kw..., modules=[AdaptiveManagement, EcologicalInterfaces],
         checkdocs_ignored_modules=[EcologicalInterfaces],
         sitename="AdaptiveManagement.jl", authors="Simon Frost",
         format=Documenter.HTML(; prettyurls=get(ENV, "CI", "false") == "true",
                                canonical="https://ecorecipes.github.io/AdaptiveManagement.jl",
                                repolink="https://github.com/ecorecipes/AdaptiveManagement.jl",
                                edit_link="main"), pages=pages)

"--no-deploy" in ARGS ||
    deploydocs(; repo="github.com/ecorecipes/AdaptiveManagement.jl.git", devbranch="main")
