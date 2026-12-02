# Shared presentation helpers for the vignettes: plot defaults, and a small Markdown
# table for summaries assembled by hand. Package objects display themselves.
# Nothing here computes a result; every number comes from AdaptiveManagement.

using Markdown: Markdown
using Plots: Plots

ENV["GKSwstype"] = get(ENV, "GKSwstype", "100")   # GR without a display
Plots.default(;
    size = (640, 380), dpi = 200, legend = :outertopright, framestyle = :box,
    titlefontsize = 11, guidefontsize = 10, tickfontsize = 9, legendfontsize = 9,
    left_margin = 4Plots.mm, bottom_margin = 4Plots.mm, linewidth = 2
)

"""
    fmt(x; digits=2)

Format a value as a Markdown table cell.
"""
fmt(x::Bool; digits = 2) = x ? "yes" : "-"
fmt(x::Integer; digits = 2) = string(x)
function fmt(x::Rational; digits = 2)
    return isone(denominator(x)) ? string(numerator(x)) : fmt(Float64(x); digits)
end
function fmt(x::AbstractFloat; digits = 2)
    isfinite(x) || return string(x)
    r = round(x; digits)
    return r == round(r) && abs(r) < 1.0e15 ? string(Int(round(r))) : string(r)
end
fmt(x::Symbol; digits = 2) = "`" * String(x) * "`"
fmt(x::AbstractVector{Symbol}; digits = 2) = isempty(x) ? "none" : join(fmt.(x), ", ")
fmt(::Nothing; digits = 2) = "none"
fmt(x; digits = 2) = string(x)

"""
    md_table(header, rows; digits=2)

A Markdown table from a header (a vector) and rows (a vector of vectors).
"""
function md_table(header, rows; digits = 2)
    cell(x) = x isa AbstractString ? x : fmt(x; digits)
    io = IOBuffer()
    println(io, "| ", join(cell.(header), " | "), " |")
    println(io, "|:--", repeat("|--:", length(header) - 1), "|")
    for r in rows
        println(io, "| ", join(cell.(r), " | "), " |")
    end
    return Markdown.parse(String(take!(io)))
end

"""
    png_figure(plot)

Wrap a plot so that it is written as a PNG image and nothing else.
"""
struct PNGFigure{P}
    plot::P
end
png_figure(plot) = PNGFigure(plot)
Base.show(io::IO, m::MIME"image/png", f::PNGFigure) = show(io, m, f.plot)
Base.show(io::IO, ::MIME"text/plain", ::PNGFigure) = print(io, "figure")
