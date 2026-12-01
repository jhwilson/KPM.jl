# Docs build script for Documenter.jl
push!(LOAD_PATH, joinpath(@__DIR__, "..", "src"))
using KPM
using Documenter

makedocs(
    sitename = "KPM",
    modules = [KPM],
    pages = ["Home" => "index.md", "Development roadmap" => "development-roadmap.md"],
    build = joinpath("build", "dev"),
    # only KPM.PUBLIC_NAMES is published; internal docstrings stay out
    checkdocs = :none,
    # single-page docs: the BdG/pairing-channel API pushed index.html past
    # Documenter's 200 KiB default
    format = Documenter.HTML(size_threshold = 500 * 2^10, size_threshold_warn = 300 * 2^10),
)

# checkdocs cannot select a `public`-but-unexported list on Julia 1.10, so
# compare the published docstring anchors with the list directly.
let html = read(joinpath(@__DIR__, "build", "dev", "index.html"), String)
    published = Set(m[1] for m in eachmatch(r"id=\"KPM\.([^\"-]+)", html))
    expected = Set(string.(KPM.PUBLIC_NAMES))
    published == expected || error(
        "docs and KPM.PUBLIC_NAMES disagree: unpublished $(collect(setdiff(expected, published))), " *
        "not public $(collect(setdiff(published, expected)))",
    )
end
