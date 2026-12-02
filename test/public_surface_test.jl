using Test
using KPM

@testset "public surface" begin
    names_public = collect(KPM.PUBLIC_NAMES)
    @test allunique(names_public)
    documented = Set(binding.var for binding in keys(Docs.meta(KPM)))
    for name in names_public
        @test isdefined(KPM, name)
        @test name in documented
    end
    # names(KPM) lists exports on 1.10 and exports plus public names from 1.11
    @static if VERSION >= v"1.11"
        @test Set(names(KPM)) == Set(vcat(names_public, :KPM))
        @test !any(name -> Base.isexported(KPM, name), names_public)
    else
        @test names(KPM) == [:KPM]
    end
end
