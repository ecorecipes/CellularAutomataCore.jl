using JET
using CellularAutomataCore
using Test

@testset "JET static analysis" begin
    JET.test_package(CellularAutomataCore; target_modules = (CellularAutomataCore,), toplevel_logger = nothing)
end
