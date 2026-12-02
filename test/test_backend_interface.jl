# The public backend interface. `CellLoopBackend` is written only against it, as a package
# outside this one would write a backend, and joins the conformance battery; update_cell is
# checked against a synchronous step of the reference backend.

const CAC = CellularAutomataCore

struct CellLoopBackend <: AbstractBackend end
mutable struct CellLoopState{U}
    cur::U
    next::U
end
CAC.supports(::CellLoopBackend, ::Synchronous) = true
function CAC.check_problem(::CellLoopBackend, prob, scheme)
    prob.u0 isa AbstractArray ||
        throw(ArgumentError("CellLoopBackend needs a single array"))
    # update_cell raises for what it cannot evaluate (kernel fields, block and event rules)
    CAC.update_cell(prob, prob.u0, first(cells(prob.space)), first(prob.tspan))
    return nothing
end
function CAC.allocate_state(::CellLoopBackend, prob, scheme)
    return CellLoopState(copy(prob.u0), copy(prob.u0))
end
function CAC.advance!(::CellLoopBackend, st::CellLoopState, prob, scheme, p, t)
    for I in cells(prob.space)
        st.next[I] = CAC.update_cell(prob, st.cur, I, t, p)
    end
    st.cur, st.next = st.next, st.cur
    return nothing
end
CAC.current_state(::CellLoopBackend, st::CellLoopState) = copy(st.cur)
CAC.set_state!(::CellLoopBackend, st::CellLoopState, u) = (copyto!(st.cur, u); nothing)
CAC.read_cell(::CellLoopBackend, st::CellLoopState, I) = st.cur[I]
CAC.write_cell!(::CellLoopBackend, st::CellLoopState, I, v) = (st.cur[I] = v; nothing)

@testset "backend interface" begin
    @test issubset(
        [
            :check_problem, :allocate_state, :advance!, :current_state, :set_state!,
            :restart_state!, :update_cell, :resolve_neighbourhood, :offsets_of,
            :boundary_lookup, :neighbour_states, :fill_value, :copy_state,
            :copy_state!, :convert_cell, :is_masked, :cell_context, :GatedScheme,
            :sweep_gates, :gate_open, :visit_order,
        ], names(CellularAutomataCore)
    )
    @test !Base.isexported(CellularAutomataCore, :advance!)
    @test !Base.isexported(CellularAutomataCore, :resolve_neighbourhood)
    @test !Base.isexported(CellularAutomataCore, :boundary_lookup)
    @test !Base.isexported(CellularAutomataCore, :restart_state!)
    @test Base.isexported(CellularAutomataCore, :read_cell)
    @test Base.isexported(CellularAutomataCore, :write_cell!)

    # update_cell over every cell is one synchronous step, at any time and with any p
    rng = Random.Xoshiro(3)
    sir = LocalRule(VonNeumann(1)) do c, n, ctx
        c == 0 &&
            return bernoulli(ctx, 1 - (1 - ctx.p.β * covariate(ctx, :s))^count(==(1), n)) ?
            Int8(1) : Int8(0)
        return c == 1 && bernoulli(ctx, ctx.p.γ, 2) ? Int8(2) : c
    end
    u0 = zeros(Int8, 12, 10)
    u0[6, 5] = 1
    mask = trues(12, 10)
    mask[1:3, :] .= false
    probs = [
        CAProblem(
            sir, u0, 8, (β = 0.5, γ = 0.2); seed = 4, mask,
            covariates = (s = rand(rng, 12, 10),),
            space = Grid(12, 10; boundary = (Constant(1), Reflecting()))
        ),
        CAProblem(Life(), Int8.(rand(rng, 0:1, 9, 11)), 6; space = HexGrid(9, 11)),
        CAProblem(
            LocalRule((c, n, ctx) -> (a = n[1].b, b = c.a + uniform(ctx)), Moore(1)),
            (a = rand(rng, 5, 5), b = rand(rng, 5, 5)), 5; seed = 2
        ),
        CAProblem(
            LocalRule((c, n, ctx) -> Int8(isodd(sum(n) + c))),
            Int8.(rand(rng, 0:1, 15)), 5;
            space = GraphSpace(15, [(i, mod1(i + 4, 15)) for i in 1:15])
        ),
    ]
    for prob in probs
        sol = solve(prob; backend = ReferenceBackend())
        for t in (0, 3)
            u = sol.u[t + 1]
            stepped = [CAC.update_cell(prob, u, I, t) for I in cells(prob.space)]
            @test all(I -> CAC._read(sol.u[t + 2], I) == stepped[I], keys(stepped))
        end
    end
    prob = probs[1]
    @test CAC.update_cell(prob, u0, (2, 5), 0) == 0  # masked: unchanged
    @test CAC.update_cell(prob, u0, 66, 0) ==
        CAC.update_cell(prob, u0, CartesianIndex(6, 6), 0)
    # with p = (β=0, γ=0) nothing can change
    @test all(
        I -> CAC.update_cell(prob, u0, I, 0, (β = 0.0, γ = 0.0)) == u0[I],
        cells(prob.space)
    )

    @test_throws ArgumentError CAC.update_cell(
        CAProblem(Lenia(), zeros(20, 20), 1),
        zeros(20, 20), (1, 1), 0
    )
    block = BlockRule((b, ctx) -> b)
    @test_throws ArgumentError CAC.update_cell(
        CAProblem(block, zeros(Int8, 4, 4), 1),
        zeros(Int8, 4, 4), (1, 1), 0
    )

    # the backend runs through solve, callbacks and reinit!
    life = CAProblem(Life(), Int8.(rand(rng, 0:1, 16, 16)), 10)
    @test solve(life; backend = CellLoopBackend()).u == solve(life).u
    integ = init(life; backend = CellLoopBackend())
    step!(integ, 4)
    integ.u[1, 1] = 1
    step!(integ)
    @test integ.u == let ref = init(life)
        step!(ref, 4)
        ref.u[1, 1] = 1
        step!(ref)
        ref.u
    end
    reinit!(integ)
    @test integ.u == life.u0 && integ.t == 0
    @test_throws UnsupportedCombinationError solve(
        life, Stochastic(0.5);
        backend = CellLoopBackend()
    )
    @test_throws ArgumentError solve(probs[3]; backend = CellLoopBackend())
end

mutable struct _RestartTrackState{U}
    u::U
    restarts::Int
end
struct _RestartTrackBackend <: AbstractBackend end
CAC.supports(::_RestartTrackBackend, ::Synchronous) = true
function CAC.allocate_state(::_RestartTrackBackend, prob, ::Synchronous)
    return _RestartTrackState(CAC.copy_state(prob.u0), 0)
end
function CAC.advance!(
        ::_RestartTrackBackend, st::_RestartTrackState, prob, ::Synchronous,
        p, t
    )
    return nothing
end
CAC.current_state(::_RestartTrackBackend, st::_RestartTrackState) = CAC.copy_state(st.u)
function CAC.set_state!(::_RestartTrackBackend, st::_RestartTrackState, u)
    CAC.copy_state!(st.u, u)
    return nothing
end
CAC.read_cell(::_RestartTrackBackend, st::_RestartTrackState, I) = read_cell(st.u, I)
function CAC.write_cell!(::_RestartTrackBackend, st::_RestartTrackState, I, v)
    return write_cell!(st.u, I, CAC.convert_cell(st.u, v))
end
function CAC.restart_state!(st::_RestartTrackState, prob, p, t0)
    st.restarts += 1
    return nothing
end

@testset "public geometry, state-buffer and stepping helpers" begin
    # resolve_neighbourhood and offsets_of across spaces
    torus = Torus(4, 5)
    grid = Grid(4, 5; boundary = (Reflecting(), Constant(-1)))
    hex = HexGrid(4, 4; boundary = (Periodic(), Constant(9)))
    graph = GraphSpace(4, [(1, 2), (2, 3), (3, 4)])

    r_torus = CAC.resolve_neighbourhood(nothing, torus)
    @test r_torus == neighbourhood_offsets(Moore(1), torus)
    @test CAC.offsets_of(r_torus) === r_torus.offsets
    @test length(CAC.offsets_of(CAC.resolve_neighbourhood(VonNeumann(1), grid))) == 4

    r_hex = CAC.resolve_neighbourhood(nothing, hex)
    @test r_hex == neighbourhood_offsets(Hexagonal(1), hex)
    @test length(CAC.offsets_of(r_hex)) == 6

    r_graph = CAC.resolve_neighbourhood(nothing, graph)
    @test r_graph === GraphNeighbours()
    @test CAC.offsets_of(r_graph) === ()
    @test CAC.resolve_neighbourhood(GraphNeighbours(), graph) === GraphNeighbours()
    @test_throws IncompatibleSpaceError CAC.resolve_neighbourhood(Moore(1), graph)
    @test_throws IncompatibleSpaceError CAC.resolve_neighbourhood(Moore(1), hex)

    # boundary_lookup across Periodic, Reflecting, Constant and HexGrid
    @test CAC.boundary_lookup(torus, CartesianIndex(0, 6)) == (CartesianIndex(4, 1), 0)
    @test CAC.boundary_lookup(torus, (0, 6)) == (CartesianIndex(4, 1), 0)

    # Grid with (Reflecting(), Constant(-1))
    @test CAC.boundary_lookup(grid, CartesianIndex(0, 3)) == (CartesianIndex(1, 3), 0)
    @test CAC.boundary_lookup(grid, CartesianIndex(5, 3)) == (CartesianIndex(4, 3), 0)
    @test CAC.boundary_lookup(grid, CartesianIndex(2, 0)) == (CartesianIndex(2, 0), 2)
    @test CAC.boundary_lookup(grid, CartesianIndex(0, 6)) == (CartesianIndex(1, 6), 2)

    # Multiple Constant axes: highest-numbered axis wins
    cgrid = Grid(3, 3; boundary = (Constant(10), Constant(20)))
    @test CAC.boundary_lookup(cgrid, CartesianIndex(0, 2)) == (CartesianIndex(0, 2), 1)
    @test CAC.boundary_lookup(cgrid, CartesianIndex(2, 4)) == (CartesianIndex(2, 4), 2)
    @test CAC.boundary_lookup(cgrid, CartesianIndex(0, 4)) == (CartesianIndex(0, 4), 2)

    # HexGrid with mixed Periodic / Constant boundaries
    @test CAC.boundary_lookup(hex, CartesianIndex(0, 2)) == (CartesianIndex(4, 2), 0)
    @test CAC.boundary_lookup(hex, CartesianIndex(2, 0)) == (CartesianIndex(2, 0), 2)

    # State buffers & cell access: single-array and layered NamedTuple states
    arr = reshape(Int8.(1:20), 4, 5)
    @test read_cell(arr, CartesianIndex(2, 3)) === Int8(10)
    @test read_cell(arr, (2, 3)) === Int8(10)
    @test read_cell(arr, 10) === Int8(10)

    arr_copy = CAC.copy_state(arr)
    @test arr_copy == arr && arr_copy !== arr
    write_cell!(arr_copy, (2, 3), 42)
    @test read_cell(arr_copy, (2, 3)) === Int8(42)
    @test read_cell(arr, (2, 3)) === Int8(10)
    @test CAC.copy_state!(arr_copy, arr) === arr_copy
    @test arr_copy == arr
    @test CAC.convert_cell(arr, 7) === Int8(7)
    @test CAC.fill_value(arr, -1) === Int8(-1)

    layered = (a = reshape(Int8.(1:20), 4, 5), b = reshape(Float64.(1:20) ./ 2, 4, 5))
    @test read_cell(layered, CartesianIndex(2, 3)) === (a = Int8(10), b = 5.0)
    @test read_cell(layered, (2, 3)) === (a = Int8(10), b = 5.0)
    @test read_cell(layered, 10) === (a = Int8(10), b = 5.0)

    lay_copy = CAC.copy_state(layered)
    @test lay_copy == layered && lay_copy.a !== layered.a && lay_copy.b !== layered.b
    # Write with reordered keys and convert
    write_cell!(lay_copy, (2, 3), (b = 99, a = 7))
    @test read_cell(lay_copy, (2, 3)) === (a = Int8(7), b = 99.0)
    @test read_cell(layered, (2, 3)) === (a = Int8(10), b = 5.0)
    # Copy in place with reordered layer tuple
    @test CAC.copy_state!(lay_copy, (b = layered.b, a = layered.a)) === lay_copy
    @test lay_copy == layered
    @test CAC.convert_cell(layered, (b = 3, a = 4)) === (a = Int8(4), b = 3.0)
    @test CAC.fill_value(layered, 2) === (a = Int8(2), b = 2.0)
    @test CAC.fill_value(layered, (; b = -1.5)) === (a = Int8(0), b = -1.5)

    # neighbour_states on Torus, Grid, HexGrid, GraphSpace, single-array and layered
    vn = CAC.resolve_neighbourhood(VonNeumann(1), torus)
    vn_offs = CAC.offsets_of(vn)
    @test CAC.neighbour_states(torus, arr, CartesianIndex(1, 1), vn_offs) ==
        (arr[1, 5], arr[4, 1], arr[2, 1], arr[1, 2])
    @test CAC.neighbour_states(torus, arr, CartesianIndex(1, 1), vn) ==
        CAC.neighbour_states(torus, arr, CartesianIndex(1, 1), vn_offs)

    @test CAC.neighbour_states(grid, arr, CartesianIndex(1, 1), vn_offs) ==
        (Int8(-1), arr[1, 1], arr[2, 1], arr[1, 2])

    lay_grid = Grid(4, 5; boundary = (Reflecting(), Constant((; b = -2.5))))
    @test CAC.neighbour_states(lay_grid, layered, CartesianIndex(1, 1), vn_offs) ==
        (
        (a = Int8(0), b = -2.5), read_cell(layered, (1, 1)), read_cell(layered, (2, 1)),
        read_cell(layered, (1, 2)),
    )

    hex_arr = reshape(Int8.(1:16), 4, 4)
    hex_offs = CAC.offsets_of(r_hex)
    hex_nbrs = CAC.neighbour_states(hex, hex_arr, CartesianIndex(1, 1), hex_offs)
    @test length(hex_nbrs) == 6
    # On HexGrid with (Periodic(), Constant(9)), any neighbour with r = 0 reads 9
    @test count(==(Int8(9)), hex_nbrs) == 2

    g_arr = Int8[10, 20, 30, 40]
    g_nbrs = CAC.neighbour_states(graph, g_arr, 2, ())
    @test g_nbrs isa GraphNeighbourStates
    @test collect(g_nbrs) == Int8[10, 30]
    @test collect(CAC.neighbour_states(graph, g_arr, 2)) == Int8[10, 30]
    g_lay = (a = Int8[1, 2, 3, 4], b = Float64[10, 20, 30, 40])
    @test collect(CAC.neighbour_states(graph, g_lay, 2)) ==
        [(a = Int8(1), b = 10.0), (a = Int8(3), b = 30.0)]

    # Stepping & environment hooks: is_masked, cell_context, GatedScheme, sweep_gates,
    # gate_open, visit_order, restart_state!
    mask = trues(4, 5)
    mask[1, 1] = false
    cov = reshape(Float64.(1:20), 4, 5)
    prob = CAProblem(
        LocalRule((c, n, ctx) -> c), arr, 3, (α = 0.25,); space = grid, seed = 7,
        mask, covariates = (c = cov,)
    )
    @test CAC.is_masked(nothing, CartesianIndex(1, 1)) == false
    @test CAC.is_masked(mask, CartesianIndex(1, 1)) == true
    @test CAC.is_masked(mask, (1, 1)) == true
    @test CAC.is_masked(mask, (2, 2)) == false
    @test CAC.is_masked(prob, CartesianIndex(1, 1)) == true
    @test CAC.is_masked(prob, CartesianIndex(2, 2)) == false

    ctx = CAC.cell_context(prob, (α = 0.5,), CartesianIndex(2, 3), 4, 10)
    @test ctx isa CellContext
    @test ctx.p == (α = 0.5,) && ctx.index == CartesianIndex(2, 3) && ctx.t == 4 &&
        ctx.cellid == 10 && ctx.seed == UInt64(7)
    @test covariate(ctx, :c) == cov[2, 3]

    @test Synchronous() isa CAC.GatedScheme
    @test Stochastic(0.5) isa CAC.GatedScheme
    @test Checkerboard() isa CAC.GatedScheme
    @test !(RandomSequential() isa CAC.GatedScheme)

    sync_gates = CAC.sweep_gates(Synchronous())
    @test length(sync_gates) == 1
    @test CAC.gate_open(only(sync_gates), ctx, CartesianIndex(2, 3))

    cb_gates = CAC.sweep_gates(Checkerboard())
    @test length(cb_gates) == 2
    @test CAC.gate_open(cb_gates[1], ctx, CartesianIndex(1, 1))
    @test !CAC.gate_open(cb_gates[2], ctx, CartesianIndex(1, 1))
    @test !CAC.gate_open(cb_gates[1], ctx, (1, 2))
    @test CAC.gate_open(cb_gates[2], ctx, (1, 2))

    st_gate = only(CAC.sweep_gates(Stochastic(0.5)))
    @test CAC.gate_open(st_gate, ctx, CartesianIndex(2, 3)) == (uniform(ctx, 0) < 0.5)
    st32_gate = only(CAC.sweep_gates(Stochastic(0.5f0)))
    @test CAC.gate_open(st32_gate, ctx, CartesianIndex(2, 3)) ==
        (uniform(Float32, ctx, 0) < 0.5f0)

    order = CAC.visit_order(prob, 2)
    @test order == CAC.visit_order(grid, 7, 2)
    @test sort(order) == collect(1:length(grid))

    # restart_state! called on reinit!
    integ = init(prob; backend = _RestartTrackBackend())
    @test integ.state.restarts == 0
    reinit!(integ)
    @test integ.state.restarts == 1

    # Backward-compatibility aliases remain functional
    @test CAC._resolve(nothing, torus) == r_torus
    @test CAC._offsets_of(r_torus) === CAC.offsets_of(r_torus)
    @test CAC._boundary_lookup(grid, CartesianIndex(0, 6)) ==
        CAC.boundary_lookup(grid, CartesianIndex(0, 6))
    @test CAC._neighbour_states(torus, arr, CartesianIndex(1, 1), vn_offs) ==
        CAC.neighbour_states(torus, arr, CartesianIndex(1, 1), vn_offs)
    @test CAC._fill_value(layered, (; b = -1.5)) === CAC.fill_value(layered, (; b = -1.5))
    @test CAC._convert_cell(layered, (b = 3, a = 4)) === CAC.convert_cell(layered, (b = 3, a = 4))
    @test CAC._copy_state(arr) == arr
    @test CAC._gates(Checkerboard()) == cb_gates
end
