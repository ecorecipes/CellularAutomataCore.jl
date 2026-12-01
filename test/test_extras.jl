# SparseBackend specifics, the GPU backend's constructor and checks, Lenia, and measures.
@testset "sparse backend" begin
    seedgrow = Life("B1/S012345678")
    u = zeros(Int8, 200, 200)
    u[100, 100] = 1
    integ = init(CAProblem(seedgrow, u, 10); backend=SparseBackend(Int8(0); tilesize=16))
    @test stored_tiles(integ) == 1
    step!(integ, 10)
    @test stored_tiles(integ) <= 9 &&
          integ.u == final_state(solve(CAProblem(seedgrow, u, 10)))
    @test_throws ArgumentError stored_tiles(init(CAProblem(seedgrow, u, 1)))
    # not quiescent: a background cell would change on its own
    flip = LocalRule((c, n, ctx) -> one(c) - c)
    @test_throws ArgumentError solve(CAProblem(flip, zeros(Int8, 8, 8), 1);
                                     backend=SparseBackend(Int8(0)))
    @test_throws IncompatibleSpaceError solve(CAProblem(seedgrow, zeros(Int8, 4), 1;
                                                        space=GraphSpace(4, [(1, 2)]));
                                              backend=SparseBackend(Int8(0)))
    @test_throws ArgumentError solve(CAProblem(LocalRule((c, n, ctx) -> c), zeros(8, 8), 1;
                                               fields=(f=KernelField(UniformKernel(1)),));
                                     backend=SparseBackend(0.0))
    # a Constant edge different from the background keeps edge tiles active
    edge = solve(CAProblem(Life("B1/S"), zeros(Int8, 40, 40), 1;
                           space=Grid(40, 40; boundary=Constant(1)));
                 backend=SparseBackend(Int8(0); tilesize=8))
    @test edge.u[end] == final_state(solve(CAProblem(Life("B1/S"), zeros(Int8, 40, 40), 1;
                                                     space=Grid(40, 40; boundary=Constant(1)))))
    @test_throws ArgumentError SparseBackend(0; tilesize=0)
end

@testset "GPU backend construction" begin
    @test GPUBackend(JLArrays.JLArray(zeros(2))).device isa JLArrays.JLBackend
    @test_throws IncompatibleSpaceError solve(CAProblem(Life(), zeros(Int8, 4), 1;
                                                        space=GraphSpace(4, [(1, 2)]));
                                              backend=GPUBackend(KernelAbstractions.CPU()))
    probe = LocalRule((c, n, ctx) -> field(ctx, :f))
    @test_throws ArgumentError solve(CAProblem(probe, zeros(8, 8), 1;
                                               fields=(f=KernelField(UniformKernel(1);
                                                                     method=:fft),));
                                     backend=GPUBackend(KernelAbstractions.CPU()))
    @test !supports(GPUBackend(KernelAbstractions.CPU()), RandomSequential())
end

@testset "Lenia" begin
    u = zeros(64, 64)
    place!(u, ORBIUM, (20, 20))
    sol = solve(CAProblem(Lenia(; method=:fft), u, 200); saveat=100)
    mass = sum.(sol.u)
    @test all(m -> abs(m - mass[1]) / mass[1] < 0.15, mass)  # the glider survives
    centre(x) = (sum(i * x[i, j] for i in axes(x, 1), j in axes(x, 2)) / sum(x))
    @test abs(centre(sol.u[2]) - centre(sol.u[1])) > 3                       # and moves
    d = solve(CAProblem(Lenia(), u, 10); saveat=10)
    f = solve(CAProblem(Lenia(; method=:fft), u, 10); saveat=10)
    @test maximum(abs.(final_state(d) .- final_state(f))) < 1e-10
    @test_throws InvalidStateError CAProblem(Lenia(), fill(2.0, 8, 8), 1)
    @test_throws InvalidStateError CAProblem(Lenia(), zeros(Int, 8, 8), 1)
    @test_throws ArgumentError Lenia(; σ=0)
    @test occursin("Lenia(R=13", sprint(show, Lenia()))
    @test size(ORBIUM) == (20, 20) && maximum(ORBIUM) == 1
end

@testset "measures" begin
    @test state_counts([:a :b; :a :a]) == Dict(:a => 3, :b => 1)
    @test state_counts([:a :b; :a :a]; mask=nothing) == Dict(:a => 3, :b => 1)
    @test state_counts([:a :b; :a :a]; mask=trues(2, 2)) == Dict(:a => 3, :b => 1)
    @test state_counts([:a :b; :a :a]; mask=falses(2, 2)) == Dict{Symbol,Int}()
    @test state_counts([:a :b; :a :a]; mask=Bool[1 0; 1 1]) == Dict(:a => 3)
    @test state_counts([:a :b; :a :a]; mask=BitMatrix([0 1; 0 0])) == Dict(:b => 1)
    @test_throws DimensionMismatch state_counts([:a :b; :a :a]; mask=trues(2, 3))
    @test_throws DimensionMismatch state_counts([:a :b; :a :a]; mask=trues(4))

    # Mask partition identity: complementary masks sum exactly to full state_counts
    u_sym = [:S :I :R; :S :I :I; :R :S :S]
    m_left = [j <= 2 for i in 1:3, j in 1:3]
    c_full = state_counts(u_sym)
    c_left = state_counts(u_sym; mask=m_left)
    c_right = state_counts(u_sym; mask=.!m_left)
    for k in keys(c_full)
        @test get(c_left, k, 0) + get(c_right, k, 0) == c_full[k]
    end

    # zone_summary on single numeric lattice
    u_num = Int8[1 0 1 0; 1 1 0 0; 0 0 1 1]
    zones_int = [1 1 2 2; 1 1 2 2; 3 3 3 3]
    zs = zone_summary(u_num, zones_int)
    @test sort!(collect(keys(zs))) == [1, 2, 3]
    @test zs[1].cell_count == 4 && zs[2].cell_count == 4 && zs[3].cell_count == 4
    @test zs[1].counts == state_counts(u_num; mask=(zones_int .== 1))
    @test zs[2].counts == state_counts(u_num; mask=(zones_int .== 2))
    @test zs[3].counts == state_counts(u_num; mask=(zones_int .== 3))
    @test zs[1].occupancy ≈ 0.75 && zs[1].mean ≈ 0.75
    @test zs[2].occupancy ≈ 0.25 && zs[2].mean ≈ 0.25
    @test zs[3].occupancy ≈ 0.5 && zs[3].mean ≈ 0.5
    @test sum(z.cell_count for z in values(zs)) == length(u_num)
    # Exact full-lattice partition identity
    full_num = state_counts(u_num)
    for st in keys(full_num)
        @test sum(get(z.counts, st, 0) for z in values(zs)) == full_num[st]
    end
    for z in values(zs)
        @test sum(values(z.fractions)) ≈ 1.0
    end

    # zone_labels as Dict, Vector, and Tuple
    zs_dict = zone_summary(u_num, zones_int;
                           zone_labels=Dict(1 => :lagoon, 2 => :estuary, 3 => :offshore))
    @test zs_dict[:lagoon] == zs[1]
    @test zs_dict[:estuary] == zs[2]
    @test zs_dict[:offshore] == zs[3]
    zs_vec = zone_summary(u_num, zones_int; zone_labels=[:lagoon, :estuary, :offshore])
    @test zs_vec == zs_dict
    zs_tup = zone_summary(u_num, zones_int; zone_labels=(:lagoon, :estuary, :offshore))
    @test zs_tup == zs_dict

    # Continuous / multi-valued numeric state distinguishes occupancy vs mean
    u_cont = [0.0 2.0; 4.0 0.0]
    zs_c = zone_summary(u_cont, [:top :top; :bot :bot])
    @test zs_c[:top].occupancy ≈ 0.5 && zs_c[:top].mean ≈ 1.0
    @test zs_c[:bot].occupancy ≈ 0.5 && zs_c[:bot].mean ≈ 2.0

    # Non-numeric (Symbol) lattice
    zones_sym = [:west :west :east; :west :east :east; :south :south :south]
    zs_sym = zone_summary(u_sym, zones_sym)
    @test !hasproperty(zs_sym[:west], :occupancy)
    @test zs_sym[:west].cell_count == 3
    for st in keys(c_full)
        @test sum(get(z.counts, st, 0) for z in values(zs_sym)) == c_full[st]
    end

    # Trajectory: CASolution and raw Vector{<:AbstractArray}
    u0 = zeros(Int8, 4, 4)
    u0[1, 1] = 1
    u0[1, 2] = 1
    u0[2, 1] = 1
    u0[2, 2] = 1
    u0[3, 3] = 1
    sol = solve(CAProblem(Life(), u0, 4))
    z4 = [i <= 2 ? :north : :south for i in 1:4, j in 1:4]
    zsol = zone_summary(sol, z4)
    @test zsol[:north].t == sol.t && zsol[:south].t == sol.t
    @test zsol[:north].cell_count == 8 && zsol[:south].cell_count == 8
    @test length(zsol[:north].counts) == length(sol.u)
    for ti in eachindex(sol.u)
        sc = state_counts(sol.u[ti])
        for st in keys(sc)
            @test get(zsol[:north].counts[ti], st, 0) +
                  get(zsol[:south].counts[ti], st, 0) == sc[st]
        end
        @test zsol[:north].counts[ti] == state_counts(sol.u[ti]; mask=(z4 .== :north))
        @test zsol[:south].counts[ti] == state_counts(sol.u[ti]; mask=(z4 .== :south))
    end

    zvec = zone_summary(sol.u, z4)
    @test zvec[:north].counts == zsol[:north].counts
    @test zvec[:north].occupancy == zsol[:north].occupancy
    @test zvec[:south].mean == zsol[:south].mean

    # Non-numeric trajectory
    sym_traj = [u_sym, reverse(u_sym; dims=1)]
    zsym_t = zone_summary(sym_traj, zones_sym)
    @test length(zsym_t[:west].counts) == 2
    @test zsym_t[:west].counts[2] == state_counts(sym_traj[2]; mask=(zones_sym .== :west))

    # Validation errors on zone_summary
    @test_throws DimensionMismatch zone_summary(u_num, zeros(Int, 2, 2))
    @test_throws DimensionMismatch zone_summary(sol, zeros(Int, 2, 2))
    @test_throws DimensionMismatch zone_summary([u_num, zeros(Int8, 2, 2)], zones_int)
    @test_throws ArgumentError zone_summary(u_num, zones_int; zone_labels=[:a, :b])
    @test_throws ArgumentError zone_summary(u_num, zones_int;
                                            zone_labels=Dict(1 => :dup, 2 => :dup))
    layered_sol = solve(CAProblem(LocalRule((c, n, ctx) -> c),
                                  (a=zeros(Int8, 2, 2), b=ones(Int8, 2, 2)), 1))
    @test_throws ArgumentError zone_summary(layered_sol, ones(Int, 2, 2))

    u = [1 1 0 0; 0 0 0 1; 1 0 0 1]
    @test cluster_sizes(u; space=Grid(3, 4)) == [2, 2, 1]
    @test cluster_sizes(u) == [5]                    # on a torus everything joins up
    @test cluster_sizes(u; space=Grid(3, 4), neighbourhood=Moore(1)) == [2, 2, 1]
    @test cluster_sizes(u, ==(0); space=Grid(3, 4)) == [7]
    g = GraphSpace(4, [(1, 2), (3, 4)])
    @test cluster_sizes([1, 1, 1, 0]; space=g) == [2, 1]
    checker = [isodd(i + j) ? 1.0 : 0.0 for i in 1:6, j in 1:6]
    @test morans_i(checker) ≈ -1
    stripes = [j <= 3 ? 1.0 : 0.0 for i in 1:6, j in 1:6]
    @test morans_i(stripes; space=Grid(6, 6)) > 0.5
    @test_throws ArgumentError morans_i(ones(3, 3))
end
