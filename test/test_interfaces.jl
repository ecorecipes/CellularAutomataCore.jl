# SciMLBase.AbstractSciMLSolution subtyping and EcologicalInterfaces adapter verbs.
import EcologicalInterfaces as EI

struct _TestCAParams
    β::Float64
    γ::Float64
end

@enum _TestCAState _CA_S = 0 _CA_I = 1 _CA_R = 2

@testset "CASolution SciML interface and EcologicalInterfaces" begin
    SB = CellularAutomataCore.SciMLBase

    @testset "CASolution <: SciMLBase.AbstractSciMLSolution" begin
        @test CASolution <: SB.AbstractSciMLSolution
        @test CASolution <: SB.AbstractTimeseriesSolution

        u0 = single_seed(11)
        sol = solve(CAProblem(Wolfram(30), u0, 5))
        @test sol isa SB.AbstractSciMLSolution
        @test sol isa SB.AbstractTimeseriesSolution
        @test SB.successful_retcode(sol)
        @test size(sol) == (6,)
        @test length(sol) == 6
        @test sol[1] == u0 && sol[end] == final_state(sol)
        @test collect(sol) == sol.u
        @test sol[:] == sol.u
        sliced = sol[1:3]
        @test sliced isa CASolution && sliced.u == sol.u[1:3] && sliced.t == sol.t[1:3]
        @test occursin("CASolution", sprint(show, MIME("text/plain"), sol))

        # Layered state solution also subtypes AbstractSciMLSolution cleanly
        layered = (a = zeros(Int8, 4, 4), b = ones(Float64, 4, 4))
        lsol = solve(CAProblem(LocalRule((c, n, ctx) -> c), layered, 2))
        @test lsol isa SB.AbstractSciMLSolution
        @test SB.successful_retcode(lsol)
        @test length(lsol) == 3 && lsol[end] == layered
        @test occursin("CASolution", sprint(show, MIME("text/plain"), lsol))
    end

    @testset "with_parameters" begin
        sir = LocalRule(VonNeumann(1); states = Int8(0):Int8(2)) do c, n, ctx
            c == 0 &&
                return bernoulli(ctx, 1 - (1 - ctx.p.β)^count(==(1), n), 1) ? Int8(1) :
                Int8(0)
            c == 1 && return bernoulli(ctx, ctx.p.γ, 2) ? Int8(2) : Int8(1)
            return c
        end
        u0 = zeros(Int8, 12, 12)
        u0[6, 6] = 1
        cov0 = (risk = ones(12, 12),)
        prob = CAProblem(sir, u0, 10, (β = 0.3, γ = 0.1); seed = 1, covariates = cov0)

        @test EI.with_parameters(prob, nothing) === prob
        @test EI.with_parameters(prob, (;)) === prob

        p1 = EI.with_parameters(prob, (β = 0.8,))
        @test p1.p == (β = 0.8, γ = 0.1)
        @test prob.p == (β = 0.3, γ = 0.1)  # non-mutating

        u_new = zeros(Int8, 12, 12)
        u_new[1, 1] = 1
        p2 = EI.with_parameters(
            prob,
            (
                β = 0.5, u0 = u_new, tspan = 20,
                covariates = (extra = zeros(12, 12),),
            )
        )
        @test p2.p == (β = 0.5, γ = 0.1)
        @test p2.u0 == u_new && prob.u0[6, 6] == 1 && prob.u0[1, 1] == 0
        @test p2.tspan == (0, 20) && prob.tspan == (0, 10)
        @test keys(p2.covariates) == (:risk, :extra)

        # Struct parameters updated non-mutating
        sprob = CAProblem(sir, u0, 10, _TestCAParams(0.3, 0.1); seed = 1)
        sprob2 = EI.with_parameters(sprob, (β = 0.7,))
        @test sprob2.p == _TestCAParams(0.7, 0.1)
        @test sprob.p == _TestCAParams(0.3, 0.1)

        # NullParameters -> NamedTuple
        lprob = CAProblem(Life(), zeros(Int8, 6, 6), 3)
        @test EI.with_parameters(lprob, (k = 2,)).p == (k = 2,)
    end

    @testset "apply_action and CallbackSet composition" begin
        sir = LocalRule(VonNeumann(1); states = Int8(0):Int8(2)) do c, n, ctx
            c == 0 &&
                return bernoulli(ctx, 1 - (1 - ctx.p.β)^count(==(1), n), 1) ? Int8(1) :
                Int8(0)
            c == 1 && return bernoulli(ctx, ctx.p.γ, 2) ? Int8(2) : Int8(1)
            return c
        end
        u0 = zeros(Int8, 10, 10)
        u0[5, 5] = 1
        hits = Symbol[]
        base_cb = DiscreteCallback((u, t, integ) -> t == 2, integ -> push!(hits, :base))
        prob = CAProblem(sir, u0, 6, (β = 0.4, γ = 0.1); seed = 1, callback = base_cb)

        @test EI.apply_action(prob, nothing) === prob
        @test EI.apply_action(prob, EI.no_intervention) === prob
        @test EI.apply_action(prob, EI.NoIntervention()) === prob

        # Callable action
        p_fn = EI.apply_action(prob, p -> remake(p; p = (β = 0.05, γ = 0.5)))
        @test p_fn.p == (β = 0.05, γ = 0.5) && prob.p == (β = 0.4, γ = 0.1)

        # NamedTuple action with callback composition into CallbackSet, mask, alg, p, tspan
        act_cb = DiscreteCallback((u, t, integ) -> t == 2, integ -> push!(hits, :action))
        mask = trues(10, 10)
        mask[1, 1] = false
        p_nt = EI.apply_action(
            prob,
            (
                p = (β = 0.2,), callback = act_cb, mask = mask, alg = Stochastic(0.8),
                tspan = (0, 4),
            )
        )
        @test p_nt.p == (β = 0.2, γ = 0.1)
        @test p_nt.mask == mask && prob.mask === nothing
        @test p_nt.tspan == (0, 4)
        @test p_nt.kwargs.alg == Stochastic(0.8)
        @test p_nt.kwargs.callback isa CallbackSet
        @test length(p_nt.kwargs.callback.discrete_callbacks) == 2

        empty!(hits)
        sol = EI.simulate(p_nt; rng = Xoshiro(10))
        @test hits == [:base, :action]
        @test sol.alg == Stochastic(0.8)
        @test sol.t[end] == 4

        @test_throws ArgumentError EI.apply_action(prob, (unknown_key = 1,))
    end

    @testset "simulate CRN reproducibility" begin
        sir = LocalRule(VonNeumann(1); states = Int8(0):Int8(2)) do c, n, ctx
            c == 0 &&
                return bernoulli(ctx, 1 - (1 - ctx.p.β)^count(==(1), n), 1) ? Int8(1) :
                Int8(0)
            c == 1 && return bernoulli(ctx, ctx.p.γ, 2) ? Int8(2) : Int8(1)
            return c
        end
        u0 = zeros(Int8, 16, 16)
        u0[8, 8] = 1
        prob = CAProblem(sir, u0, 15, (β = 0.5, γ = 0.15); seed = 0)

        s1 = EI.simulate(prob; rng = Xoshiro(42))
        s2 = EI.simulate(prob; rng = Xoshiro(42))
        s3 = EI.simulate(prob; rng = Xoshiro(99))
        @test s1.prob.seed == s2.prob.seed
        @test final_state(s1) == final_state(s2)
        @test s1.prob.seed != s3.prob.seed

        # CRN across actions: same rng yields identical Philox seed
        p_none = EI.apply_action(prob, EI.no_intervention)
        p_treat = EI.apply_action(prob, (p = (β = 0.1,),))
        r1 = EI.simulate(p_none; rng = Xoshiro(123))
        r2 = EI.simulate(p_treat; rng = Xoshiro(123))
        @test r1.prob.seed == r2.prob.seed

        # Continuous-time EventRule defaults to Gillespie under simulate
        decay = EventRule(VonNeumann(1)) do c, n, ctx
            return c == 1 ? (ctx.p.λ => Int8(0),) : ()
        end
        eprob = CAProblem(decay, ones(Int8, 8, 8), 2.0, (λ = 0.5,); seed = 1)
        es1 = EI.simulate(eprob; rng = Xoshiro(7))
        es2 = EI.simulate(eprob; rng = Xoshiro(7))
        @test es1.alg isa Gillespie
        @test final_state(es1) == final_state(es2)
    end

    @testset "outcome across state types" begin
        # Integer / discrete states
        u_int = zeros(Int8, 6, 6)
        u_int[3, 3] = 1
        sol_int = EI.simulate(CAProblem(Life(), u_int, 2); rng = Xoshiro(1))
        o_int = EI.outcome(sol_int)
        @test o_int == EI.outcome(sol_int.prob, sol_int)
        @test keys(o_int) == (:state_0, :state_1, :nonzero, :total)
        @test o_int.state_0 + o_int.state_1 == o_int.total == 36
        @test o_int.nonzero == o_int.state_1

        # Bool states
        u_bool = falses(4, 4)
        u_bool[1, 1] = true
        sol_bool = EI.simulate(
            CAProblem(LocalRule((c, n, ctx) -> c), u_bool, 1);
            rng = Xoshiro(1)
        )
        o_bool = EI.outcome(sol_bool)
        @test o_bool == (state_0 = 15, state_1 = 1, nonzero = 1, total = 16)

        # Enum states
        u_enum = fill(_CA_S, 4, 4)
        u_enum[2, 2] = _CA_I
        sol_enum = EI.simulate(
            CAProblem(LocalRule((c, n, ctx) -> c), u_enum, 1);
            rng = Xoshiro(1)
        )
        o_enum = EI.outcome(sol_enum)
        @test o_enum == (_CA_S = 15, _CA_I = 1, _CA_R = 0, total = 16)

        # Continuous Float64 grid
        u_real = reshape(collect(1.0:16.0), 4, 4)
        sol_real = EI.simulate(
            CAProblem(LocalRule((c, n, ctx) -> c), u_real, 1);
            rng = Xoshiro(1)
        )
        o_real = EI.outcome(sol_real)
        @test o_real == (total = 136.0, mean = 8.5, min = 1.0, max = 16.0)

        # Layered NamedTuple state
        u_lay = (prey = fill(2.0, 3, 3), pred = fill(0.5, 3, 3), active = trues(3, 3))
        sol_lay = EI.simulate(
            CAProblem(LocalRule((c, n, ctx) -> c), u_lay, 1);
            rng = Xoshiro(1)
        )
        o_lay = EI.outcome(sol_lay)
        @test o_lay == (prey = 18.0, pred = 4.5, active = 9.0)
        @test all(v -> v isa Real && isfinite(v), values(o_lay))
    end
end
