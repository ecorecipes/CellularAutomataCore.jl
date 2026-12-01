using DecisionAnalysis: DecisionAnalysis, DecisionProblem, FunctionUtility,
                        ImportanceSampling, IndividualsUtility, MaxExpectedUtility, Maximin,
                        MinimaxRegret, OutcomeTable, SampleAverage, SampleBelief,
                        ScenarioSet, SummaryStatistics, VOIEstimate, action_labels,
                        crn_correlation, decide, evpi, evsi, expected_utility_estimates,
                        no_intervention, outcomes, payoff_table, run_counts, simulate_study,
                        study_loglikelihood, study_posterior

@testset "DecisionAnalysis extension" begin
    @testset "2D stochastic SIR grid: CRN, outcomes, expected utility, EVPI, and EVSI" begin
        sir2d = LocalRule(VonNeumann(1); states=Int8(0):Int8(2)) do c, n, ctx
            if c == 0
                k = count(==(1), n)
                return k > 0 && bernoulli(ctx, 1 - (1 - ctx.p.β)^k, 1) ? Int8(1) : Int8(0)
            elseif c == 1
                return bernoulli(ctx, ctx.p.γ, 2) ? Int8(2) : Int8(1)
            end
            return c
        end
        u0 = zeros(Int8, 10, 10)
        u0[5, 5] = 1
        prob = CAProblem(sir2d, u0, 12, (β=0.35, γ=0.15); seed=1)

        # Management actions: none, transmission suppression, scheduled ring culling callback
        cull_cb = PresetTimeCallback([4],
                                     function (integ)
                                         u = integ.u
                                         for idx in eachindex(u)
                                             u[idx] == 1 && (u[idx] = Int8(2))
                                         end
                                         return nothing
                                     end)
        actions = [:bau => no_intervention,
                   :suppress => (p=(β=0.15,),),
                   :cull_t4 => cull_cb]

        n_draws = 18
        draws = (β=collect(range(0.08, 0.65; length=n_draws)),
                 γ=fill(0.15, n_draws))

        tbl1 = outcomes(prob, actions, draws; replicates=4, seed=2026, on_error=:throw)
        tbl2 = outcomes(prob, actions, draws; replicates=4, seed=2026, on_error=:throw)
        tbl3 = outcomes(prob, actions, draws; replicates=4, seed=2027, on_error=:throw)
        @test tbl1 isa OutcomeTable
        @test run_counts(tbl1) == (runs=n_draws * 3 * 4, ok=n_draws * 3 * 4, failed=0,
                                   absent=0)
        @test action_labels(tbl1) == [:bau, :suppress, :cull_t4]
        @test tbl1.values == tbl2.values  # deterministic seeded CRN
        @test tbl1.values != tbl3.values  # stochastic across seeds

        u_surv = IndividualsUtility(:state_0)
        @test isfinite(crn_correlation(tbl1, u_surv))

        dp = ca_decision_problem(prob, actions, draws; utility=u_surv,
                                 action_costs=(bau=0.0, suppress=12.0, cull_t4=18.0),
                                 replicates=4, seed=2026, baseline=:bau)
        @test dp isa DecisionProblem

        eu_res = decide(dp, MaxExpectedUtility())
        @test !isempty(eu_res.chosen)
        @test all(isfinite, eu_res.scores)
        eu_est = expected_utility_estimates(dp)
        @test length(eu_est) == 3
        @test [e.value for e in eu_est] ≈ eu_res.scores atol = 1e-12

        v_evpi = evpi(dp)
        @test isfinite(v_evpi) && v_evpi >= 0.0
        v_evpi_sa = evpi(dp, SampleAverage())
        @test v_evpi_sa isa VOIEstimate
        @test v_evpi_sa.value ≈ v_evpi atol = 1e-10

        # Robust rules over ScenarioSet
        dp_scen = DecisionProblem(dp.payoff,
                                  ScenarioSet(DecisionAnalysis.state_labels(tbl1));
                                  baseline=:bau)
        @test !isempty(decide(dp_scen, Maximin()).chosen)
        @test !isempty(decide(dp_scen, MinimaxRegret()).chosen)

        # Observation-based EVSI with Detection + Footprint
        F = footprint(MapGrid(10, 10), MapGrid((5, 5); spacing=2))
        obs = Observation(Detection(0.02, 0.9); signal=s -> s == 1 || s == 2, footprint=F)
        study = ca_observation_study(prob, obs; times=[4, 8], n_mc=4, mc_seed=17)
        θ_ex = (; β=0.4, γ=0.15)
        d1 = simulate_study(Xoshiro(11), study, θ_ex)
        d2 = simulate_study(Xoshiro(11), study, θ_ex)
        @test d1.reports == d2.reports
        @test length(d1.reports) == 2
        ll = study_loglikelihood(study, d1, θ_ex)
        @test isfinite(ll) && ll <= 0.0

        ss = SummaryStatistics(dp, study; seed=31)
        e_ss = evsi(dp, ss)
        @test e_ss isa VOIEstimate
        @test isfinite(e_ss.value) && e_ss.value >= -1e-6

        is_s = ImportanceSampling(dp, study; seed=31, datasets=8)
        e_is = evsi(dp, is_s)
        @test e_is isa VOIEstimate
        @test isfinite(e_is.value) && e_is.value >= -1e-6

        @test_throws ArgumentError study_posterior(Xoshiro(1), study, d1, (;))
    end

    @testset "GraphSpace stochastic CA: outcomes, EVPI, and Detection EVSI" begin
        # 12-patch metapopulation ring with chords
        edges = vcat([(i, mod1(i + 1, 12)) for i in 1:12], [(1, 7), (4, 10)])
        gspace = GraphSpace(12, edges)
        g_rule = LocalRule(GraphNeighbours(); states=Int8(0):Int8(2)) do c, n, ctx
            if c == 0
                k = count(==(1), n)
                return k > 0 && bernoulli(ctx, 1 - (1 - ctx.p.β)^k, 1) ? Int8(1) : Int8(0)
            elseif c == 1
                return bernoulli(ctx, ctx.p.γ, 2) ? Int8(2) : Int8(1)
            end
            return c
        end
        u0_g = zeros(Int8, 12)
        u0_g[1] = 1
        gprob = CAProblem(g_rule, u0_g, 10, (β=0.3, γ=0.15); space=gspace, seed=2)

        # Quarantine mask freezes hub patch 7 vs parameter intervention vs none
        q_mask = trues(12)
        q_mask[7] = false
        g_actions = [:bau => no_intervention,
                     :quarantine_hub => (mask=q_mask,),
                     :treat => (p=(γ=0.55,),)]
        g_draws = (β=collect(range(0.10, 0.70; length=16)),
                   γ=fill(0.15, 16))

        gtbl = outcomes(gprob, g_actions, g_draws; replicates=4, seed=88, on_error=:throw)
        @test run_counts(gtbl) == (runs=16 * 3 * 4, ok=16 * 3 * 4, failed=0, absent=0)

        gdp = ca_decision_problem(gprob, g_actions, g_draws; utility=:state_0,
                                  action_costs=(bau=0.0, quarantine_hub=0.8, treat=2.0),
                                  replicates=4, seed=88, baseline=:bau)
        @test isfinite(evpi(gdp)) && evpi(gdp) >= 0.0
        @test !isempty(decide(gdp, MaxExpectedUtility()).chosen)

        # Partial sentinel graph survey (observe 6 of 12 patches)
        sentinel_mask = [isodd(i) for i in 1:12]
        g_obs = Observation(Detection(0.05, 0.85); signal=s -> s == 1)
        g_study = ca_observation_study(gprob, g_obs; times=5, mask=sentinel_mask, n_mc=4,
                                       mc_seed=9)
        rep = simulate_study(Xoshiro(5), g_study, (; β=0.35, γ=0.15))
        @test count(ismissing, rep.reports[1]) == 6
        @test isfinite(study_loglikelihood(g_study, rep, (; β=0.35, γ=0.15)))

        g_evsi = evsi(gdp, SummaryStatistics(gdp, g_study; seed=41))
        @test g_evsi isa VOIEstimate
        @test isfinite(g_evsi.value) && g_evsi.value >= -1e-6
    end

    @testset "LayeredState CA + GaussianError EVSI + 1D Misclassification + EventRule" begin
        # 2D layered host-pathogen CA
        lay_rule = LocalRule(VonNeumann(1)) do c, n, ctx
            mean_inf = sum(x.infected for x in n) / length(n)
            new_inf = clamp(c.infected + ctx.p.r * mean_inf * c.host - ctx.p.d * c.infected,
                            0.0, 1.0)
            new_host = clamp(c.host - 0.3 * new_inf, 0.0, 1.0)
            return (host=new_host, infected=new_inf)
        end
        u0_lay = (host=ones(Float64, 6, 6), infected=zeros(Float64, 6, 6))
        u0_lay.infected[3, 3] = 0.4
        lprob = CAProblem(lay_rule, u0_lay, 8, (r=0.4, d=0.1); seed=1)

        l_actions = [:bau => no_intervention,
                     :spray => (p=(d=0.45,),),
                     :thin => (p=(r=0.2,),)]
        l_draws = (r=collect(range(0.15, 0.75; length=16)), d=fill(0.1, 16))
        ldp = ca_decision_problem(lprob, l_actions, l_draws;
                                  utility=o -> o.host - 0.5 * o.infected,
                                  action_costs=(bau=0.0, spray=3.0, thin=1.5),
                                  replicates=1, seed=12, baseline=:bau)
        @test isfinite(evpi(ldp)) && evpi(ldp) >= 0.0

        # GaussianError sensor over layered state
        l_obs = Observation(GaussianError(0.05); signal=cell -> cell.infected)
        l_study = ca_observation_study(lprob, l_obs; times=4, n_mc=1)
        l_ss = SummaryStatistics(ldp, l_study; seed=19)
        l_evsi = evsi(ldp, l_ss)
        @test l_evsi isa VOIEstimate
        @test isfinite(l_evsi.value) && l_evsi.value >= -1e-6

        l_is = ImportanceSampling(ldp, l_study; seed=19, datasets=8)
        @test isfinite(evsi(ldp, l_is).value)

        # 1D lattice + Misclassification observation study
        rule1d = LocalRule(VonNeumann(1); states=Int8(0):Int8(1)) do c, n, ctx
            c == 0 && return bernoulli(ctx, ctx.p.p_col * count(==(1), n) / 2, 1) ?
                             Int8(1) : Int8(0)
            return bernoulli(ctx, ctx.p.p_ext, 2) ? Int8(0) : Int8(1)
        end
        u0_1d = zeros(Int8, 16)
        u0_1d[8] = 1
        prob1d = CAProblem(rule1d, u0_1d, 6, (p_col=0.4, p_ext=0.1); space=Torus(16),
                           seed=3)
        M_conf = [0.9 0.1; 0.15 0.85]
        obs1d = Observation(Misclassification(M_conf; classes=(Int8(0), Int8(1))))
        study1d = ca_observation_study(prob1d, obs1d; times=4, n_mc=2)
        dp1d = ca_decision_problem(prob1d,
                                   [:bau => no_intervention,
                                    :protect => (p=(p_ext=0.02,),)],
                                   (; p_col=collect(range(0.1, 0.8; length=12)));
                                   utility=:state_1, action_costs=(bau=0.0, protect=1.5),
                                   replicates=2, seed=5, baseline=:bau)
        @test isfinite(evsi(dp1d, SummaryStatistics(dp1d, study1d; seed=7)).value)

        # Continuous-time EventRule with states preserves fixed outcome keys under Gillespie
        er = EventRule(VonNeumann(1); states=Int8(0):Int8(2)) do c, n, ctx
            if c == 0
                k = count(==(1), n)
                return k > 0 ? (ctx.p.β * k => Int8(1),) : ()
            elseif c == 1
                return (ctx.p.γ => Int8(2),)
            end
            return ()
        end
        eu0 = zeros(Int8, 6, 6)
        eu0[3, 3] = 1
        eprob = CAProblem(er, eu0, 2.0, (β=0.6, γ=0.4); seed=1)
        etbl = outcomes(eprob, [:bau => no_intervention, :boost_rec => (p=(γ=1.2,),)],
                        (; β=[0.3, 0.8]); replicates=3, seed=9, on_error=:throw)
        @test run_counts(etbl) == (runs=12, ok=12, failed=0, absent=0)
        @test :state_2 in DecisionAnalysis.outcome_names(etbl)
    end
end
