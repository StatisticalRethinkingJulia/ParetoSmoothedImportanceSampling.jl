using ParetoSmoothedImportanceSampling
using Distributions, Random, Statistics
using Test

# These tests don't need CmdStan.

@testset "psislw: smoothing keeps the order of the weights" begin
    lw = rand(MersenneTwister(1), TDist(3), 1000, 5)
    lwp, ks = psislw(lw)
    @test length(ks) == 5
    for i in axes(lw, 2)
        @test issorted(lwp[sortperm(lw[:, i]), i])
        @test sum(exp, lwp[:, i]) ≈ 1
    end

    lwp1, k1 = psislw(lw[:, 1])
    @test lwp1 ≈ lwp[:, 1]
    @test k1 ≈ ks[1]
end

@testset "psisloo: matches exact leave-one-out" begin
    # y[i] ~ Normal(mu, 1) with a flat prior on mu: both the posterior and the
    # leave-one-out predictive densities are known exactly.
    y = [-1.2, -0.5, 0.0, 0.3, 0.4, 0.9, 1.1, 3.0]
    n = length(y)
    mu = rand(MersenneTwister(2), Normal(mean(y), 1 / sqrt(n)), 20_000)
    log_lik = logpdf.(Normal.(mu, 1), y')
    exact = [logpdf(Normal(mean(y[1:end .!= i]), sqrt(1 + 1 / (n - 1))), y[i]) for i in 1:n]

    loo, loos, ks = psisloo(log_lik)
    @test loo ≈ sum(loos)
    @test length(loos) == length(ks) == n
    @test maximum(abs, loos .- exact) < 0.03
end
