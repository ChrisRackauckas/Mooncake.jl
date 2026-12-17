using Pkg
Pkg.activate(@__DIR__)
Pkg.develop(; path=joinpath(@__DIR__, "..", "..", ".."))

using AllocCheck, FunctionWrappers, JET, Mooncake, StableRNGs, Test
using Mooncake.TestUtils: test_rule, test_tangent_interface, test_tangent_splitting
using FunctionWrappers: FunctionWrapper

mutable struct MutableGain
    a::Float64
end
(g::MutableGain)(x) = g.a * x

@testset "function_wrappers" begin
    include("forward_storage.jl")

    # `test_rule` rebuilds reverse tangents per call; a prepared cache reuses them.
    @testset "reverse cache refuses a rebound wrapper" begin
        FW = FunctionWrapper{Float64,Tuple{Float64}}
        call_both(w, h, x) = w(x) + h(x)
        m1, m2, m3 = MutableGain(3.0), MutableGain(7.0), MutableGain(5.0)
        fw = FW(m1)
        cache = Mooncake.prepare_gradient_cache(call_both, fw, m3, 2.0)
        expected = Mooncake.value_and_gradient!!(
            Mooncake.build_rrule(call_both, fw, m3, 2.0), call_both, fw, m3, 2.0
        )
        for w in (fw, FW(m1))
            r = Mooncake.value_and_gradient!!(cache, call_both, w, m3, 2.0)
            @test Mooncake.TestUtils.has_equal_data(r, expected)
        end
        refused = r"different callable"
        @test_throws refused Mooncake.value_and_gradient!!(
            cache, call_both, FW(m2), m2, 2.0
        )
        fw.obj[] = m2
        FunctionWrappers.reinit_wrapper(fw)
        @test_throws refused Mooncake.value_and_gradient!!(cache, call_both, fw, m2, 2.0)
        capture(a) = x -> sum(a) * x
        call(w, x) = w(x)
        cache = Mooncake.prepare_gradient_cache(call, FW(capture([1.0])), 2.0)
        w = FW(capture([1.0, 2.0]))
        @test_throws refused Mooncake.value_and_gradient!!(cache, call, w, 2.0)
    end

    # Tangent interface tests.
    rng = StableRNG(123)
    _data = Ref{Float64}(5.0)
    @testset "$p" for p in Any[
        FunctionWrapper{Float64,Tuple{Float64}}(sin),
        FunctionWrapper{Float64,Tuple{Float64}}(x -> x * _data[]),
    ]
        test_tangent_interface(rng, p)
        test_tangent_splitting(rng, p)

        # Check that we can run `to_cr_tangent` on tangents for FunctionWrappers.
        t = Mooncake.zero_tangent(p)
        @test Mooncake.to_cr_tangent(t) === t
    end

    for mode in (Mooncake.ForwardMode, Mooncake.ReverseMode)
        Mooncake.TestUtils.run_hand_written_rule_test_cases(
            StableRNG, Val(:function_wrappers), mode
        )
    end

    # Rule testing.
    @testset "$(typeof(fargs))" for (interface_only, perf_flag, is_primitive, fargs...) in [
        (false, :none, true, FunctionWrapper{Float64,Tuple{Float64}}, sin),
        (false, :none, true, FunctionWrapper{Float64,Tuple{Float64}}(sin), 5.0),
        (
            false,
            :none,
            false,
            function (x, y)
                p = FunctionWrapper{Float64,Tuple{Float64}}(x -> x * y)
                out = 0.0
                for _ in 1:1_000
                    out += p(x)
                end
                return out
            end,
            5.0,
            4.0,
        ),
        (
            false,
            :none,
            false,
            function (x::Vector{Float64}, y::Float64)
                p = FunctionWrapper{Float64,Tuple{Float64}}(x -> x * y)
                out = 0.0
                for _x in x
                    out += p(_x)
                end
                return out
            end,
            randn(100),
            randn(),
        ),
        # Test constructing a FunctionWrapper with Nothing return type (#1005)
        (
            false,
            :none,
            true,
            FunctionWrapper{
                Nothing,Tuple{Vector{Float64},Vector{Float64},Vector{Float64},Float64}
            },
            (du, u, p, t) -> (du[1]=p[1] * u[1]; nothing),
        ),
        # Test calling a FunctionWrapper with Nothing return type (#1005)
        (
            false,
            :none,
            true,
            FunctionWrapper{
                Nothing,Tuple{Vector{Float64},Vector{Float64},Vector{Float64},Float64}
            }(
                (du, u, p, t) -> (du[1]=p[1] * u[1]; nothing)
            ),
            [0.0],
            [1.0],
            [2.0],
            0.5,
        ),
    ]
        test_rule(rng, fargs...; perf_flag, is_primitive, interface_only)
    end
end
