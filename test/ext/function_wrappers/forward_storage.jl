struct WrapperGain
    a::Float64
end
(g::WrapperGain)(x) = g.a * x

struct WrapperHold{W}
    w::W
end
(h::WrapperHold)(x) = h.w(x)
mutable struct MutableWrapperHold{W}
    w::W
end
mutable struct WrapperAccumulator
    a::Float64
end
(f::WrapperAccumulator)(x::Float64) = (f.a += x)
function Mooncake.hand_written_rule_test_cases(rng_ctor, ::Val{:function_wrappers})
    FW = FunctionWrapper{Float64,Tuple{Float64}}
    gain = FW(WrapperGain(3.0))
    # Forward storage lifted from `gain` must refuse a wrapper over another callable.
    v = Mooncake.tangent(Mooncake.zero_lifted(Val(1), gain))
    refused = (
        throws=(; err=ArgumentError, msg="different callable"),
        mode=Mooncake.ForwardMode,
        chunk_size=1,
    )
    cases = Any[
        (false, :none, (;), FW(WrapperAccumulator(1.0)), 2.0),
        (false, :none, (;), gain, 0.5),
        (false, :none, refused, Mooncake.Lifted{FW,1}(FW(WrapperGain(7.0)), v), 2.0),
        (false, :none, refused, Mooncake.Lifted{FW,1}(FW(sin), v), 2.0),
    ]
    for T in (FunctionWrapper{Float64,Tuple{Any}}, FunctionWrapper{Any,Tuple{Float64}})
        push!(cases, (false, :none, (mode=Mooncake.ForwardMode,), T(WrapperGain(3.0)), 2.0))
    end
    return cases, Any[]
end

@testset "forward wrapper storage" begin
    FW = FunctionWrapper{Float64,Tuple{Float64}}
    fw = FW(WrapperGain(3.0))
    call_twice(t, x) = t[1](x) + t[2](x)
    for w in (fw, FW(WrapperHold(fw))), N in (1, 8)
        cache = Mooncake.prepare_derivative_cache(
            call_twice, (w, w), 0.5; config=Mooncake.Config(chunk_size=N)
        )
        y, g = Mooncake.value_and_gradient!!(cache, call_twice, (w, w), 0.5)
        yr, gr = Mooncake.value_and_gradient!!(
            Mooncake.prepare_gradient_cache(call_twice, (w, w), 0.5),
            call_twice,
            (w, w),
            0.5,
        )
        @test y == yr == 3.0
        @test Mooncake.TestUtils.has_equal_data(g, gr)
        @test g[2][1] === g[2][2]
    end
    @testset "native seed writes" begin
        lifted_jvp(t) = Mooncake.tangent(
            Mooncake.frule!!(Mooncake.lift(fw, t), Mooncake.lift(2.0, 0.0)), 1
        )
        dfw, seed = Mooncake.zero_tangent(fw), Mooncake.zero_tangent(fw)
        seed.dobj_ref[] = Mooncake.Tangent((a=1.0,))
        for _ in 1:2
            dfw.dobj_ref[] = seed.dobj_ref[]
            @test lifted_jvp(dfw) == 2
            Mooncake.set_to_zero!!(dfw)
            @test lifted_jvp(dfw) == 0
            Mooncake.increment!!(dfw, seed)
            @test lifted_jvp(dfw) == 2
        end
        @test lifted_jvp(Mooncake._scale(2.0, dfw)) == 4
    end
    @testset "repeated wrapper containers" begin
        held(a, b, x) = a.w(x) + b.w(x)
        indexed(a, b, x) = a[1](x) + b[1](x)
        referenced(a, b, x) = a[](x) + b[](x)
        for (wrap, f) in
            ((MutableWrapperHold, held), (w -> [w], indexed), (Ref, referenced))
            for obj in (sin, WrapperGain(3.0)), N in (1, 8)
                h = wrap(FW(obj))
                # A cache clamps this one-dimensional stateless case to width 1.
                cache = if N == 1
                    Mooncake.prepare_derivative_cache(f, h, h, 2.0)
                else
                    Mooncake.build_frule(f, h, h, 2.0; chunk_size=N)
                end
                args = (
                    Mooncake.zero_lifted(Val(N), f),
                    Mooncake.zero_lifted(Val(N), h),
                    Mooncake.zero_lifted(Val(N), h),
                    Mooncake.basis_lifted!!(
                        Mooncake.zero_lifted(Val(N), 2.0), ntuple(_ -> 1, N)
                    ),
                )
                # Both positions carry the same zero direction, so they agree.
                out = Mooncake.value_and_derivative!!(cache, args...)
                y, dy = obj === sin ? (sin(2.0), cos(2.0)) : (6.0, 3.0)
                @test Mooncake.primal(out) ≈ 2y
                @test Mooncake.tangent(out, 1) ≈ 2dy
            end
        end
    end
    # A wrapped capture can share derivative storage with another argument.
    a = [3.0]
    fw = FW(x -> a[1] * x)
    @test Mooncake.tangent_dim((fw, a)) == 1
    @testset "shared capture" begin
        call_shared(w, a) = w(a[1])
        rule = Mooncake.build_frule(call_shared, fw, a)
        for factory in (
            x -> Mooncake.zero_lifted(Val(1), x),
            x -> Mooncake.lift(x, Mooncake.zero_tangent(x)),
        )
            seed = Mooncake.basis_lifted!!(factory((call_shared, fw, a)), (1,))
            _, tw, ta = Mooncake.tangent(seed, 1)
            @test only(values(tw.dobj_ref[].fields)) === ta
            args = map(
                (p, v) -> Mooncake.Lifted{typeof(p),1}(p, v),
                Mooncake.primal(seed),
                Mooncake.tangent(seed),
            )
            output = rule(args...)
            @test (Mooncake.primal(output), Mooncake.tangent(output, 1)) == (9.0, 6.0)
        end
    end
end
