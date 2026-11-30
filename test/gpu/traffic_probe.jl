# Calibration kernels for memory traffic per instruction: each has an answer known before the run
# (the table at the end). Run as a script under Nsight Compute with the `:traffic` preset and
# `profile_from_start = false`: warm-up launches stay outside the window, one launch of each kernel
# is inside `hw_counter_window`. With GPUDIAGNOSTICS_TRAFFIC_DUMP=<dir> it profiles nothing and writes
# the package's own listing of each kernel to <dir>/<kernel>.sass. Included from another file it only
# defines the kernels and `traffic_launches`. NVIDIA only (`@cuda` and `maxregs`).
using KernelAbstractions, Adapt, CUDA, GPUDiagnostics, Random
using Base.Cartesian: @nexprs
# (the backend and the data are made below: the file can be included for its kernels alone)

# unit stride: a warp reads 32 consecutive Float32 = 128 B = 4 sectors per request
@kernel function traffic_unit!(out, @Const(x), @Const(y))
    i = @index(Global, Linear)
    @inbounds out[i] = x[i] + y[i]
end
# stride 8 Float32 = 32 B: every thread of a warp lands in its own sector, 32 sectors per request
@kernel function traffic_stride!(out, @Const(x))
    i = @index(Global, Linear)
    @inbounds out[i] = x[8i - 7]
end
# gather through a random permutation: about 32 sectors per request on x, 4 on idx
@kernel function traffic_gather!(out, @Const(x), @Const(idx))
    i = @index(Global, Linear)
    @inbounds out[i] = x[idx[i]]
end
# private array: a 64-element tuple read niter times at a run-time index
@kernel function traffic_private!(out, @Const(x), @Const(idx), niter)
    i = @index(Global, Linear)
    @inbounds begin
        t = ntuple(k -> x[i] * k, Val(64))
        k0 = idx[i]
        s = 0.0f0
        for j in Int32(1):niter
            s += t[((k0 + j) & Int32(63)) + Int32(1)]
        end
        out[i] = s
    end
end
# call ABI: an aggregate passed to a device function that is not inlined, which reads it through
# a generic load
@noinline traffic_callee(t::NTuple{16, Float64}, j::Int32) = @inbounds t[(j & Int32(15)) + Int32(1)] * 2.0
@kernel function traffic_call!(out, @Const(x), @Const(idx))
    i = @index(Global, Linear)
    @inbounds begin
        t = ntuple(k -> x[i] * k, Val(16))
        out[i] = traffic_callee(t, idx[i])
    end
end
# spills without a cap: 140 Float64 values live across the loop need 280 registers of 255
@kernel function traffic_wide!(out, @Const(x), niter)
    i = @index(Global, Linear)
    @inbounds begin
        @nexprs 140 k -> v_k = x[i] * (0.1 * k)
        for _ in Int32(1):niter
            w = v_1
            @nexprs 139 k -> v_k = fma(v_k, v_{k + 1}, 0.5)
            v_140 = fma(v_140, w, 0.5)
        end
        s = 0.0
        @nexprs 140 k -> s += v_k
        out[i] = s
    end
end
# spills under a cap: 24 Float64 values live across the loop, 32 registers
function traffic_spill(out, x, n)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds if i <= length(out)
        @nexprs 24 k -> v_k = x[i] * (0.1 * k)
        for _ in Int32(1):n
            w = v_1
            @nexprs 23 k -> v_k = fma(v_k, v_{k + 1}, 0.5)
            v_24 = fma(v_24, w, 0.5)
        end
        s = 0.0
        @nexprs 24 k -> s += v_k
        out[i] = s
    end
    return
end

"""
    traffic_launches(backend; N = 2^20, M = 2^16, niter = Int32(16)) -> Vector{Pair{String, Function}}

The probe's launches, `name => closure`, one per kernel, on data made here. `N` threads (N ÷ 32
warps) for the three global-memory kernels, `M` for the others.
"""
function traffic_launches(backend; N = 2^20, M = 2^16, niter = Int32(16))
    Random.seed!(1)
    x = Adapt.adapt(backend, rand(Float32, N)); y = Adapt.adapt(backend, rand(Float32, N)); out = similar(x)
    xs = Adapt.adapt(backend, rand(Float32, 8N))
    perm = Adapt.adapt(backend, Int32.(randperm(N)))
    xp = Adapt.adapt(backend, rand(Float32, M)); outp = similar(xp); idxp = Adapt.adapt(backend, rand(Int32(0):Int32(63), M))
    xd = Adapt.adapt(backend, rand(Float64, M)); outd = similar(xd)
    return [
        "traffic_unit" => () -> traffic_unit!(backend, 256)(out, x, y; ndrange = N),
        "traffic_stride" => () -> traffic_stride!(backend, 256)(out, xs; ndrange = N),
        "traffic_gather" => () -> traffic_gather!(backend, 256)(out, x, perm; ndrange = N),
        "traffic_private" => () -> traffic_private!(backend, 256)(outp, xp, idxp, niter; ndrange = M),
        "traffic_call" => () -> traffic_call!(backend, 256)(outd, xd, idxp; ndrange = M),
        "traffic_wide" => () -> traffic_wide!(backend, 256)(outd, xd, niter; ndrange = M),
        "traffic_spill" => () -> (@cuda threads = 256 blocks = cld(M, 256) maxregs = 32 traffic_spill(outd, xd, niter)),
    ]
end

function traffic_probe_main()
    backend = CUDABackend()
    launches = traffic_launches(backend)
    launch_all() = foreach(l -> (last(l)(); KernelAbstractions.synchronize(backend)), launches)
    launch_all(); launch_all()      # compile and warm up: never profiled under profile_from_start = false
    dump = get(ENV, "GPUDIAGNOSTICS_TRAFFIC_DUMP", "")
    if isempty(dump)
        hw_counter_window(launch_all, backend)
        println("traffic_probe: ", length(launches), " launches in the window; profiler_attached=", something(profiler_attached(), "nothing"))
    else
        mkpath(dump)
        seen = Set{String}()
        for ck in compiled_kernels(launch_all, backend; pattern = r"traffic_")
            ck.name in seen && continue
            push!(seen, ck.name)
            stem = replace(ck.name, r"^#?(gpu_)?" => "", r"[^A-Za-z0-9_]" => "")
            r = kernel_resources(backend, ck)
            m = kernel_instruction_mix(backend, ck; dump = joinpath(dump, stem * ".sass"), ir = false)
            println("traffic_probe: ", stem, " ", m.target, " ", r.registers, " registers, ", m.total, " instructions, tagged spill bytes ",
                m.memory.spill_store_bytes, "/", m.memory.spill_load_bytes)
        end
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && traffic_probe_main()

# Expected, as executed warp-level totals (written before the first run; N/32 = 32768 warps for the
# first three kernels, M/32 = 2048 for the others):
#   unit     global loads 2 x 32768, stores 32768, nothing local; sectors of each load = ideal = 4 x 32768 = 131072
#   stride   global loads 32768; sectors of the x load 32 x 32768 = 1048576 against 131072 ideal
#   gather   global loads 2 x 32768; sectors of the x load about 32 x 32768 (two lanes can share a sector)
#            against 131072 ideal; the idx load 131072 = ideal
#   private  local loads through the run-time index 2048 x 16 = 32768, none of them a spill (the local stores
#            that fill the tuple depend on the compiler: 2048 x 32 on sm_90, where the 64 Float32 go in pairs)
#   call     local stores 2048 x 16 for the aggregate; the callee's 2048 reads are generic loads that the tool
#            resolves to local; no tagged spill and a spill counter of 0
#   wide     every local access a tagged spill; executed count on the tagged instructions = the spill counter
#   spill    the same under maxregs = 32
