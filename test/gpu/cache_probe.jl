# Kernels whose cache traffic is known before the run (the table at the end), for the per-kernel cache
# view (`cache_traffic`) and its checks. Run as a script under Nsight Compute with
# `set = (:traffic, :caches)` and `profile_from_start = false`: warm-up launches stay outside the window,
# one launch of each kernel is inside `hw_counter_window`. With GPUDIAGNOSTICS_CACHE_DUMP=<dir> it profiles
# nothing and writes the package's own listing of each kernel to <dir>/<kernel>.sass. With
# GPUDIAGNOSTICS_CACHE_PID=<file> it writes its process id there, so the hardware test can tell this
# process from others on the device. Included from another file it only defines the kernels and
# `cache_launches`. NVIDIA only (`CUDA.atomic_add!` and the generic pointer).
using KernelAbstractions, Adapt, CUDA, GPUDiagnostics, Random

# unit stride: 4 sectors per warp read and 4 written, nothing to hit in L1
@kernel function cache_stream!(out, @Const(x))
    i = @index(Global, Linear)
    @inbounds out[i] = x[i]
end
# a 4 KiB table read by every warp: nearly every sector is found in L1 after the first read on an SM
@kernel function cache_table!(out, @Const(t), mask)
    i = @index(Global, Linear)
    @inbounds out[i] = t[((i - 1) & mask) + 1]
end
# private array: a 64-element tuple read niter times at a run-time index, so local loads and stores
@kernel function cache_private!(out, @Const(x), @Const(idx), niter)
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
# an atomic add whose result is unused (a reduction, RED) and one whose old value is stored (ATOMG)
@kernel function cache_red!(a)
    i = @index(Global, Linear)
    @inbounds CUDA.atomic_add!(pointer(a, i), 1.0f0)
end
@kernel function cache_atom!(out, a)
    i = @index(Global, Linear)
    @inbounds out[i] = CUDA.atomic_add!(pointer(a, i), 1.0f0)
end
# a load through a generic pointer to global memory, in a device function that is not inlined: the
# instruction names no address space (SASS LD), the profiler resolves it to global
@noinline cache_gload(p::Core.LLVMPtr{Float32, 0}, i::Int32) = unsafe_load(p, i, Val(4))
@kernel function cache_generic!(out, x)
    i = @index(Global, Linear)
    @inbounds out[i] = cache_gload(reinterpret(Core.LLVMPtr{Float32, 0}, pointer(x)), Int32(i))
end
# warps 2k and 2k + 1 write alternate words of the same 64: lane l of the first writes word 2l, lane l of the second
# word 2l + 1. Every sector is written by two requests, each to half of its words, and no word is written twice.
@kernel function cache_pair_store!(out, @Const(x))
    i = @index(Global, Linear)
    @inbounds out[64 * ((i - 1) >> 6) + 2 * ((i - 1) & 31) + (((i - 1) >> 5) & 1) + 1] = x[i]
end

"""
    cache_launches(backend; N = 2^20, M = 2^16, niter = Int32(16)) -> Vector{Pair{String, Function}}

The probe's launches, `name => closure`, one per kernel, on data made here: `N` threads for the
stream, the atomics, the generic load and the paired store, `2N` for the table, `M` for the
private array.
"""
function cache_launches(backend; N = 2^20, M = 2^16, niter = Int32(16))
    Random.seed!(1)
    x = Adapt.adapt(backend, rand(Float32, N)); out = similar(x)
    t = Adapt.adapt(backend, rand(Float32, 1024)); outt = Adapt.adapt(backend, zeros(Float32, 2N))
    xp = Adapt.adapt(backend, rand(Float32, M)); outp = similar(xp); idxp = Adapt.adapt(backend, rand(Int32(0):Int32(63), M))
    acc = Adapt.adapt(backend, zeros(Float32, N)); outa = similar(acc)
    xg = Adapt.adapt(backend, rand(Float32, N)); outg = similar(xg); outs = Adapt.adapt(backend, zeros(Float32, N))
    return [
        "cache_stream" => () -> cache_stream!(backend, 256)(out, x; ndrange = N),
        "cache_table" => () -> cache_table!(backend, 256)(outt, t, 1023; ndrange = 2N),
        "cache_private" => () -> cache_private!(backend, 256)(outp, xp, idxp, niter; ndrange = M),
        "cache_red" => () -> cache_red!(backend, 256)(acc; ndrange = N),
        "cache_atom" => () -> cache_atom!(backend, 256)(outa, acc; ndrange = N),
        "cache_generic" => () -> cache_generic!(backend, 256)(outg, xg; ndrange = N),
        "cache_pair_store" => () -> cache_pair_store!(backend, 256)(outs, x; ndrange = N),
    ]
end

function cache_probe_main()
    backend = CUDABackend()
    pidfile = get(ENV, "GPUDIAGNOSTICS_CACHE_PID", "")
    isempty(pidfile) || write(pidfile, string(getpid()))
    launches = cache_launches(backend)
    launch_all() = foreach(l -> (last(l)(); KernelAbstractions.synchronize(backend)), launches)
    launch_all(); launch_all()      # compile and warm up: never profiled under profile_from_start = false
    dump = get(ENV, "GPUDIAGNOSTICS_CACHE_DUMP", "")
    if isempty(dump)
        hw_counter_window(launch_all, backend)
        println("cache_probe: ", length(launches), " launches in the window; profiler_attached=", something(profiler_attached(), "nothing"))
    else
        mkpath(dump)
        seen = Set{String}()
        for ck in compiled_kernels(launch_all, backend; pattern = r"cache_")
            ck.name in seen && continue
            push!(seen, ck.name)
            stem = replace(ck.name, r"^#?(gpu_)?" => "", r"[^A-Za-z0-9_]" => "")
            m = kernel_instruction_mix(backend, ck; dump = joinpath(dump, stem * ".sass"), ir = false)
            println("cache_probe: ", stem, " ", m.target, " ", m.total, " instructions")
        end
    end
end
abspath(PROGRAM_FILE) == (@__FILE__) && cache_probe_main()

# Expected (written before the first run; N = 2^20 threads, N/32 = 32768 warps; 32-byte sectors):
#   stream      global loads and stores 4 per warp: requested 131072 each; no L1 hit; L2 receives 131072 read and
#               131072 write sectors (both checks 0); from empty caches DRAM reads the 4 MiB of x once
#   table       2N threads read a 1024-element table, 4 sectors per warp: requested 262144, of which L1 serves
#               nearly all (one fetch of the 128 sectors per SM); DRAM reads a few kiB, far below the 8 MiB requested
#   private     local loads at a run-time index and the stores that fill the tuple; most local loads hit L1;
#               stores reach L2 one for one (stores check 0), loads at most requested minus hits (loads check <= 0)
#   red         a reduction per thread on its own word: global atomic, 4 sectors per warp, 131072 requested and
#               received by L2 (atomics check 0)
#   atom        the same with the old value stored: 131072 atomic and 131072 store sectors, both checks 0
#   generic     a generic load (SASS LD) that goes to global memory: in the global-load class, 131072 sectors
#   pair_store  (after the first capture: the kernel was changed so that no word is written twice) two warps each
#               write half of the words of the same 8 sectors: 8 sectors per warp requested, 262144 in all, of which
#               131072 are distinct; L2 receives between the two (stores check <= 0)
