# CUDA-only section of runtests.jl (uses its `backend`): the ISA report under a register cap.
# 24 Float64 values live across the loop need far more than 32 registers, so a cap of 32 binds:
# the report must show the capped, spilling binary, not the uncapped one (issue #41).
using Base.Cartesian: @nexprs

function gpudiag_capped_kernel(out, x, n)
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

@testset "register cap: the ISA report describes the capped binary" begin
    xs = CUDA.rand(Float64, 4096); outs = similar(xs)
    launch_free() = (@cuda threads = 256 blocks = 16 gpudiag_capped_kernel(outs, xs, Int32(10)); CUDA.synchronize())
    launch_capped() = (@cuda threads = 256 blocks = 16 maxregs = 32 gpudiag_capped_kernel(outs, xs, Int32(10)); CUDA.synchronize())
    free, capped = map((launch_free, launch_capped)) do launch
        kernel_resources(backend, only(compiled_kernels(launch, backend; pattern = r"gpudiag_capped_kernel")))
    end
    @info "register cap" free = free.registers capped = capped.registers spill = capped.isa["spill_store_bytes"]
    @test free.registers > 32 && free.isa["spill_store_bytes"] == 0
    @test capped.registers <= 32 && capped.isa["spill_store_bytes"] > 0
    # the listing tags the spills: every local access of the capped binary is one, none in the free one
    mixes = map((launch_free, launch_capped)) do launch
        kernel_instruction_mix(backend, only(compiled_kernels(launch, backend; pattern = r"gpudiag_capped_kernel")); ir = false)
    end
    @test mixes[1].memory.local_store == 0
    @test mixes[2].memory.spill_store > 0 && mixes[2].memory.spill_store == mixes[2].memory.local_store
    @test mixes[2].hot_loop.memory.spill_load > 0
    # the tags are the allocator's own account: their bytes are what ptxas reports, summed over the kernel's functions
    ptxas_spills(r, op) = sum(r.isa[string(part, "spill_", op, "_bytes")] for part in ("", "callee_", "exception_helper_"))
    @test mixes[2].memory.spill_store_bytes == ptxas_spills(capped, "store")
    @test mixes[2].memory.spill_load_bytes == ptxas_spills(capped, "load")
    # every access has its offset in the kernel's code, and names the function it is in
    @test all(a -> !ismissing(a.offset), mixes[2].accesses) && allunique(a.offset for a in mixes[2].accesses)
    @test all(a -> !isempty(a.function_name), mixes[2].accesses)
    for r in (free, capped)
        @test r.isa["ptxas_registers"] == r.registers && r.isa["ptxas_matches_attributes"] === true
    end
end

# The same body as a device function that is not inlined: the spills are then the callee's, which
# ptxas reports apart from the entry function's and the listing files under the callee's name.
@noinline function gpudiag_spilling_callee(x0::Float64, n::Int32)
    @nexprs 24 k -> v_k = x0 * (0.1 * k)
    for _ in Int32(1):n
        w = v_1
        @nexprs 23 k -> v_k = fma(v_k, v_{k + 1}, 0.5)
        v_24 = fma(v_24, w, 0.5)
    end
    s = 0.0
    @nexprs 24 k -> s += v_k
    return s
end
function gpudiag_calling_kernel(out, x, n)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds if i <= length(out)
        out[i] = gpudiag_spilling_callee(x[i], n)
    end
    return
end

@testset "register cap: spills in a device function that was not inlined" begin
    xs = CUDA.rand(Float64, 4096); outs = similar(xs)
    launch() = (@cuda threads = 256 blocks = 16 maxregs = 32 gpudiag_calling_kernel(outs, xs, Int32(10)); CUDA.synchronize())
    ck = only(compiled_kernels(launch, backend; pattern = r"gpudiag_calling_kernel"))
    r = kernel_resources(backend, ck)
    m = kernel_instruction_mix(backend, ck; ir = false)
    @info "callee spills" entry = r.isa["spill_store_bytes"] callee = r.isa["callee_spill_store_bytes"] helpers = r.isa["exception_helper_spill_store_bytes"] listing = m.memory.spill_store_bytes
    @test any(f -> startswith(f, "julia_gpudiag_spilling_callee"), r.isa["ptxas_functions"])
    @test r.isa["callee_spill_store_bytes"] > 0 && r.isa["callee_spill_load_bytes"] > 0
    # entry + callee + exception helpers is the whole listing
    ptxas_spills(op) = sum(r.isa[string(part, "spill_", op, "_bytes")] for part in ("", "callee_", "exception_helper_"))
    @test m.memory.spill_store_bytes == ptxas_spills("store") && m.memory.spill_load_bytes == ptxas_spills("load")
    # the listing names the callee too (Julia numbers it per compilation, so compare the stem)
    in_callee = filter(a -> startswith(a.function_name, "julia_gpudiag_spilling_callee"), m.accesses)
    @test sum(a.bytes for a in in_callee if a.spill && a.op === :store; init = 0) == r.isa["callee_spill_store_bytes"]
    @test sum(a.bytes for a in in_callee if a.spill && a.op === :load; init = 0) == r.isa["callee_spill_load_bytes"]
    @test !any(a -> is_exception_helper(a.function_name), in_callee)
end
