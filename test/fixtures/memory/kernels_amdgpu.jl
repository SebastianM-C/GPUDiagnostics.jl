# Fixture kernels (AMDGPU.jl intrinsics); kernels_cuda.jl has the same bodies.
using Base.Cartesian: @nexprs

# 96 Float64 values live across the loop: spills at a 1024-thread launch bound.
function k_spill(out, x, n)
    i = (workgroupIdx().x - Int32(1)) * workgroupDim().x + workitemIdx().x
    @inbounds if i <= length(out)
        @nexprs 96 k -> v_k = x[i] * (0.1 * k)
        for _ in Int32(1):n
            w = v_1
            @nexprs 95 k -> v_k = fma(v_k, v_{k + 1}, 0.5)
            v_96 = fma(v_96, w, 0.5)
        end
        s = 0.0
        @nexprs 96 k -> s += v_k
        out[i] = s
    end
    return
end

# A 64-element tuple read at a run-time index: a private array in scratch (LLVM promotes a
# 16-element one to registers).
function k_private(out, x, idx, n)
    i = (workgroupIdx().x - Int32(1)) * workgroupDim().x + workitemIdx().x
    @inbounds if i <= length(out)
        t = ntuple(k -> x[i] * k, Val(64))
        s = 0.0f0
        for j in Int32(1):n
            s += t[((idx[i] + j) & Int32(63)) + Int32(1)]
        end
        out[i] = s
    end
    return
end
