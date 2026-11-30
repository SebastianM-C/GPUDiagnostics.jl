# Fixture kernels (CUDA.jl intrinsics); kernels_amdgpu.jl has the same bodies.
using Base.Cartesian: @nexprs

# 24 Float64 values live across the loop: spills under a 32-register cap.
function k_spill(out, x, n)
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

# A 16-element tuple read at a run-time index: a private array in local memory.
function k_private(out, x, idx, n)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    @inbounds if i <= length(out)
        t = ntuple(k -> x[i] * k, Val(16))
        s = 0.0f0
        for j in Int32(1):n
            s += t[((idx[i] + j) & Int32(15)) + Int32(1)]
        end
        out[i] = s
    end
    return
end
