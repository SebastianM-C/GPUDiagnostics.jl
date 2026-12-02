# Float32 known-count workload for the :fp32 counter preset (filter the profiler to "fp32_"). Three launches of
# each kernel, mix first; the counts do not depend on which launches are collected. Per work-item and launch:
#   fp32_mix!:  64 FMA, 66 ADD, 64 MUL in three dependent chains (nothing to pack)
#   fp32_pair!: 128 FMA in two independent chains, 1 ADD, 1 MUL. On sm_80 and sm_120 the chains compiled to
#               plain FFMAs. On AMD it has not run: a similar kernel compiled to one v_pk_fma_f32 per
#               iteration on gfx942, which the FMA counter counts once.
# Run with GPUDIAGNOSTICS_GPU=cuda or rocm.
using KernelAbstractions, Adapt, Test
vendor = lowercase(get(ENV, "GPUDIAGNOSTICS_GPU", "cuda"))
if vendor == "cuda"
    using CUDA
    backend = CUDABackend()
elseif vendor == "rocm"
    using AMDGPU
    backend = ROCBackend()
else
    error("GPUDIAGNOSTICS_GPU must be cuda or rocm")
end

@kernel function fp32_mix!(out, @Const(x), niter)
    i = @index(Global, Linear)
    @inbounds begin
        a = x[i]; b = x[i]; c = x[i]
        for _ in 1:niter
            a = fma(a, 0.999f0, 0.001f0)
            b = b + 0.25f0
            c = c * 1.0001f0
        end
        out[i] = a + b + c
    end
end

@kernel function fp32_pair!(out, @Const(x), niter)
    i = @index(Global, Linear)
    @inbounds begin
        a = x[i]; b = x[i] + 1f0
        for _ in 1:niter
            a = fma(a, 0.999f0, 0.001f0)
            b = fma(b, 0.998f0, 0.002f0)
        end
        out[i] = a * b
    end
end

n, niter = 4096 * 16, Int32(64)
x = Adapt.adapt(backend, fill(0.5f0, n))
out = similar(x)
for k in (fp32_mix!, fp32_pair!)
    for _ in 1:3
        k(backend, 256)(out, x, niter; ndrange = n)
        KernelAbstractions.synchronize(backend)
    end
end
a = foldl((a, _) -> fma(a, 0.999f0, 0.001f0), 1:niter; init = 0.5f0)
b = foldl((b, _) -> fma(b, 0.998f0, 0.002f0), 1:niter; init = 1.5f0)
@test all(v -> isapprox(v, a * b; rtol = 1e-5), Array(out))
