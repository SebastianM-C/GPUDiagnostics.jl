# A fresh process for cuda_launches.jl: the first recording with launches of the session must time
# the block only (20 launches of about 5 ms), as a later recording does. The block and the compile
# hook's lookup path (which the first compiled_kernels call of a session compiles inside its block)
# are compiled first, without launches. NVIDIA only.
using KernelAbstractions, CUDA, GPUDiagnostics
backend = CUDABackend()

@kernel function probe_fma!(out, @Const(x), niter)
    i = @index(Global, Linear)
    @inbounds begin
        a = x[i]
        for _ in 1:niter
            a = fma(a, 0.999f0, 0.001f0)
        end
        out[i] = a
    end
end

x = CUDA.rand(Float32, 2^20); out = similar(x)
niter = Ref(Int32(2000))
for _ in 1:3     # tune one launch to about 5 ms; compiles the kernel outside any recording
    probe_fma!(backend)(out, x, niter[]; ndrange = length(x)); KernelAbstractions.synchronize(backend)
    t = CUDA.@elapsed probe_fma!(backend)(out, x, niter[]; ndrange = length(x))
    niter[] = Int32(clamp(round(Int, niter[] * 5.0e-3 / t), 1, 10^7))
end
step!() = (for _ in 1:20; probe_fma!(backend)(out, x, niter[]; ndrange = length(x)); end; KernelAbstractions.synchronize(backend))
step!()
compiled_kernels(step!, backend)   # the hook's lookup path compiled: what remains outside the kernels is the recording's
for i in 1:2
    kt = kernel_times(compiled_kernels(step!, backend; launches = true))
    println("recording $i: wall_s=", kt.wall_s, " busy_s=", kt.busy_s, " outside_s=", kt.outside_s)
end
