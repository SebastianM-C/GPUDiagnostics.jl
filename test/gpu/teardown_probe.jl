# A fresh process for cuda_launches.jl: a recording whose stop fails (forced through a test hook of
# the extension) leaves its buffers allocated and the process's recording slot closed, and every
# later recording steps aside with the original error. The process is not usable for recordings
# afterwards, so this runs apart from the suite. NVIDIA only.
using KernelAbstractions, CUDA, GPUDiagnostics
backend = CUDABackend()

@kernel function probe_scale!(out, @Const(x))
    I = @index(Global, Linear)
    @inbounds out[I] = 2.0f0 * x[I]
end

x = CUDA.rand(Float32, 10^6); out = similar(x)
ran = Ref(0)
step!() = (ran[] += 1; probe_scale!(backend)(out, x; ndrange = length(x)); KernelAbstractions.synchronize(backend))
step!(); ran[] = 0
ext = Base.get_extension(GPUDiagnostics, :GPUDiagnosticsCUDAExt)
ext._TEST_STOP_FAILURE[] = true
first_rec = only(compiled_kernels(step!, backend; launches = true)).recording
ext._TEST_STOP_FAILURE[] = false
second_rec = only(compiled_kernels(step!, backend; launches = true)).recording
println("first=", first_rec.status, ":", first_rec.reason, " detail=", first_rec.detail)
println("second=", second_rec.status, ":", second_rec.reason, " detail=", second_rec.detail)
println("busy=", ext._BUSY[], " ran=", ran[])
