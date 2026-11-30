# ROCm-only section of runtests.jl (uses its `backend`): where the block size of a resource report
# comes from on AMD. The runtime's suggestion for a dynamic and a static kernel, and the prediction
# for an ndrange against the workgroup size each launch reads itself with @groupsize(). Launch
# recording is not declared for AMD.
using KernelAbstractions: @kernel, @index, @groupsize

@kernel function gpudiag_geo1!(out)
    i = @index(Global, Linear)
    gs = @groupsize()
    @inbounds out[i] = Int64(gs[1])
end
@kernel function gpudiag_geo2!(out)
    I = @index(Global, Cartesian)
    gs = @groupsize()
    @inbounds out[I] = Int64(gs[1]) | (Int64(gs[2]) << 16)
end
@kernel function gpudiag_geo3!(out)
    I = @index(Global, Cartesian)
    gs = @groupsize()
    @inbounds out[I] = Int64(gs[1]) | (Int64(gs[2]) << 16) | (Int64(gs[3]) << 32)
end
# the packed workgroup size of a launch, unused dimensions read 1
gpudiag_unpack(v) = max.((Int(v & 0xffff), Int((v >> 16) & 0xffff), Int((v >> 32) & 0xffff)), 1)

@testset "block size source on AMD: suggestion and prediction" begin
    HIP = AMDGPU.HIP
    sync() = KernelAbstractions.synchronize(backend)
    @test !supports(backend, :launch_records)
    suggestion(ck) = AMDGPU.device!(ck.kernel.dev) do
        min(Int(HIP.launch_configuration(ck.kernel.fun).groupsize), Int(HIP.max_threads_per_block(ck.kernel.fun)))
    end
    n = 2^20
    o = AMDGPU.zeros(Int64, n)
    dyn = only(compiled_kernels(() -> (gpudiag_geo1!(backend)(o; ndrange = n); sync()), backend))
    r = kernel_resources(backend, dyn)
    @test (r.block_size, r.block_size_source) == (suggestion(dyn), :suggested)
    @test occursin("not a launch", sprint(show, MIME"text/plain"(), r))
    st = only(compiled_kernels(() -> (gpudiag_geo1!(backend, 128)(o; ndrange = n); sync()), backend))
    rst = kernel_resources(backend, st)
    @test (rst.block_size, rst.block_size_source) == (128, :static)
    # HIP suggests for the function regardless of its static size; the cap is its maximum threads per block
    @test GPUDiagnostics.backend_suggested_block_size(backend, st.kernel) == suggestion(st) <= 128
    shapes = ((gpudiag_geo1!, (100,)), (gpudiag_geo1!, (1025,)), (gpudiag_geo1!, (2^20,)),
        (gpudiag_geo2!, (100, 100)), (gpudiag_geo2!, (3, 2000)),
        (gpudiag_geo3!, (64, 64, 64)), (gpudiag_geo3!, (230, 4, 7)), (gpudiag_geo3!, (200, 200, 200)))
    # the prediction with the version gate bypassed (the extension's tuning, here in the test); through
    # kernel_resources when the installed KernelAbstractions is inside the checked range
    checked = GPUDiagnostics._prediction_checked(:AMDGPU, pkgversion(AMDGPU))
    sweep(ck, sh) = AMDGPU.device!(ck.kernel.dev) do
        GPUDiagnostics._ka_launch_block_size(backend, ck, sh,
            n -> AMDGPU.ROCKernels.launch_threads(ck.kernel.fun, n, typemax(Int)); checked = true)
    end
    seen = []
    for (kern!, sh) in shapes
        out = AMDGPU.zeros(Int64, sh...)
        ck = only(compiled_kernels(() -> (kern!(backend)(out; ndrange = sh); sync()), backend))
        launched = unique(Array(out))
        @test length(launched) == 1
        ws = gpudiag_unpack(only(launched))
        @test sweep(ck, sh) == prod(ws)
        if checked
            p = kernel_resources(backend, ck; ndrange = sh)
            @test p.block_size_source === :predicted && p.block_size == prod(ws)
        end
        push!(seen, (sh, ws, sweep(ck, sh)))
    end
    @info "AMD: ndrange, launched workgroup, predicted threads" seen kernelabstractions = pkgversion(KernelAbstractions)
    checked || @error "KernelAbstractions $(pkgversion(KernelAbstractions)) or AMDGPU.jl $(pkgversion(AMDGPU)) is not in " *
        "GPUDiagnostics._KA_GEOMETRY_CHECKED / _VENDOR_GEOMETRY_CHECKED: once the sweep above passes with it, add it there"
    @test checked
end
