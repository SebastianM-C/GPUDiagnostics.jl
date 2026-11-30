# The workload of the cross-process block-size check in cuda_launches.jl: launches of three
# kernels (dynamic over three shapes, a static workgroup, a plain @cuda launch) inside a counter
# window, recorded with compiled_kernels(…; launches = true). Under Nsight Compute the recording
# steps aside and the collection is the record; without a profiler it prints the recorded block
# sizes in launch order. NVIDIA only.
using KernelAbstractions, CUDA, GPUDiagnostics
backend = CUDABackend()

@kernel function probe_dynamic!(out, @Const(x))
    I = @index(Global, Linear)
    @inbounds out[I] = 2.0f0 * x[I]
end
function probe_plain(out, x)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= length(out) && (@inbounds out[i] = 3.0f0 * x[i])
    return
end

x = CUDA.rand(Float32, 10^6); out = similar(x)
shapes = ((10^6,), (7, 5000), (100, 100, 100))
views(sh) = (reshape(view(out, 1:prod(sh)), sh), reshape(view(x, 1:prod(sh)), sh))
function step!()
    for sh in shapes
        o, i = views(sh)
        probe_dynamic!(backend)(o, i; ndrange = sh)
    end
    probe_dynamic!(backend, 128)(out, x; ndrange = length(x))
    @cuda threads = 384 blocks = cld(length(x), 384) probe_plain(out, x)
end
step!(); KernelAbstractions.synchronize(backend)        # compiled outside the window
cks = compiled_kernels(backend; launches = true) do
    hw_counter_window(step!, backend)
end
rec = isempty(cks) ? nothing : first(cks).recording
println("recording=", rec === nothing ? "none" : rec.status, " reason=", rec === nothing ? "" : something(rec.reason, ""))
if rec !== nothing && rec.status === :recorded
    launches = sort!([(l.start_s, prod(l.block)) for ck in cks for l in ck.launches]; by = first)
    println("block_sizes=", join(last.(launches), ","))
end
