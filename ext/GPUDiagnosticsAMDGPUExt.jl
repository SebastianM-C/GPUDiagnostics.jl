module GPUDiagnosticsAMDGPUExt

# AMDGPU.jl implementations of the vendor-GPU API declared in src/device_api.jl. Loaded
# automatically when both GPUDiagnostics and AMDGPU are in the session. Device props
# come from HIP; free/total VRAM from hipMemGetInfo. AMDGPU.jl (2.5) ships no SMI module, so
# power/utilization are read from the amdgpu driver's sysfs (the same source nvtop uses) —
# no rocm-smi/amd-smi needed.

using GPUDiagnostics
using AMDGPU
import GPUCompiler
import LLVM

const GD = GPUDiagnostics
GD._backend_package(::ROCBackend) = :AMDGPU
GD.backend_counter_collector(::ROCBackend) = RocprofV3(_loaded_rocprofv3())

# The rocprofv3 shipped with the HIP runtime AMDGPU loaded (`<rocm>/lib/libamdhip64.so` →
# `<rocm>/bin/rocprofv3`), or `nothing` to fall back to PATH. AMDGPU 2.12 can load its own ROCm
# artifact, which a system rocprofv3 of another release fails to load (an undefined HSA symbol).
# The path is `AMDGPU.libamdhip64` from 2.12 (ROCm_Runtime or ROCm_Runtime_Discovery) and
# `AMDGPU.libhip` in 2.11; both are empty until a HIP runtime was found.
_loaded_libhip() =
    isdefined(AMDGPU, :libamdhip64) ? AMDGPU.libamdhip64 : isdefined(AMDGPU, :libhip) ? AMDGPU.libhip : ""
function _loaded_rocprofv3()
    lib = _loaded_libhip()
    lib isa AbstractString && !isempty(lib) && isfile(lib) || return nothing
    exe = joinpath(dirname(dirname(realpath(lib))), "bin", "rocprofv3")
    return isfile(exe) ? exe : nothing
end

# AMDGPU device ids are already 1-based (HIPDevice(id=1, …)), matching the common API — no offset.
# Everything but GPM-style in-sample counters (no in-process counter API on AMD; the
# hardware counters go through rocprofv3, the `:hw_counters` path).
for f in (:devices, :device_props, :events, :telemetry, :peak_flops, :fp64,
        :kernel_inventory, :resources, :occupancy, :native_mix, :ir_mix, :hw_counters)
    @eval GD.supports(::ROCBackend, ::Val{$(QuoteNode(f))}) = true
end

GD.gpu_device_count(::ROCBackend) = length(AMDGPU.devices())
GD.gpu_device(::ROCBackend) = AMDGPU.device_id(AMDGPU.device())
function GD.gpu_device!(::ROCBackend, i::Integer)
    prev = AMDGPU.device_id(AMDGPU.device())
    AMDGPU.device!(AMDGPU.devices()[i])
    return prev
end
GD.gpu_name(::ROCBackend) = AMDGPU.HIP.name(AMDGPU.device())
GD.gpu_sm_count(::ROCBackend) =
    Int(AMDGPU.HIP.properties(AMDGPU.device()).multiProcessorCount)
GD.gpu_max_threads_per_sm(::ROCBackend) =
    Int(AMDGPU.HIP.properties(AMDGPU.device()).maxThreadsPerMultiProcessor)

# Device-event timing on the task-local stream (the one KernelAbstractions launches on).
# HIPEvent disables timing by default (hipEventDisableTiming) — `timing = true` is required.
GD.gpu_event(::ROCBackend) = AMDGPU.HIP.HIPEvent(AMDGPU.stream(); do_record = true, timing = true)
function GD.gpu_elapsed(start::AMDGPU.HIP.HIPEvent, stop::AMDGPU.HIP.HIPEvent)
    AMDGPU.HIP.synchronize(stop)
    return Float64(AMDGPU.HIP.elapsed(start, stop))   # seconds
end

# `gcn_arch` may carry feature suffixes ("gfx942:sramecc+:xnack-"); report the bare name.
_gfx_name(dev = AMDGPU.device()) = String(first(split(AMDGPU.HIP.gcn_arch(dev), ':')))

GD.gpu_arch(::ROCBackend) = _gfx_name()

function GD.gpu_memory_info(::ROCBackend)
    free = Ref{Csize_t}(0)
    total = Ref{Csize_t}(0)
    AMDGPU.HIP.hipMemGetInfo(free, total)
    return (total = Int(total[]), free = Int(free[]), used = Int(total[] - free[]))
end

# Map the current HIP device to its DRM card via PCI address, then read driver sysfs. AMDGPU.jl
# has no SMI, but the amdgpu kernel driver exposes power (hwmon `power1_average`, µW) and the
# engine-busy counter (`gpu_busy_percent`) under /sys/class/drm/cardN/device — what nvtop reads.
function _amd_device_sysfs(dev = AMDGPU.device())
    p = AMDGPU.HIP.properties(dev)
    # DRM card dir is named by PCI address, e.g. "0000:03:00.0" (domain:bus:device.function).
    pci = string(p.pciDomainID; base = 16, pad = 4) * ":" *
        string(p.pciBusID; base = 16, pad = 2) * ":" *
        string(p.pciDeviceID; base = 16, pad = 2) * ".0"
    for c in readdir("/sys/class/drm"; join = true)
        occursin(r"^card\d+$", basename(c)) || continue
        link = joinpath(c, "device")
        islink(link) && basename(realpath(link)) == pci && return link
    end
    error("gpu telemetry: no /sys/class/drm card matches PCI $pci")
end

# The amdgpu hwmon directory under a card's sysfs dir (power, clocks, temperatures).
_amd_hwmon_dir(card::AbstractString) = first(filter(d -> startswith(basename(d), "hwmon"),
    readdir(joinpath(card, "hwmon"); join = true)))

# The hwmon power file: `power1_average` where the driver provides it (most dGPUs), else the
# instantaneous `power1_input`. Reports µW.
function _amd_power_file(card::AbstractString)
    hw = _amd_hwmon_dir(card)
    f = isfile(joinpath(hw, "power1_average")) ? "power1_average" : "power1_input"
    return joinpath(hw, f)
end

GD.gpu_power(::ROCBackend) =
    parse(Int, strip(read(_amd_power_file(_amd_device_sysfs()), String))) / 1.0e6   # µW → W

function GD.gpu_utilization(::ROCBackend)
    dev = _amd_device_sysfs()
    rd(f) = isfile(joinpath(dev, f)) ? parse(Int, strip(read(joinpath(dev, f), String))) / 100 : NaN
    return (compute = rd("gpu_busy_percent"), memory = rd("mem_busy_percent"))
end

# Telemetry sources: HIP is touched only HERE, in the parent, to resolve each device's sysfs
# paths once; the sampler child (a Julia process that never loads AMDGPU.jl) then reads the amdgpu
# driver's counters (VRAM included, via `mem_info_vram_used` — no hipMemGetInfo) directly, immune
# to this process's HIP locks and Julia's GC/timer coupling. Sysfs paths contain no ':' so the
# spec join is safe. No hardware counters here (`counters` is ignored). Spec:
# `sysfs:<device>:<power>:<busy>:<membusy>:<vram>:<sclk>:<mclk>:<temp_edge>:<temp_hot>:<power_cap>:<gpu_metrics>`,
# `-` for a file the device lacks; the hwmon files are `freq1_input` (sclk, Hz), `freq2_input`
# (mclk, Hz), `temp1_input` (edge, m°C), `temp2_input` (junction, m°C), `power1_cap` (µW);
# `gpu_metrics` is the driver's binary snapshot (throttler state, per-XCD clocks; amd_gpu_metrics.jl).
function GD.gpu_sampler_sources(::ROCBackend, device_ids::AbstractVector{<:Integer}, ::Symbol)
    specs = map(device_ids) do i
        card = _amd_device_sysfs(AMDGPU.devices()[i])
        hw = _amd_hwmon_dir(card)
        opt(p) = isfile(p) ? p : "-"   # absent on some devices (e.g. iGPUs) → nan
        "sysfs:" * join([string(i), _amd_power_file(card), joinpath(card, "gpu_busy_percent"),
            opt(joinpath(card, "mem_busy_percent")), joinpath(card, "mem_info_vram_used"),
            opt(joinpath(hw, "freq1_input")), opt(joinpath(hw, "freq2_input")),
            opt(joinpath(hw, "temp1_input")), opt(joinpath(hw, "temp2_input")),
            opt(joinpath(hw, "power1_cap")), opt(joinpath(card, "gpu_metrics"))], ":")
    end
    return (specs = specs, packages = Base.PkgId[])
end

# ── Compile-time resource report (src/resources.jl hooks) ───────────────────────────────────
# Recording = GPUCompiler's compile hook around `f`: AMDGPU.jl reports every kernel lookup to it
# (`compile_or_lookup`), with the active device. Afterwards the compiled results of each job
# are read back from GPUCompiler's cache, and the `HIPFunction` the runtime linked for that
# device is taken from them: nothing is compiled or linked here. Attributes come from the
# driver-API `hipFuncGetAttribute` on the module function (the runtime-API
# `hipFuncGetAttributes` only knows host stubs); NUM_REGS is the VGPR count. Occupancy from
# `hipModuleOccupancyMaxActiveBlocksPerMultiprocessor` (a "multiprocessor" is what HIP calls
# one — a WGP on RDNA3, a CU on CDNA), capacities from the properties of the device the kernel
# was linked for; every query runs with that device active. The ISA
# dump (`code_native` of the recorded job, ~0.5 s, no launch) adds the SGPR/VGPR/spill/scratch
# figures and the compiler's own occupancy estimate, which the HIP attributes do not expose.

"""
    RecordedKernel{F, TT}

A kernel recorded by `compiled_kernels(f, ::ROCBackend)`: the `job` AMDGPU.jl compiled for the
Julia function type `F` and argument types `TT`, the `HIPFunction` `fun` it linked, and the
device `dev` it was linked for (one entry per kernel and device).
"""
struct RecordedKernel{F, TT}
    job::GPUCompiler.CompilerJob
    fun::AMDGPU.HIP.HIPFunction
    dev::AMDGPU.HIP.HIPDevice
end

function _job_signature(job)
    sig = Base.unwrap_unionall(job.source.specTypes)
    return sig.parameters[1], Tuple{sig.parameters[2:end]...}
end

function GD.backend_record_kernels(f, ::ROCBackend)
    seen = Tuple{GPUCompiler.CompilerJob, AMDGPU.HIP.HIPDevice}[]
    lk = ReentrantLock()
    # Only AMDGPU kernel jobs: with several GPU packages loaded the hook sees other back-ends' jobs.
    function hook(job)
        job isa GPUCompiler.CompilerJob && job.config.target isa GPUCompiler.GCNCompilerTarget &&
            job.config.kernel || return
        Base.@lock lk begin
            key = (job, AMDGPU.device())
            key in seen || push!(seen, key)
        end
        return
    end
    GPUCompiler.with_compile_hook(f, hook)
    recorded = Base.@lock lk copy(seen)   # a task `f` did not wait for may still report
    out = GD.CompiledKernel[]
    Base.@lock AMDGPU.Compiler.hipfunction_lock begin
        for (job, dev) in recorded
            res = GPUCompiler.cached_results(AMDGPU.Compiler.HIPResults, job)
            res === nothing && continue
            i = findfirst(e -> e[1] == dev, res.functions)
            i === nothing && continue      # never linked for this device (reflection only)
            fun = res.functions[i][2]
            # the job key includes the world age, so the same kernel looked up in two worlds
            # (an eval or package load inside `f`) resolves to the same function twice
            any(o -> o.kernel.fun === fun, out) && continue
            F, TT = _job_signature(job)
            push!(out, GD.backend_wrap_kernel(RecordedKernel{F, TT}(job, fun, dev)))
        end
    end
    return out
end

function _hip_func_attr(fun::AMDGPU.HIP.HIPFunction, attr)
    v = Ref{Cint}(0)
    AMDGPU.HIP.hipFuncGetAttribute(v, attr, fun)
    return Int(v[])
end

function GD.backend_kernel_attributes(::ROCBackend, k::RecordedKernel)
    HIP = AMDGPU.HIP
    a(attr) = _hip_func_attr(k.fun, attr)
    return AMDGPU.device!(k.dev) do
        (;
        registers = a(HIP.HIP_FUNC_ATTRIBUTE_NUM_REGS),
        local_mem_bytes = a(HIP.HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
        shared_mem_bytes = a(HIP.HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
        const_mem_bytes = a(HIP.HIP_FUNC_ATTRIBUTE_CONST_SIZE_BYTES),
        max_threads_per_block = a(HIP.HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK),
        )
    end
end

function GD.backend_kernel_occupancy(::ROCBackend, k::RecordedKernel, block_size::Int)
    nb = Ref{Cint}(0)
    AMDGPU.device!(k.dev) do
        AMDGPU.HIP.hipModuleOccupancyMaxActiveBlocksPerMultiprocessor(nb, k.fun, block_size, 0)
    end
    dev = k.dev
    p = AMDGPU.HIP.properties(dev)
    return (;
        active_blocks_per_sm = Int(nb[]),
        warp_size = Int(AMDGPU.HIP.wavefrontsize(dev)),
        max_threads_per_sm = Int(p.maxThreadsPerMultiProcessor),
        shared_mem_per_sm = Int(p.maxSharedMemoryPerMultiProcessor),
    )
end

# The occupancy API's workgroup size (`hipModuleOccupancyMaxPotentialBlockSize`), which AMDGPU.jl's
# KernelAbstractions backend starts from when the workgroup size is dynamic
# (`ROCKernels.launch_threads`), capped at the function's maximum threads per block: on an MI350X
# HIP suggested 1024 for a kernel whose static workgroup of 128 caps it at 128.
function GD.backend_suggested_block_size(::ROCBackend, k::RecordedKernel)
    HIP = AMDGPU.HIP
    isdefined(HIP, :launch_configuration) && isdefined(HIP, :max_threads_per_block) || return nothing
    return AMDGPU.device!(k.dev) do
        min(Int(HIP.launch_configuration(k.fun).groupsize), Int(HIP.max_threads_per_block(k.fun)))
    end
end

# The block size of a launch over `ndrange`: KernelAbstractions' launch geometry (in the package)
# with the tuning AMDGPU.jl's `KI.launch_configuration` returns, `ROCKernels.launch_threads`, on the
# kernel's device.
function GD.backend_predicted_block_size(b::ROCBackend, ck::GD.CompiledKernel{<:RecordedKernel}, ndrange::Tuple)
    isdefined(AMDGPU, :ROCKernels) && isdefined(AMDGPU.ROCKernels, :launch_threads) || return nothing
    fun = ck.kernel.fun
    return AMDGPU.device!(ck.kernel.dev) do
        GD._ka_launch_block_size(b, ck, ndrange, n -> AMDGPU.ROCKernels.launch_threads(fun, n, typemax(Int)); checked = GD._prediction_checked(:AMDGPU, pkgversion(AMDGPU)))
    end
end

function GD.backend_kernel_isa_info(::ROCBackend, ck::GD.CompiledKernel{<:RecordedKernel})
    try
        io = IOBuffer()
        GPUCompiler.code_native(io, ck.kernel.job; raw = true)
        return GD._parse_amdgpu_kernel_info(String(take!(io)))
    catch err
        @warn "kernel_resources: AMD ISA dump failed — reporting HIP attributes only" exception = err
        return Dict{String, Any}()
    end
end


# ── Static instruction mix (src/instruction_mix.jl hook) ────────────────────────────────────
# Native: the ISA text `code_native` prints for the kernel's own compile (AMDGPU.jl compiles
# every kernel `always_inline`, so one function). Cross-target: the same method instance
# compiled through GPUCompiler with a `GCNCompilerTarget` for the requested ISA — HIP's own
# `compiler_config` recipe (features from the `gfx…:feat+` string, wave64 on GCN/CDNA, wave32
# on RDNA, unsafe FP atomics, always_inline) minus the device. The device libraries are
# per-ISA bitcode shipped with the ROCm artifact (`oclc_isa_version_<isa>.bc`), so linking
# needs no hardware; but `link_device_libs!` caches the OCLC ISA-version library under the
# ISA-agnostic key "oclc", which would hand a gfx942 compile the gfx1100 constants after a
# native compile — the entry is evicted around the cross-compile (under the compiler lock)
# and restored afterwards.
const _GPUC = GPUCompiler

_wave64_default(dev_isa::AbstractString) = startswith(dev_isa, "gfx9")   # GCN/CDNA are wave64-only; HIP compiles RDNA wave32

# The CompilerJob of `ck` for `target` (nothing = the recorded job, for the device it was
# linked for) and its ISA name.
function _mix_job(ck::GD.CompiledKernel{<:RecordedKernel}, target)
    job = ck.kernel.job
    target === nothing && return job, _gfx_name(ck.kernel.dev)
    dev_isa, features = AMDGPU.Compiler.parse_llvm_features(String(target))
    wave64 = _wave64_default(dev_isa)
    features = (isempty(features) ? "" : features * ",") *
        (wave64 ? "-wavefrontsize32,+wavefrontsize64" : "+wavefrontsize32,-wavefrontsize64")
    rec = job.config.target   # keep the kernel's launch bounds (KA's static workgroup size)
    tgt = _GPUC.GCNCompilerTarget(; dev_isa, features, rec.backend, rec.minthreads, rec.maxthreads)
    # the recorded job's own params (fp-atomics, memory assumptions, waves per EU, … — the set
    # grows across AMDGPU versions) with only the wavefront size switched to the target's
    p = job.config.params
    P = typeof(p)
    params = P((f === :wavefrontsize64 ? wave64 : getfield(p, f) for f in fieldnames(P))...)
    # everything else (name, always_inline, debug level, …) stays the recorded config's
    config = _GPUC.CompilerConfig(job.config; target = tgt, params)
    return _GPUC.CompilerJob(job.source, config), dev_isa
end

# Run `f()` with the OCLC ISA-version cache entry evicted (cross-target compiles only).
function _with_target_libs(f, native::Bool)
    native && return f()
    libs = AMDGPU.Compiler.DEVICE_LIBS
    Base.@lock AMDGPU.Compiler.hipfunction_lock begin
        saved = pop!(libs, "oclc", nothing)
        try
            return f()
        finally
            delete!(libs, "oclc")
            saved === nothing || (libs["oclc"] = saved)
        end
    end
end

function GD.backend_kernel_machine_code(::ROCBackend, ck::GD.CompiledKernel{<:RecordedKernel}, target)
    job, isa = _mix_job(ck, target)
    io = IOBuffer()
    _with_target_libs(target === nothing) do
        _GPUC.code_native(io, job; raw = true, dump_module = true)
    end
    text = String(take!(io))
    return (; text, vendor = :amd, isa, native = isa == _gfx_name(ck.kernel.dev), registers = _isa_vgprs(text))
end

function _isa_vgprs(text::AbstractString)
    info = GD._parse_amdgpu_kernel_info(text)
    return get(info, "vgpr_count", missing)
end

# Typed IR count: the optimized module of the same job, walked with AMDGPU's LLVM.jl.
function GD.backend_kernel_ir_counts(::ROCBackend, ck::GD.CompiledKernel{<:RecordedKernel}, target)
    job, isa = _mix_job(ck, target)
    walked = _with_target_libs(target === nothing) do
        _GPUC.JuliaContext() do ctx
            ir, _ = _GPUC.compile(:llvm, job)
            (GD._ir_counts(LLVM, ir), GD._ir_allocas(LLVM, ir))
        end
    end
    return (; functions = first(walked), allocas = last(walked), isa)
end


# Versions for host_snapshot: the HIP runtime AMDGPU.jl binds and the package version (the
# amdgpu kernel module version is read from sysfs by host_snapshot itself).
function GD.backend_versions(::ROCBackend)
    rt = try string(AMDGPU.HIP.runtime_version()) catch; missing end
    rocm = isfile("/opt/rocm/.info/version") ? (try strip(read("/opt/rocm/.info/version", String)) catch; missing end) : missing
    return (; driver = ismissing(rocm) ? missing : "ROCm " * rocm, runtime = rt, package = "AMDGPU.jl " * string(pkgversion(AMDGPU)))
end

end
