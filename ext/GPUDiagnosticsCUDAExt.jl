module GPUDiagnosticsCUDAExt

# CUDA.jl implementations of the vendor-GPU API declared in src/device_api.jl. Loaded
# automatically when both GPUDiagnostics and CUDA are in the session. Telemetry
# (power/utilization/memory, GPM counters) goes through NVML; device props through CUDA attributes.

using GPUDiagnostics
using CUDA
using CUDA: NVML
import GPUCompiler
import LLVM

const GD = GPUDiagnostics
GD.backend_counter_collector(::CUDABackend) = NsightCompute()
GD._backend_package(::CUDABackend) = :CUDA   # CUDABackend lives in CUDACore, which a project with CUDA cannot `using`
# The profiling range of `ncu --profile-from-start off`; both calls are no-ops without a profiler.
# `device_synchronize` waits for every stream of the context, not only the calling task's.
GD.backend_counter_window_start(::CUDABackend) = (CUDA.device_synchronize(); CUDA.CUDACore.cuProfilerStart(); nothing)
function GD.backend_counter_window_stop(::CUDABackend)
    try
        CUDA.device_synchronize()   # throws when a kernel failed on the device; the range must still close
    finally
        CUDA.CUDACore.cuProfilerStop()
    end
    return nothing
end

# NVML handle for the current CUDA device (NVML indexes by UUID, not the CUDA ordinal).
_nvml() = NVML.Device(CUDA.uuid(CUDA.device()))

# Counter access is a per-device runtime question; these capabilities describe the API.
# GPM counters depend on the device and driver
# (Hopper+ and recent consumer drivers); the FEATURE is the sampler knowing how to ask.
for f in (:devices, :device_props, :events, :telemetry, :telemetry_counters, :peak_flops, :fp64,
        :kernel_inventory, :launch_records, :resources, :occupancy, :native_mix, :ir_mix, :hw_counters, :counter_window)
    @eval GD.supports(::CUDABackend, ::Val{$(QuoteNode(f))}) = true
end

GD.gpu_device_count(::CUDABackend) = Int(length(CUDA.devices()))
GD.gpu_device(::CUDABackend) = Int(CUDA.deviceid(CUDA.device())) + 1          # 0-based CUDA → 1-based API
function GD.gpu_device!(::CUDABackend, i::Integer)
    prev = CUDA.deviceid(CUDA.device()) + 1
    CUDA.device!(i - 1)
    return prev
end
GD.gpu_name(::CUDABackend) = CUDA.name(CUDA.device())
GD.gpu_power(::CUDABackend) = NVML.power_usage(_nvml())                  # Watts (Float64)
GD.gpu_utilization(::CUDABackend) = NVML.utilization_rates(_nvml())     # (compute, memory) ∈ [0,1]
GD.gpu_memory_info(::CUDABackend) = NVML.memory_info(_nvml())           # (total, free, used) bytes

# Device-event timing on the task-local stream (the one KernelAbstractions launches on). CuEvent's
# default flags keep timing enabled; `elapsed` needs the stop event complete → synchronize it.
GD.gpu_event(::CUDABackend) = (e = CUDA.CuEvent(); CUDA.record(e, CUDA.stream()); e)
function GD.gpu_elapsed(start::CUDA.CuEvent, stop::CUDA.CuEvent)
    CUDA.synchronize(stop)
    return Float64(CUDA.elapsed(start, stop))   # seconds
end
GD.gpu_sm_count(::CUDABackend) =
    Int(CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT))   # attribute() is Int32
GD.gpu_max_threads_per_sm(::CUDABackend) =
    Int(CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR))

GD.gpu_arch(::CUDABackend) = (cc = CUDA.capability(CUDA.device()); "$(cc.major).$(cc.minor)")

# ── Telemetry sources (src/sampler.jl hooks) ─────────────────────────────────────────────────
# The CUDA runtime is touched only HERE, in the parent, to map our ordinals to NVML uuids (stable
# under CUDA_VISIBLE_DEVICES). The sampler child loads CUDA.jl for its NVML bindings only (this
# extension then provides the `nvml` source kind there too), never creates a CUDA context, and is
# immune to this process's CUDA locks and Julia's GC/timer coupling.
function GD.gpu_sampler_sources(::CUDABackend, device_ids::AbstractVector{<:Integer}, counters::Symbol)
    cudevs = collect(CUDA.devices())
    specs = ["nvml:GPU-$(CUDA.uuid(cudevs[i]))=$i" for i in device_ids]
    return (specs = specs, packages = [Base.PkgId(CUDA)])
end

# NVML per-device source: power / utilization / memory / clocks / temperature / power limit /
# throttle bitmask via the plain NVML queries, plus — when
# the device supports GPU Performance Monitoring (Hopper and newer, incl. consumer Blackwell on
# recent drivers; no admin privileges) and counters are wanted — the GPM metrics. GPM is
# interval-based: a metric is the difference of two samples, so the source keeps two sample
# buffers and evaluates each tick against the previous tick's sample (rows cover exactly the
# preceding `dt`; the priming call takes a 100 ms interval).
const _GPM_METRICS = (   # column => (nvmlGpmMetricId_t, unit scale: percent → fraction; MiB/s as is)
    (:sm_util, 2, 0.01), (:sm_occupancy, 3, 0.01), (:fp64_util, 11, 0.01), (:dram_bw_util, 10, 0.01),
    (:fp32_util, 12, 0.01), (:fp16_util, 13, 0.01), (:tensor_util, 5, 0.01), (:int_util, 4, 0.01),
    (:pcie_tx_MiBps, 20, 1.0), (:pcie_rx_MiBps, 21, 1.0), (:nvlink_rx_MiBps, 60, 1.0), (:nvlink_tx_MiBps, 61, 1.0),
)
const _GPM_NAMES = Tuple(m[1] for m in _GPM_METRICS)

mutable struct NVMLSource <: GD.SamplerSource
    device::Int
    dev::NVML.Device
    gpm::Bool
    samples::Vector{NVML.nvmlGpmSample_t}   # two buffers, swapped every tick
    older::Int
    primed::Bool
    buf::Vector{UInt8}                      # nvmlGpmMetricsGet_t scratch (~19 kB, 477-entry metric array)
end

function _gpm_supported(dev::NVML.Device)
    try
        sup = Ref(NVML.nvmlGpmSupport_t(NVML.NVML_GPM_SUPPORT_VERSION, 0))
        NVML.nvmlGpmQueryDeviceSupport(dev, sup)
        return sup[].isSupportedDevice != 0
    catch err   # NVML_ERROR_NOT_SUPPORTED / FUNCTION_NOT_FOUND on old drivers ⇒ simply no GPM
        @debug "GPM support query failed" exception = err
        return false
    end
end

function GD._sampler_source(::Val{:nvml}, rest::AbstractString, counters::Symbol)
    m = match(r"^GPU-([0-9a-fA-F-]+)=(\d+)$", rest)
    m === nothing && throw(ArgumentError("nvml source spec must be GPU-<uuid>=<device>, got $rest"))
    dev = NVML.Device(Base.UUID(m.captures[1]))
    gpm = counters != :none && _gpm_supported(dev)
    samples = NVML.nvmlGpmSample_t[]
    if gpm
        for _ in 1:2
            s = Ref{NVML.nvmlGpmSample_t}()
            NVML.nvmlGpmSampleAlloc(s)
            push!(samples, s[])
        end
    end
    return NVMLSource(parse(Int, m.captures[2]), dev, gpm, samples, 1, false,
        gpm ? zeros(UInt8, sizeof(NVML.nvmlGpmMetricsGet_t)) : UInt8[])
end

# Guarded NVML query: an unsupported / failing query is a NaN in the row, never an exception.
function _nvml_or_nan(f, what)
    try
        return Float64(f())
    catch err
        @debug "NVML $what query failed" exception = err
        return NaN
    end
end
_nvml_clock(dev, type) = (r = Ref{Cuint}(); NVML.nvmlDeviceGetClockInfo(dev, type, r); r[])   # MHz
_nvml_power_limit(dev) = (r = Ref{Cuint}(); NVML.nvmlDeviceGetEnforcedPowerLimit(dev, r); r[] / 1000)   # mW → W
# The bitmask (nvmlClocksEventReason* bits); the entry point was renamed in NVML 12.2.
function _nvml_throttle(dev)
    r = Ref{Culonglong}(0)
    if NVML.version() >= v"12.2"
        NVML.nvmlDeviceGetCurrentClocksEventReasons(dev, r)
    else
        NVML.nvmlDeviceGetCurrentClocksThrottleReasons(dev, r)
    end
    return r[]
end

function GD.sample!(s::NVMLSource)
    ur = NVML.utilization_rates(s.dev)
    base = (power_W = Float64(NVML.power_usage(s.dev)), compute_util = Float64(ur.compute),
        mem_util = Float64(ur.memory), vram_used_B = Float64(NVML.memory_info(s.dev).used),
        sm_clock_MHz = _nvml_or_nan(() -> _nvml_clock(s.dev, NVML.NVML_CLOCK_SM), "SM clock"),
        mem_clock_MHz = _nvml_or_nan(() -> _nvml_clock(s.dev, NVML.NVML_CLOCK_MEM), "memory clock"),
        temperature_C = _nvml_or_nan(() -> NVML.temperature(s.dev, NVML.NVML_TEMPERATURE_GPU), "temperature"),
        hotspot_C = NaN,   # NVML exposes no junction sensor (nvmlTemperatureSensors_t is GPU only)
        power_limit_W = _nvml_or_nan(() -> _nvml_power_limit(s.dev), "power limit"),
        throttle_reasons = _nvml_or_nan(() -> _nvml_throttle(s.dev), "throttle reasons"))
    s.gpm || return base
    if !s.primed
        NVML.nvmlGpmSampleGet(s.dev, s.samples[s.older])
        s.primed = true
        sleep(0.1)
    end
    newer = 3 - s.older
    NVML.nvmlGpmSampleGet(s.dev, s.samples[newer])
    vals = _gpm_metrics!(s.buf, s.samples[s.older], s.samples[newer])
    s.older = newer
    return merge(base, NamedTuple{_GPM_NAMES}(Tuple(vals)))
end

function GD.close!(s::NVMLSource)
    for smp in s.samples
        try
            NVML.nvmlGpmSampleFree(smp)
        catch
        end
    end
    empty!(s.samples)
end

# nvmlGpmMetricsGet_t is a ~19 kB struct whose metric array the bindings expose as an opaque
# NTuple; drive it through a byte buffer and field offsets. Per-metric status lands in each
# entry's nvmlReturn (unsupported ⇒ nan); NVML_GPM_METRICS_GET_VERSION is literally 1.
const _GetT = NVML.nvmlGpmMetricsGet_t
const _MetricT = NVML.nvmlGpmMetric_t
function _gpm_metrics!(buf::Vector{UInt8}, older::NVML.nvmlGpmSample_t, newer::NVML.nvmlGpmSample_t)
    fill!(buf, 0)
    vals = fill(NaN, length(_GPM_METRICS))
    GC.@preserve buf begin
        p = pointer(buf)
        unsafe_store!(Ptr{Cuint}(p + fieldoffset(_GetT, 1)), Cuint(NVML.NVML_GPM_METRICS_GET_VERSION))
        unsafe_store!(Ptr{Cuint}(p + fieldoffset(_GetT, 2)), Cuint(length(_GPM_METRICS)))
        unsafe_store!(Ptr{NVML.nvmlGpmSample_t}(p + fieldoffset(_GetT, 3)), older)
        unsafe_store!(Ptr{NVML.nvmlGpmSample_t}(p + fieldoffset(_GetT, 4)), newer)
        mp(i) = Ptr{_MetricT}(p + fieldoffset(_GetT, 5) + (i - 1) * sizeof(_MetricT))
        for (i, m) in enumerate(_GPM_METRICS)
            unsafe_store!(mp(i).metricId, Cuint(m[2]))
        end
        try
            NVML.nvmlGpmMetricsGet(Ptr{_GetT}(p))
            for (i, m) in enumerate(_GPM_METRICS)
                unsafe_load(mp(i).nvmlReturn) == NVML.NVML_SUCCESS || continue
                v = unsafe_load(mp(i).value)
                isfinite(v) && (vals[i] = v * m[3])
            end
        catch err
            @debug "nvmlGpmMetricsGet failed" exception = err
        end
    end
    return vals
end

# ── Compile-time resource report (src/resources.jl hooks) ───────────────────────────────────
# Recording = GPUCompiler's compile hook around `f`: CUDACore reports every kernel lookup to it
# (`compile_or_lookup`, under `cufunction_lock`), with the active context. Afterwards the
# compiled results of each job are read back from GPUCompiler's cache, and the `CuFunction` the
# runtime linked for that context is taken from them: nothing is compiled or linked here.
# Attributes come from `cuFuncGetAttribute` on that function, occupancy from the driver's
# `cuOccupancyMaxActiveBlocksPerMultiprocessor`, capacities from the device of the context the
# kernel was linked in; every query runs with that context active.
const _CC = CUDA.CUDACore

"""
    RecordedKernel{F, TT}

A kernel recorded by `compiled_kernels(f, ::CUDABackend)`: the `job` CUDA.jl compiled for the
Julia function type `F` and argument types `TT`, the `CuFunction` `fun` it linked, and the
context `ctx` it was linked in (one entry per kernel and context; `CUDA.device(ctx)` tells the
entries of a multi-GPU recording apart).
"""
struct RecordedKernel{F, TT}
    job::GPUCompiler.CompilerJob
    fun::CUDA.CuFunction
    ctx::CUDA.CuContext
end

function _job_signature(job)
    sig = Base.unwrap_unionall(job.source.specTypes)
    return sig.parameters[1], Tuple{sig.parameters[2:end]...}
end

function GD.backend_record_kernels(f, ::CUDABackend)
    seen = Tuple{GPUCompiler.CompilerJob, CUDA.CuContext}[]
    lk = ReentrantLock()
    # Only CUDA kernel jobs: the hook also sees CUDACore's deferred (non-kernel) jobs and, with
    # several GPU packages loaded, other back-ends' jobs.
    function hook(job)
        job isa GPUCompiler.CompilerJob && job.config.target isa GPUCompiler.PTXCompilerTarget &&
            job.config.kernel || return
        Base.@lock lk begin
            key = (job, CUDA.context())
            key in seen || push!(seen, key)
        end
        return
    end
    GPUCompiler.with_compile_hook(f, hook)
    recorded = Base.@lock lk copy(seen)   # a task `f` did not wait for may still report
    out = GD.CompiledKernel[]
    Base.@lock _CC.cufunction_lock begin
        for (job, ctx) in recorded
            res = GPUCompiler.cached_results(_CC.CUDACompilerResults, job)
            res === nothing && continue
            i = findfirst(e -> e[1] === ctx, res.kernels)
            i === nothing && continue      # never linked in this context (reflection only)
            fun = res.kernels[i][2]
            # the job key includes the world age, so the same kernel looked up in two worlds
            # (an eval or package load inside `f`) resolves to the same function twice
            any(o -> o.kernel.fun === fun, out) && continue
            F, TT = _job_signature(job)
            push!(out, GD.backend_wrap_kernel(RecordedKernel{F, TT}(job, fun, ctx)))
        end
    end
    return out
end

_fattr(k::RecordedKernel, a) = CUDA.context!(() -> Int(CUDA.attributes(k.fun)[a]), k.ctx)

function GD.backend_kernel_attributes(::CUDABackend, k::RecordedKernel)
    return (;
        registers = _fattr(k, CUDA.FUNC_ATTRIBUTE_NUM_REGS),
        local_mem_bytes = _fattr(k, CUDA.FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES),
        shared_mem_bytes = _fattr(k, CUDA.FUNC_ATTRIBUTE_SHARED_SIZE_BYTES),
        const_mem_bytes = _fattr(k, CUDA.FUNC_ATTRIBUTE_CONST_SIZE_BYTES),
        max_threads_per_block = _fattr(k, CUDA.FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK),
    )
end

function GD.backend_kernel_occupancy(::CUDABackend, k::RecordedKernel, block_size::Int)
    return CUDA.context!(k.ctx) do
        dev = CUDA.device(k.ctx)
        (;
            active_blocks_per_sm = Int(CUDA.active_blocks(k.fun, block_size)),
            warp_size = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_WARP_SIZE)),
            max_threads_per_sm = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_THREADS_PER_MULTIPROCESSOR)),
            shared_mem_per_sm = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MAX_SHARED_MEMORY_PER_MULTIPROCESSOR)),
        )
    end
end

# The occupancy API's block size, which CUDA.jl's KernelAbstractions backend asks for when the
# workgroup size is dynamic (`CUDAKernels.launch_threads`).
GD.backend_suggested_block_size(::CUDABackend, k::RecordedKernel) =
    CUDA.context!(() -> Int(CUDA.launch_configuration(k.fun).threads), k.ctx)

# The block size of a launch over `ndrange`: KernelAbstractions' launch geometry (in the package)
# with the tuning CUDA.jl's `KI.launch_configuration` returns, `CUDAKernels.launch_threads` with the
# backend's `prefer_blocks`, in the kernel's context.
function GD.backend_predicted_block_size(b::CUDABackend, ck::GD.CompiledKernel{<:RecordedKernel}, ndrange::Tuple)
    isdefined(_CC, :CUDAKernels) && isdefined(_CC.CUDAKernels, :launch_threads) || return nothing
    fun = ck.kernel.fun
    return CUDA.context!(ck.kernel.ctx) do
        GD._ka_launch_block_size(b, ck, ndrange, n -> _CC.CUDAKernels.launch_threads(fun, b.prefer_blocks, n, typemax(Int));
            checked = GD._prediction_checked(:CUDA, pkgversion(_CC)))   # CUDA.jl pins CUDACore to its own version
    end
end

# ── Launch records (src/launch_records.jl hooks) ───────────────────────────────────────────
# CUPTI's legacy activity API is process-wide: one pair of buffer callbacks and one set of enabled
# record kinds for the whole process. CUDA.jl's wrapper of it (`CUPTI.ActivityConfig`, `enable!`)
# keeps one global configuration and holds a lock for the whole block, so the recording uses the
# API directly, with its own callbacks and buffers, plus a callback subscriber on the driver's launch
# functions, and holds that same lock for its extent. The callback's correlation id joins each
# kernel record to the function handle that was launched: kernel names alone are not unique (one
# kernel compiled with two option sets, `@cuda name = …`, a method redefined in the block). The v2
# subscriber API is not used: it refuses to start in a process that has used the legacy one, which
# `CUDA.@profile` does. CUDA.jl's CUPTI module is looked up when a recording starts, behind
# `isdefined`, so that a binding that moved makes the recording step aside instead of breaking the
# extension's loading.
#
# A recording, in order: take the process's slot and CUDA.jl's lock; subscribe the launch callback;
# register the buffer callbacks; flush (buffers CUPTI still holds for another client come back, none
# of this recording's: it hands out no buffer before this flush is done); accept buffers; enable the
# kernel records; take the start timestamp and open the window (launch callbacks count from here);
# run `f`; close the window (launch callbacks after this are not the block's) and let callbacks in
# flight finish; synchronize the contexts the block launched in; take the finish timestamp; stop
# (disable, unsubscribe, flush, stop accepting, wait for callbacks in flight); read; release.
_cupti() = getfield(CUDA, :CUPTI)

# What the recording reads from CUDA.jl's CUPTI bindings, looked up when a recording starts.
struct _CuptiLayout
    launch_ids::Vector{UInt32}      # the driver launch functions the callback follows
    ex_ids::NTuple{2, UInt32}       # cuLaunchKernelEx and its _ptsz variant
    site::Int                       # offsets into CUpti_CallbackData
    params::Int
    context::Int
    correlation::Int
    api_enter::UInt32
end
const _LAUNCH_NAMES = (:CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel, :CUPTI_DRIVER_TRACE_CBID_cuLaunchKernel_ptsz,
    :CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx, :CUPTI_DRIVER_TRACE_CBID_cuLaunchKernelEx_ptsz,
    :CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel, :CUPTI_DRIVER_TRACE_CBID_cuLaunchCooperativeKernel_ptsz)
const _LAYOUT_NAMES = (_LAUNCH_NAMES..., :CUpti_CallbackData, :CUPTI_API_ENTER, :CUPTI_CB_DOMAIN_DRIVER_API,
    :CUpti_SubscriberHandle, :CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL, :CUPTI_ACTIVITY_FLAG_FLUSH_FORCED,
    :CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED)
function _cupti_layout(CUPTI::Module)
    for n in _LAYOUT_NAMES
        isdefined(CUPTI, n) || return "CUDA.jl's CUPTI module has no `$n`, which the recording reads"
    end
    T = CUPTI.CUpti_CallbackData
    off = Int[]
    for name in (:callbackSite, :functionParams, :context, :correlationId)
        i = findfirst(==(name), fieldnames(T))
        i === nothing && return "CUDA.jl's CUPTI.CUpti_CallbackData has no field `$name`, which the recording reads"
        push!(off, Int(fieldoffset(T, i)))
    end
    ids = UInt32[UInt32(getfield(CUPTI, n)) for n in _LAUNCH_NAMES]
    return _CuptiLayout(ids, (ids[3], ids[4]), off[1], off[2], off[3], off[4], UInt32(CUPTI.CUPTI_API_ENTER))
end

const _BUFFER_BYTES = 4 << 20    # one activity buffer: 16 912 kernel records of 248 B (CUDA 13.4)
# What is allocated for it. CUDA.jl 6.6's completion callback writes a trailer behind the 8 MiB of its own
# buffers, at a fixed offset, into any buffer CUPTI hands it: also one of a recording's, when a
# `CUDA.@profile` inside the block registered that callback meanwhile.
const _BUFFER_ALLOC = isdefined(CUDA, :CUPTI) && isdefined(CUDA.CUPTI, :buffer_size) && isdefined(CUDA.CUPTI, :trailer_size) ?
    max(_BUFFER_BYTES, CUDA.CUPTI.buffer_size + CUDA.CUPTI.trailer_size) : _BUFFER_BYTES
const _MAX_BUFFERS = 4096
const _CHUNK = 1 << 16           # launch-callback entries per chunk, 16 B each
const _MAX_CHUNKS = 4096
const _MAX_CONTEXTS = 64
const _MAX_EXCLUDED = 4096       # launches outside the window whose records the join can tell apart

# One recording. Everything the CUPTI callbacks write is preallocated here or comes from
# malloc/calloc, so the callbacks create no Julia object.
mutable struct _Recording
    const buffers::Vector{UInt}                    # malloc'd activity buffers, in request order
    const nbuffers::Threads.Atomic{Int}
    const refused::Threads.Atomic{Int}             # requests refused while accepting: no slot, or malloc failed
    const done::Vector{UInt}                       # completed buffers, their valid bytes and their sizes
    const done_bytes::Vector{UInt}
    const done_size::Vector{UInt}
    const ndone::Threads.Atomic{Int}
    const chunks::Vector{Threads.Atomic{UInt}}     # calloc'd (correlation id, function handle) entries
    const nlaunches::Threads.Atomic{Int}           # launch callbacks counted in the window, stored or not
    const excluded::Vector{UInt32}                 # correlation ids of the launches outside the window
    const nexcluded::Threads.Atomic{Int}
    const contexts::Vector{Threads.Atomic{UInt}}   # the contexts launches in the window were made in
    const ncontexts::Threads.Atomic{Int}
    const context_overflow::Threads.Atomic{Int}    # contexts beyond _MAX_CONTEXTS
    const layout::_CuptiLayout
    const accepting::Threads.Atomic{Bool}          # buffers are handed out: after the start flush, until the stop
    const window::Threads.Atomic{Bool}             # launches count: from the start timestamp until f returned
    subscriber::Ptr{Cvoid}
    registered::Bool                               # the buffer callbacks are registered
    enabled::Bool
    host_origin::UInt64
    origin::UInt64
    finish::UInt64
    dropped::Int
    leftovers::Int                                 # completions of the start flush: another client's buffers
    skipped_contexts::Int                          # contexts the block launched in that CUDA.jl no longer holds
    failure::String                                # what failed in the recorder after f, or ""
end
_Recording(layout::_CuptiLayout) = _Recording(zeros(UInt, _MAX_BUFFERS), Threads.Atomic{Int}(0), Threads.Atomic{Int}(0),
    zeros(UInt, _MAX_BUFFERS), zeros(UInt, _MAX_BUFFERS), zeros(UInt, _MAX_BUFFERS), Threads.Atomic{Int}(0),
    [Threads.Atomic{UInt}(0) for _ in 1:_MAX_CHUNKS], Threads.Atomic{Int}(0),
    zeros(UInt32, _MAX_EXCLUDED), Threads.Atomic{Int}(0),
    [Threads.Atomic{UInt}(0) for _ in 1:_MAX_CONTEXTS], Threads.Atomic{Int}(0), Threads.Atomic{Int}(0), layout,
    Threads.Atomic{Bool}(false), Threads.Atomic{Bool}(false), C_NULL, false, false, 0, 0, 0, 0, 0, 0, "")

# What the callbacks write into, read from CUPTI's threads too: an atomic field.
mutable struct _ActiveRecording
    @atomic r::Union{Nothing, _Recording}
end
const _ACTIVE = _ActiveRecording(nothing)
const _IN_FLIGHT = Threads.Atomic{Int}(0)                  # callbacks running now, of the three below
const _BUSY = Threads.Atomic{Bool}(false)                  # one recording at a time in the process
const _POISON = Ref{Union{Nothing, String}}(nothing)       # set after a failed stop or free: no recording starts again

# A no-op at the points where a recording can fail once it holds the slot. The hardware suite's
# probes redefine it in their own processes to inject a failure there; nothing else calls it.
_fault_point(::Symbol) = nothing

_errtext(err) = sprint(showerror, err)

# CUPTI asks for a buffer to write activity records into. It called this inside a launch, on the
# launching thread, in every request seen (one RTX 4080 SUPER, CUPTI 2026.3.1); the driver is in the
# middle of a call there, so it creates no Julia object: the buffer comes from malloc and its address
# goes into a preallocated slot. A NULL buffer makes CUPTI drop the records, which its dropped count
# reports. While the recording does not accept buffers (until its start flush is done, and once it
# stops) a request is refused without counting: the drops of that phase are reset or not its own.
function _cupti_buffer_requested(dest::Ptr{Ptr{UInt8}}, size::Ptr{Csize_t}, maxrecords::Ptr{Csize_t})
    Threads.atomic_add!(_IN_FLIGHT, 1)
    p = _hand_out_buffer(@atomic _ACTIVE.r)
    unsafe_store!(dest, Ptr{UInt8}(p))
    unsafe_store!(size, p == C_NULL ? Csize_t(0) : Csize_t(_BUFFER_BYTES))
    unsafe_store!(maxrecords, Csize_t(0))
    Threads.atomic_sub!(_IN_FLIGHT, 1)
    return
end
_hand_out_buffer(::Nothing) = C_NULL
function _hand_out_buffer(r::_Recording)
    r.accepting[] || return C_NULL
    i = Threads.atomic_add!(r.nbuffers, 1) + 1
    p = i <= length(r.buffers) ? Libc.malloc(_BUFFER_ALLOC) : C_NULL
    if p == C_NULL
        Threads.atomic_add!(r.refused, 1)
    else
        @inbounds r.buffers[i] = UInt(p)
    end
    return p
end

# CUPTI hands back a buffer it filled, on one of its own threads, not a Julia one (every completion
# seen on one RTX 4080 SUPER, those of cuptiActivityFlushAll included; Julia adopts the thread for
# the call). Only the address, the valid size and the size are stored, in preallocated slots; whether
# the recording allocated that buffer is checked when the records are read.
function _cupti_buffer_completed(::Ptr{Cvoid}, ::UInt32, buf::Ptr{UInt8}, size::Csize_t, valid::Csize_t)
    Threads.atomic_add!(_IN_FLIGHT, 1)
    _note_completion(@atomic(_ACTIVE.r), buf, size, valid)
    Threads.atomic_sub!(_IN_FLIGHT, 1)
    return
end
_note_completion(::Nothing, buf, size, valid) = nothing
function _note_completion(r::_Recording, buf::Ptr{UInt8}, size::Csize_t, valid::Csize_t)
    i = Threads.atomic_add!(r.ndone, 1) + 1
    if i <= length(r.done)
        @inbounds r.done[i] = UInt(buf)
        @inbounds r.done_bytes[i] = UInt(valid)
        @inbounds r.done_size[i] = UInt(size)
    end
    return nothing
end

# CUPTI calls this inside the driver's launch functions, at their entry, on the thread that launches:
# the launching task's. In the window it counts the launch, stores the correlation id and the function
# handle, and notes the context; outside it, it keeps the correlation id only, so that the join drops
# the launch's record. The only allocation is a calloc'd chunk once per _CHUNK launches.
function _cupti_launch(::Ptr{Cvoid}, ::UInt32, cbid::UInt32, data::Ptr{Cvoid})
    Threads.atomic_add!(_IN_FLIGHT, 1)
    _note_launch(@atomic(_ACTIVE.r), cbid, data)
    Threads.atomic_sub!(_IN_FLIGHT, 1)
    return
end
_note_launch(::Nothing, cbid, data) = nothing
function _note_launch(r::_Recording, cbid::UInt32, data::Ptr{Cvoid})
    lay = r.layout
    unsafe_load(Ptr{UInt32}(data + lay.site)) == lay.api_enter || return nothing
    corr = unsafe_load(Ptr{UInt32}(data + lay.correlation))
    if !r.window[]
        j = Threads.atomic_add!(r.nexcluded, 1) + 1
        j <= length(r.excluded) && (@inbounds r.excluded[j] = corr)
        return nothing
    end
    params = unsafe_load(Ptr{Ptr{Cvoid}}(data + lay.params))
    # The driver's parameter structs (CUPTI's generated_cuda_meta.h): cuLaunchKernelEx(_ptsz)_params
    # is {const CUlaunchConfig *config; CUfunction f; …}, the other launch functions' start with f.
    # The join checks that the records read and these handles agree on the names of recorded kernels.
    fun = unsafe_load(Ptr{UInt64}(params + (cbid == lay.ex_ids[1] || cbid == lay.ex_ids[2] ? 8 : 0)))
    i = Threads.atomic_add!(r.nlaunches, 1)
    c = i ÷ _CHUNK + 1
    base = c <= length(r.chunks) ? _chunk!(r.chunks[c]) : UInt(0)
    if base != 0     # no room: the entry is missing, and the join sees fewer entries than launches
        p = Ptr{UInt64}(base + 16 * (i % _CHUNK))
        unsafe_store!(p + 8, fun)
        unsafe_store!(p, UInt64(corr) | (UInt64(1) << 32))   # bit 32: the entry is written
    end
    _note_context!(r, UInt(unsafe_load(Ptr{Ptr{Cvoid}}(data + lay.context))))
    return nothing
end

function _chunk!(slot::Threads.Atomic{UInt})
    base = slot[]
    base == 0 || return base
    p = UInt(Libc.calloc(_CHUNK, 16))
    p == 0 && return UInt(0)
    old = Threads.atomic_cas!(slot, UInt(0), p)
    old == 0 && return p
    Libc.free(Ptr{Cvoid}(p))   # another launch made it first
    return old
end

# A context two launches note at once can take two slots; `_contexts` reads them deduplicated.
function _note_context!(r::_Recording, ctx::UInt)
    n = min(r.ncontexts[], length(r.contexts))
    for j in 1:n
        r.contexts[j][] == ctx && return
    end
    j = Threads.atomic_add!(r.ncontexts, 1) + 1
    if j <= length(r.contexts)
        r.contexts[j][] = ctx
    else
        Threads.atomic_add!(r.context_overflow, 1)
    end
    return
end
_contexts(r::_Recording) = unique!(filter!(!=(0), [r.contexts[j][] for j in 1:min(r.ncontexts[], length(r.contexts))]))

# Wait until no callback is running, at most `timeout_s`; whether none is.
function _quiesce(timeout_s::Float64 = 1.0)
    t0 = time_ns()
    while _IN_FLIGHT[] != 0
        (time_ns() - t0) / 1.0e9 > timeout_s && return false
        sleep(0.0005)
    end
    return true
end

_cupti_timestamp(CUPTI::Module) = (t = Ref{UInt64}(0); CUPTI.cuptiGetTimestamp(t); t[])
_dropped_records(CUPTI::Module) = (d = Ref{Csize_t}(0); CUPTI.cuptiActivityGetNumDroppedRecords(C_NULL, UInt32(0), d); Int(d[]))

# The runtime's name of a recorded kernel's function, or (nothing, why). Asked only for a function
# whose context CUDA.jl still holds as valid; never throws (a driver without cuFuncGetName, an error
# code, a context the block destroyed).
function _function_name(k::RecordedKernel)
    try
        _CC.isvalid(k.ctx) || return (nothing, "its context was destroyed")
        name = Ref{Cstring}(C_NULL)
        res = _CC.unchecked_cuFuncGetName(name, k.fun.handle)
        res == _CC.CUDA_SUCCESS || return (nothing, "cuFuncGetName returned $res")
        name[] == C_NULL && return (nothing, "cuFuncGetName returned no name")
        return (unsafe_string(name[]), "")
    catch err
        return (nothing, "cuFuncGetName failed: " * _errtext(err))
    end
end

function GD.backend_kernel_function(k::RecordedKernel)
    name, why = _function_name(k)
    return (; handle = UInt64(UInt(k.fun.handle)), name = something(name, ""), name_error = why)
end

# The CUDA.jl internals the recording reads. A missing one makes it step aside, not run unguarded.
const _CUPTI_NAMES = (:libcupti, :can_profile, :activity_lock, :callback_lock, :ActivityConfig,
    :process, :CUPTIError, :cuptiSubscribe, :cuptiEnableCallback, :cuptiUnsubscribe, :cuptiActivityRegisterCallbacks,
    :cuptiActivityEnable, :cuptiActivityDisable, :cuptiActivityFlushAll, :cuptiActivityGetNumDroppedRecords, :cuptiGetTimestamp)
const _CORE_NAMES = (:unchecked_cuFuncGetName, :CUDA_SUCCESS, :isvalid, :isactive, :CuPrimaryContext, :current_context, :context)

# How `CUPTI.process` takes the buffers: `:tuples` up to CUDA.jl 6.5, `:buffers` since 6.6, or `nothing`
# when it is neither.
function _results_layout(CUPTI::Module)
    fields = fieldnames(CUPTI.ActivityConfig)
    fields == (:activity_kinds, :available_buffers, :active_buffers, :results) && return :tuples
    fields == (:activity_kinds, :results) && isdefined(CUPTI, :BufferMemory) && isdefined(CUPTI, :ActivityBuffer) &&
        fieldtype(CUPTI.ActivityConfig, :results) == Vector{CUPTI.ActivityBuffer} &&
        fieldnames(CUPTI.ActivityBuffer) == (:ctx, :stream_id, :data, :valid_size) &&
        fieldtype(CUPTI.ActivityBuffer, :data) == CUPTI.BufferMemory && _BUFFER_ALLOC > _BUFFER_BYTES && return :buffers
    return nothing
end
# Whether CUDA.jl traces activity itself: 6.5 keeps the configuration in use, 6.6 only holds the lock, which
# an outer recording of this package holds too (that one is refused as `:nested`, further on)
_cuda_tracing(CUPTI::Module) =
    isdefined(CUPTI, :activity_config) ? CUPTI.activity_config[] !== nothing : islocked(CUPTI.activity_lock) && !_BUSY[]

function _launch_guard()
    _POISON[] === nothing || return (:teardown_failed, _POISON[])
    p = GD.profiler_attached()
    p === nothing || return (:profiler_attached, "the process runs under a profiler ($p), which holds CUPTI")
    isdefined(CUDA, :CUPTI) || return (:cupti_unavailable, "CUDA.jl has no CUPTI module")
    CUPTI = _cupti()
    for name in _CUPTI_NAMES
        isdefined(CUPTI, name) || return (:cupti_unavailable, "CUDA.jl's CUPTI module has no `$name`, which the recording reads")
    end
    for name in _CORE_NAMES
        isdefined(_CC, name) || return (:cupti_unavailable, "CUDA.jl's CUDACore has no `$name`, which the recording reads")
    end
    _results_layout(CUPTI) === nothing &&
        return (:cupti_unavailable, "CUDA.jl's CUPTI.ActivityConfig has other fields than the recording reads")
    CUPTI.can_profile() || return (:cupti_unavailable, "CUPTI.can_profile() is false: no profiling access on this system")
    _cuda_tracing(CUPTI) &&
        return (:cupti_in_use, "CUDA.jl's own CUPTI tracing is active (CUDA.@profile or CUPTI.enable!)")
    islocked(CUPTI.callback_lock) &&
        return (:cupti_in_use, "CUDA.jl's CUPTI callback subscriber is active (CUDA.code_sass or CUDA.@device_code_sass)")
    return nothing
end

# Start CUPTI. Never throws: on any failure it stops what started (the same state as after a normal
# stop) and returns (reason, detail, what the stop failed); `nothing` when the window is open.
function _cupti_start!(r::_Recording, CUPTI::Module)
    @atomic _ACTIVE.r = r
    try
        sub = Ref{CUPTI.CUpti_SubscriberHandle}(C_NULL)
        CUPTI.cuptiSubscribe(sub, @cfunction(_cupti_launch, Cvoid, (Ptr{Cvoid}, UInt32, UInt32, Ptr{Cvoid})), C_NULL)
        r.subscriber = Ptr{Cvoid}(sub[])
        for id in r.layout.launch_ids
            CUPTI.cuptiEnableCallback(UInt32(1), r.subscriber, CUPTI.CUPTI_CB_DOMAIN_DRIVER_API, id)
        end
        CUPTI.cuptiActivityRegisterCallbacks(
            @cfunction(_cupti_buffer_requested, Cvoid, (Ptr{Ptr{UInt8}}, Ptr{Csize_t}, Ptr{Csize_t})),
            @cfunction(_cupti_buffer_completed, Cvoid, (Ptr{Cvoid}, UInt32, Ptr{UInt8}, Csize_t, Csize_t)))
        r.registered = true
        _fault_point(:start)
        # A buffer CUPTI still holds for an earlier client comes back now, before this recording's records
        # can go into it; this recording hands out none before this flush is done. Seen after a
        # `CUDA.@profile` on another task (a cut-down run on one card: CUDA.jl's callback had handed out a
        # buffer for driver API records of this thread, and its own flush did not take it back). Such
        # buffers are neither read nor freed.
        CUPTI.cuptiActivityFlushAll(CUPTI.CUPTI_ACTIVITY_FLAG_FLUSH_FORCED)
        _quiesce()
        r.leftovers = min(r.ndone[], length(r.done))
        _dropped_records(CUPTI)   # the count resets on read: an earlier client's drops, and those of the refusals above
        r.accepting[] = true
        CUPTI.cuptiActivityEnable(CUPTI.CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL)
        r.enabled = true
        r.host_origin = time_ns()
        r.origin = _cupti_timestamp(CUPTI)   # after the enable: the block's wall time starts with f
        r.window[] = true
        return nothing
    catch err
        stop_failed = _cupti_stop!(r, CUPTI)
        reason = err isa CUPTI.CUPTIError && err.code == CUPTI.CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED ?
            :cupti_in_use : :cupti_unavailable
        return (reason, "CUPTI did not start: " * _errtext(err), stop_failed)
    end
end

# Stop: no more launches or buffers, disable the records, stop the launch callbacks, flush every
# buffer (the forced flush returns incomplete ones too), read the dropped count, detach the recording
# from the callbacks and wait for those still running. The buffer callbacks stay registered (CUPTI has
# no call to remove them) and are inert without a recording: they hand out no buffer. Never throws;
# returns what failed, or `nothing`.
function _cupti_stop!(r::_Recording, CUPTI::Module)
    r.window[] = false
    failed = String[]
    attempt(f, what) = try
        f()
    catch err
        push!(failed, what * ": " * _errtext(err))
    end
    r.enabled && attempt(() -> CUPTI.cuptiActivityDisable(CUPTI.CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL), "cuptiActivityDisable")
    r.enabled = false
    r.subscriber == C_NULL || attempt(() -> CUPTI.cuptiUnsubscribe(r.subscriber), "cuptiUnsubscribe")
    r.subscriber = C_NULL
    r.accepting[] = false
    if r.registered
        attempt(() -> (_fault_point(:flush); CUPTI.cuptiActivityFlushAll(CUPTI.CUPTI_ACTIVITY_FLAG_FLUSH_FORCED)), "cuptiActivityFlushAll")
        attempt(() -> (r.dropped = _dropped_records(CUPTI)), "cuptiActivityGetNumDroppedRecords")
    end
    @atomic _ACTIVE.r = nothing
    _quiesce() || push!(failed, "CUPTI callbacks were still running 1 s after the stop")
    return isempty(failed) ? nothing : join(failed, "; ")
end

# The completions after the flush at the start (by position: a leftover's address may have been
# reused since), and the buffers of this recording among them.
_completed(r::_Recording) = (r.leftovers + 1):min(r.ndone[], length(r.done))
_returned(r::_Recording) = Set(r.done[i] for i in _completed(r))
_unreturned(r::_Recording) = (ret = _returned(r);
    count(i -> r.buffers[i] != 0 && !(r.buffers[i] in ret), 1:min(r.nbuffers[], length(r.buffers))))

# Frees the buffers CUPTI handed back to this recording. One it did not hand back may still be
# CUPTI's (or went to another client's callbacks, when a `CUDA.@profile` inside `f` registered its
# own): it is left allocated, so that no record is ever written into freed memory.
function _free!(r::_Recording)
    returned = _returned(r)
    for i in 1:min(r.nbuffers[], length(r.buffers))
        r.buffers[i] in returned && Libc.free(Ptr{Cvoid}(r.buffers[i]))
        r.buffers[i] = 0
    end
    for c in r.chunks
        c[] == 0 || Libc.free(Ptr{Cvoid}(c[]))
        c[] = 0
    end
    return nothing
end

# Free what the policy allows (a free that throws is a failure like a failed stop), set the poison,
# reopen the slot. `GPUDiagnostics._teardown_policy` decides the flags. Never throws.
function _release!(r::_Recording, stop_failed)
    policy = GD._teardown_policy(stop_failed)
    if policy.free_buffers
        free_failed = try
            _fault_point(:free)
            _free!(r)
            nothing
        catch err
            "freeing the recording's buffers failed: " * _errtext(err)
        end
        free_failed === nothing || (policy = GD._teardown_policy(free_failed))
    end
    policy.poison === nothing || (_POISON[] = policy.poison)
    policy.release_slot && (_BUSY[] = false)
    return nothing
end

# Release CUDA.jl's lock, then the slot under the teardown policy. Never throws.
function _end_recording!(r::_Recording, CUPTI::Module, stop_failed)
    try
        unlock(CUPTI.activity_lock)
    catch err
        stop_failed = something(stop_failed, "releasing CUDA.jl's CUPTI lock failed: " * _errtext(err))
    end
    _release!(r, stop_failed)
    return nothing
end

# The contexts CUDA.jl holds as valid now, found without creating one: the active primary contexts of
# the devices and the current context.
function _known_contexts()
    known = CuContext[]
    for dev in CUDA.devices()
        _CC.isactive(_CC.CuPrimaryContext(dev)) && push!(known, _CC.context(dev))
    end
    try
        push!(known, _CC.current_context())
    catch     # no current context
    end
    return filter!(_CC.isvalid, known)
end

# Wait for every context the block launched in that CUDA.jl still holds (a record flushed before its
# kernel ended has no timestamps), also when one of them throws; returns the first error of a context.
# A context CUDA.jl no longer holds (the block destroyed it) is skipped and its handle is not passed to
# the driver. A failure of this wait itself goes to `r.failure`. Never throws.
function _synchronize(r::_Recording)
    first_error = nothing
    try
        _fault_point(:contexts)
        known = _known_contexts()
        for h in _contexts(r)
            i = findfirst(c -> UInt(c.handle) == h, known)
            if i === nothing
                r.skipped_contexts += 1
                continue
            end
            try
                CUDA.context!(() -> CUDA.device_synchronize(), known[i])
            catch err
                first_error === nothing && (first_error = err)
            end
        end
    catch err
        isempty(r.failure) && (r.failure = "waiting for the block's contexts failed: " * _errtext(err))
    end
    return first_error
end

# Close the window when `f` returned or threw: a launch callback from here on is not the block's.
# Callbacks already counting finish first, so that their contexts are waited for. Never throws.
function _close_window!(r::_Recording)
    r.window[] = false
    _quiesce()
    return nothing
end

# The kernel records of the buffers this recording allocated, through CUDA.jl's reader
# (`CUPTI.process` picks the record struct of the CUDA runtime in use).
function _records(r::_Recording, CUPTI::Module)
    kind = CUPTI.CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL
    cfg = if _results_layout(CUPTI) === :tuples
        results = Any[(C_NULL, UInt32(0), Ptr{UInt8}(r.done[i]), Csize_t(_BUFFER_BYTES), Csize_t(r.done_bytes[i])) for i in _completed(r)]
        CUPTI.ActivityConfig([kind], Vector{UInt8}[], Vector{UInt8}[], results)
    else       # wrapped without ownership: `_free!` frees them
        CUPTI.ActivityConfig([kind], [CUPTI.ActivityBuffer(C_NULL, UInt32(0),
            unsafe_wrap(CUPTI.BufferMemory, Ptr{UInt8}(r.done[i]), _BUFFER_BYTES; own = false), Int(r.done_bytes[i])) for i in _completed(r)])
    end
    out = GD._RecordRow[]
    CUPTI.process(cfg) do _, _, rec
        rec.kind == kind || return
        timed = !(rec.start == 0 && rec._end == 0)
        push!(out, (; corr = UInt32(rec.correlationId), name = rec.name == C_NULL ? "" : unsafe_string(rec.name),
            device = Int(rec.deviceId) + 1, stream = Int(rec.streamId),
            block = (Int(rec.blockX), Int(rec.blockY), Int(rec.blockZ)), grid = (Int(rec.gridX), Int(rec.gridY), Int(rec.gridZ)),
            start_ns = timed ? Int64(rec.start) - Int64(r.origin) : Int64(0),
            end_ns = timed ? Int64(rec._end) - Int64(r.origin) : Int64(0)))
    end
    return out
end

# Buffers completed during the block that the recording did not allocate (or more completions than
# slots), with the size each was handed to CUPTI with (this recording's are _BUFFER_BYTES; CUDA.jl's
# own are 8 MiB). They are not read, nor freed: whose memory they are is not known here. With CUDA.jl 6.6 a
# leftover of a `CUDA.@profile` that comes back here is lost to CUDA.jl's own cleanup, 8 MiB each time.
function _foreign_buffers(r::_Recording)
    owned = Set(r.buffers[i] for i in 1:min(r.nbuffers[], length(r.buffers)) if r.buffers[i] != 0)
    foreign = [Int(r.done_size[i]) for i in _completed(r) if !(r.done[i] in owned)]
    return length(foreign) + max(r.ndone[] - length(r.done), 0), foreign
end

# (correlation id, function handle) of every launch callback that stored its entry
function _launch_entries(r::_Recording)
    entries = Tuple{UInt32, UInt64}[]
    for i in 0:(min(r.nlaunches[], _CHUNK * length(r.chunks)) - 1)
        base = r.chunks[i ÷ _CHUNK + 1][]
        base == 0 && continue
        p = Ptr{UInt64}(base + 16 * (i % _CHUNK))
        w = unsafe_load(p)
        (w >> 32) & 1 == 1 && push!(entries, (UInt32(w & 0xffffffff), unsafe_load(p + 8)))
    end
    return entries
end

const _NO_RECORDS = GD._RecordRow[]
const _NO_ENTRIES = Tuple{UInt32, UInt64}[]
const _NO_IDS = UInt32[]
_capture(value, ran, reason, detail, wall_s, ncallbacks) = (; value, ran, reason, detail = String(detail), wall_s,
    block_ns = Int64(0), records = _NO_RECORDS, callbacks = _NO_ENTRIES, ncallbacks, excluded = _NO_IDS, dropped = 0, unreturned = 0)
_unrecorded(f, reason, detail) = (t0 = time_ns(); value = f(); _capture(value, false, reason, detail, (time_ns() - t0) / 1.0e9, 0))

# The capture of a recording that ran. Never throws: a failure is a reason, with the launch callbacks
# counted in the window.
function _capture_recorded(value, r::_Recording, CUPTI::Module, stop_failed)
    ncb = r.nlaunches[]
    wall_s = r.finish > r.origin ? (r.finish - r.origin) / 1.0e9 : (time_ns() - r.host_origin) / 1.0e9
    failed(reason, detail) = _capture(value, true, reason, detail, wall_s, ncb)
    try
        # after a failed stop, callbacks may still write: nothing is read
        stop_failed === nothing || return failed(:teardown_failed, stop_failed)
        isempty(r.failure) || return failed(:recorder_failed, r.failure)
        overflow = r.context_overflow[]
        overflow > 0 && return failed(:too_many_contexts,
            "the block launched in more than $_MAX_CONTEXTS contexts; $overflow were not waited for")
        r.nexcluded[] > length(r.excluded) && return failed(:records_unattributed,
            "more than $_MAX_EXCLUDED launches happened while the recording started or stopped (another task launching): " *
            "their records cannot all be told apart from the block's")
        nforeign, sizes = _foreign_buffers(r)
        nforeign > 0 && return failed(:foreign_buffer,
            "$nforeign completed buffers were not this recording's (sizes in bytes: $(join(sizes, ", ")); " *
            "this recording's are $_BUFFER_BYTES; $(r.nbuffers[]) handed out)")
        records = try
            _records(r, CUPTI)
        catch err
            return failed(:records_unreadable, "CUDA.jl's reader rejected a record: " * _errtext(err))
        end
        notes = String[]
        n = r.leftovers
        n == 0 || push!(notes, "$n buffer$(n == 1 ? "" : "s") another CUPTI client had left with CUPTI " *
            "$(n == 1 ? "was" : "were") flushed out at the start, not read")
        n = r.skipped_contexts
        n == 0 || push!(notes, "$n context$(n == 1 ? "" : "s") the block launched in $(n == 1 ? "is" : "are") no longer " *
            "held by CUDA.jl (destroyed inside the block?) and $(n == 1 ? "was" : "were") not waited for")
        dropped = r.dropped > 0 ? r.dropped : r.refused[]
        return (; value, ran = true, reason = nothing, detail = join(notes, "; "), wall_s, block_ns = Int64(r.finish - r.origin),
            records, callbacks = _launch_entries(r), ncallbacks = ncb,
            excluded = r.excluded[1:min(r.nexcluded[], length(r.excluded))], dropped, unreturned = _unreturned(r))
    catch err
        return failed(:recorder_failed, "reading the recording failed: " * _errtext(err))
    end
end

# Take the slot and CUDA.jl's lock, and start CUPTI. Never throws: returns the running recording, or
# (reason, detail) to step aside with, the slot and the lock released (or the slot closed under the
# teardown policy).
function _start_recording()
    local r, CUPTI
    try
        _fault_point(:guard)
        why = _launch_guard()
        why === nothing || return why
        CUPTI = _cupti()
        layout = _cupti_layout(CUPTI)
        layout isa String && return (:cupti_unavailable, layout)
        r = _Recording(layout)
    catch err
        return (:cupti_unavailable, "the recording's checks failed: " * _errtext(err))
    end
    Threads.atomic_cas!(_BUSY, false, true) && return (:nested, "another recording with launches is active in this process")
    # The slot is this call's from here on: every path below releases it, or closes it under the
    # teardown policy. CUDA.jl's own tracing holds this lock for its extent: holding it closes the race
    # with a `CUDA.@profile` that starts on another task after the guard looked. `islocked` first, as in
    # CUDA.jl's metrics session: the lock is reentrant, and a holder on this task is refused too.
    locked = try
        _fault_point(:lock)
        !islocked(CUPTI.activity_lock) && trylock(CUPTI.activity_lock)
    catch err
        _BUSY[] = false
        return (:cupti_unavailable, "CUDA.jl's CUPTI lock could not be taken: " * _errtext(err))
    end
    if !locked
        _BUSY[] = false
        return (:cupti_in_use, "CUDA.jl's CUPTI lock is held (CUDA.@profile or CUPTI.enable! is running)")
    end
    refused = _cupti_start!(r, CUPTI)
    refused === nothing && return r
    reason, detail, stop_failed = refused
    _end_recording!(r, CUPTI, stop_failed)
    stop_failed === nothing || (reason = :teardown_failed; detail *= "; then stopping failed: " * stop_failed)
    return (reason, detail)
end

# Compiled into the package image: the callbacks and the synchronization run inside the recorded
# block, where their first-call compilation would count as time outside any kernel.
precompile(_cupti_launch, (Ptr{Cvoid}, UInt32, UInt32, Ptr{Cvoid}))
precompile(_cupti_buffer_requested, (Ptr{Ptr{UInt8}}, Ptr{Csize_t}, Ptr{Csize_t}))
precompile(_cupti_buffer_completed, (Ptr{Cvoid}, UInt32, Ptr{UInt8}, Csize_t, Csize_t))
precompile(_synchronize, (_Recording,))
precompile(_close_window!, (_Recording,))
precompile(_quiesce, (Float64,))
precompile(_cupti_timestamp, (Module,))

function GD.backend_record_launches(f, ::CUDABackend)
    start = _start_recording()
    start isa _Recording || return _unrecorded(f, start...)
    r = start
    CUPTI = _cupti()
    stop_failed = "the recording was not stopped"
    local value
    try
        synced = false
        try
            value = try
                f()
            finally
                _close_window!(r)       # the block's launches end with f, whether it returned or threw
            end
            synced = true
            kernel_error = _synchronize(r)
            kernel_error === nothing || throw(kernel_error)   # an asynchronous error of the block's kernels
            r.finish = try
                _fault_point(:finish)
                _cupti_timestamp(CUPTI)
            catch err
                isempty(r.failure) && (r.failure = "reading the end of the block failed: " * _errtext(err))
                UInt64(0)
            end
        finally
            try
                # When f threw, its kernels may still run: wait for them before the forced flush hands
                # the buffers back. This wait never throws; f's exception is the one that propagates.
                synced || _synchronize(r)
            finally
                stop_failed = _cupti_stop!(r, CUPTI)
            end
        end
        return _capture_recorded(value, r, CUPTI, stop_failed)
    finally
        _end_recording!(r, CUPTI, stop_failed)
    end
end

# PTX / SASS binary versions the kernel was built for, plus the `ptxas --verbose` report of a
# regenerated compile. The driver attribute `local_mem_bytes` lumps the call-ABI stack frame
# (arguments/returns of device functions Julia did not inline, private arrays) together with
# true register spills; only ptxas separates them, and it also names every function it
# assembled out of line. CUDA.jl compiles through the ptxas of `CUDACore.CUDA_Compiler` (the
# bundled CUDA_Compiler_jll, or the local toolkit under the `local` preference), so that same
# binary is run here on the module PTX of the recorded job (the options the runtime
# compiled with: `always_inline`, `maxthreads` = the static KA workgroup size); the register
# count is checked against the runtime attribute so a mismatched regeneration is flagged, not
# trusted. Costs a few seconds of compiler time; nothing is launched.
function GD.backend_kernel_isa_info(::CUDABackend, ck::GD.CompiledKernel{<:RecordedKernel})
    k = ck.kernel
    info = Dict{String, Any}()
    vnum(x) = VersionNumber(divrem(x, 10)...)
    try
        info["ptx_version"] = string(vnum(_fattr(k, CUDA.FUNC_ATTRIBUTE_PTX_VERSION)))
        info["binary_version"] = string(vnum(_fattr(k, CUDA.FUNC_ATTRIBUTE_BINARY_VERSION)))
    catch err
        @warn "kernel_resources: PTX/binary version attributes unavailable" exception = err
    end
    try
        merge!(info, _ptxas_report(k.job))
        if haskey(info, "ptxas_registers")
            info["ptxas_matches_attributes"] = info["ptxas_registers"] == _fattr(k, CUDA.FUNC_ATTRIBUTE_NUM_REGS)
        end
    catch err
        @warn "kernel_resources: ptxas report unavailable — reporting driver attributes only" exception = err
    end
    return info
end

_ptxas_cmd() = _CC.CUDA_Compiler.ptxas()

function _ptxas_report(job)
    io = IOBuffer()
    GPUCompiler.code_native(io, job; raw = true, dump_module = true)   # the module PTX of the recorded job
    ptx = String(take!(io))
    m = match(r"\.target\s+(sm_\w+)", ptx)
    m === nothing && error("no .target line in the generated PTX")
    arch = m[1]
    ptxfile = tempname(; cleanup = false) * ".ptx"
    write(ptxfile, ptx)
    try
        cmd = `$(_ptxas_cmd()) --verbose --gpu-name $arch --output-file /dev/null $ptxfile`
        buf = IOBuffer()   # ptxas writes its report to stderr; capture both streams
        proc = run(pipeline(ignorestatus(cmd); stdout = buf, stderr = buf))
        log = String(take!(buf))
        # a failed assembly can still print part of a report: no figures are better than partial ones
        success(proc) || error("ptxas failed on the regenerated PTX: " * first(strip(log), 240))
        return GD._parse_ptxas_verbose(log)
    finally
        rm(ptxfile; force = true)
    end
end


# ── Static instruction mix (src/instruction_mix.jl hook) ────────────────────────────────────
# CUDA.jl's `code_sass` disassembles the cubin from a CUPTI module-load callback, i.e. it
# LOADS the module on the current device — impossible for a cubin of another architecture.
# So the job is compiled here directly (`CUDACore.compile`: LLVM → PTX → the bundled ptxas →
# cubin, no device involved) and the bundled `nvdisasm` reads the cubin. The job is the
# recorded one (the runtime's own config, `sm_NNa` for the device it ran on) or, for
# `target = "sm_90"`, the same options with the architecture (and the PTX ISA, feature set and
# system-atomics flag CUDACore derives from it) overridden; ptxas's `.sectioninfo @"SHI_REGISTERS=N"` gives the
# register count to check against the runtime attribute.
const _GPUC = GPUCompiler

# Target fields that are the kernel's own options, not properties of the architecture.
const _KERNEL_TARGET_FIELDS = (:minthreads, :maxthreads, :blocks_per_sm, :maxregs, :fastmath)

# The CompilerJob of `ck` (the recorded one; for a target, its options with the architecture
# overridden) and its ISA name.
function _mix_job(ck::GD.CompiledKernel{<:RecordedKernel}, target)
    job = ck.kernel.job
    if target !== nothing
        rec = job.config.target
        base = _CC.compiler_config(CUDA.device(ck.kernel.ctx); kernel = true, arch = String(target))
        T = typeof(rec)
        tgt = T((f in _KERNEL_TARGET_FIELDS ? getfield(rec, f) : getfield(base.target, f) for f in fieldnames(T))...)
        # everything else (name, always_inline, debug level, …) stays the recorded config's
        job = _GPUC.CompilerJob(job.source, _GPUC.CompilerConfig(job.config; target = tgt, params = base.params))
    end
    return job, _CC.cpu_name(job.config.params.sm)
end

function GD.backend_kernel_machine_code(::CUDABackend, ck::GD.CompiledKernel{<:RecordedKernel}, target)
    job, isa = _mix_job(ck, target)
    compiled = _CC.compile(job)
    cubin = tempname(; cleanup = false) * ".cubin"
    write(cubin, compiled.image)
    text = try
        # with the inlining chain of each instruction's source line (the cubin carries line
        # tables at the default debug level: CUDACore passes ptxas `--generate-line-info`)
        read(`$(_CC.CUDA_Compiler.nvdisasm()) --print-code --print-line-info-inline $cubin`, String)
    finally
        rm(cubin; force = true)
    end
    # nvdisasm prints no register count; kernel_resources carries ptxas's
    return (; text, vendor = :nvidia, isa, native = target === nothing, registers = missing)
end

# Typed IR count: the optimized module of the same job, walked with CUDACore's LLVM.jl.
function GD.backend_kernel_ir_counts(::CUDABackend, ck::GD.CompiledKernel{<:RecordedKernel}, target)
    job, isa = _mix_job(ck, target)
    walked = _GPUC.JuliaContext() do ctx
        ir, _ = _GPUC.compile(:llvm, job)
        (GD._ir_counts(LLVM, ir), GD._ir_allocas(LLVM, ir))
    end
    return (; functions = first(walked), allocas = last(walked), isa)
end


# Versions for host_snapshot: the CUDA driver and runtime CUDA.jl binds, the NVML driver string
# when NVML answers, and the package version.
function GD.backend_versions(::CUDABackend)
    nvml = try string(NVML.driver_version()) catch; missing end
    return (; driver = string(CUDA.driver_version()) * (ismissing(nvml) ? "" : " (driver $nvml)"),
        runtime = string(CUDA.runtime_version()), package = "CUDA.jl " * string(pkgversion(CUDA)))
end

end
