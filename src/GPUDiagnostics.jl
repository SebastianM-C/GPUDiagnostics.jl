"""
    GPUDiagnostics

Vendor-neutral runtime diagnostics for KernelAbstractions code. Every entry point dispatches on
the KA `Backend`; the CUDA.jl / AMDGPU.jl package extensions supply the vendor methods, loaded
on demand when the vendor package is in the session, and the KA `CPU` backend gets host
fallbacks so the plumbing (and its tests) run without a GPU.

- **Capabilities** — `supports(backend, :feature)` / `capabilities(backend)` say which of the
  subsystems below a backend implements (`FEATURES`); an entry point of an undeclared feature
  throws `BackendUnsupported` naming the feature and, when known, the package to load.
- **Device API** — `gpu_device_count`, `gpu_device`, `gpu_device!`, `gpu_name`, `gpu_arch`,
  `gpu_sm_count`, `gpu_max_threads_per_sm`, `gpu_memory_info`, `gpu_power`, `gpu_utilization`,
  `thread_fill_occupancy`. KernelAbstractions has no device management of its own.
- **Device-event kernel timing** — `gpu_event` / `gpu_elapsed` on the task-local launch stream,
  and `LaunchTimer` + `launch_times` for one event pair per launch: the only kernel clock that
  works when launches are queued asynchronously (a host clock measures enqueue latency).
- **Telemetry** — `gpu_sample` is one snapshot of a device (power / utilization / VRAM / SM and
  memory clocks / edge and hotspot temperature / power limit / throttle-reason bitmask — decoded by
  `throttle_reasons` — plus NVIDIA GPM hardware counters where available: ACHIEVED SM occupancy,
  FP64 / FP32 / tensor pipe and DRAM-bandwidth utilization, PCIe / NVLink traffic);
  `with_gpu_sampler` runs a function while a child process takes that sample per device per tick
  into a TSV, and `gpu_telemetry_stats` reduces the resulting `GPUTelemetry` column table
  (means, peaks, busy-window means and medians, the power-capped fraction). In-process sampling
  wedges behind a backed-up kernel stream or is suspended by Julia's GC/timer coupling; a child
  is immune.
- **Measured peak** — `peak_flops_probe(backend, T)` / `measure_peak_flops`: a dependent-FMA-chain
  kernel, swept over a small geometry grid (chains per thread × launch size), gives the
  attainable vector FP64 (or FP32) rate of the device at the clocks it actually holds, never
  routed to matrix/tensor units, with the winning geometry recorded. `measure_gemm_flops` is the
  matrix-unit rate for the same device, an upper reference. Runs on every backend, the CPU included.
- **Compile-time resource report** — `compiled_kernels(f, backend)` records the kernels a block
  of code compiles or launches (through the compiler's lookup hook, so closures inside driver
  functions are reachable too) and `kernel_resources` reports registers, spill/stack and shared (LDS) memory, and the
  runtime's theoretical occupancy at a block size whose source it states (static, predicted for an
  `ndrange`, recorded launches, the runtime's suggestion, or assumed) — plus the SGPR/VGPR/
  spill counts from the AMD ISA dump.
- **Static instruction mix** — `kernel_instruction_mix` counts the compiled instruction stream
  (AMD ISA / NVIDIA SASS) by class — FP64 fma/add/mul/transcendental/other/packed, FP32,
  integer, scalar, memory, LDS, control, waits — for the whole kernel and for each loop of its
  control-flow graph (the hot per-slot loop in particular), natively or **cross-compiled** for a
  target that is not present (`target = "gfx942"`, `"sm_90"`); `kernel_ir_mix` counts the same
  job's optimized LLVM IR by typed opcode (the arithmetic before backend contraction);
  `fp64_issue_floor` turns a per-slot FP64 count and the measured FP64 rate into the FP64-pipe
  time floor per launch.
- **Per-kernel device time** — `kernel_times(f, backend)` runs a block with launch recording and adds
  up its launches per kernel (CUDA): launches, total and median device-side duration, share of the
  block's wall time, launched block sizes, plus the time any kernel ran, the overlap and the time
  outside any kernel (`kernel_times(cks)` does the same for the entries of `compiled_kernels(f, backend;
  launches = true)`).
- **Cheap probes** — `measure_launch_overhead` (device / enqueue / round-trip cost of a launch:
  the floor below which launches dominate) and `host_snapshot` (Julia and BLAS threads against
  the host cores AND the cgroup CPU quota, memory limits, OS kernel, driver / runtime / vendor
  package versions, warnings as data); `first_launch_s` / `launch_times(; skip_first)` separate
  the JIT-carrying first launch from the steady state.
- **Report layer** — `diagnostics_dict(x; prefix)` turns every result type (`KernelResources`,
  `KernelInstructionMix`, `IRMix`, `FP64IssueFloor`, `LaunchTimer`, `GPUTelemetry`,
  `HWCounters`) into a flat `Dict{String, Any}` of TOML-safe scalars with stable, additive
  keys (a value the backend could not report is omitted; every dict carries
  `gpudiagnostics_schema`), and each result type prints as a readable summary. `GPUTelemetry`
  implements Tables.jl, so DataFrames / CSV.jl consume it directly.
- **Per-dispatch hardware counters** — `hw_counter_command` wraps a process in rocprofv3 or
  Nsight Compute. `hw_counters` parses raw CSV into `HWCounters`, retaining each dispatch's
  identity, resources, device, native counters and units. `hw_counter_derived` returns aligned
  derived columns; `hw_counter_summary` / `diagnostics_dict` explicitly reduce them. Parsing
  needs no GPU or vendor package. Sampled counters remain in `GPUTelemetry`.

"""
module GPUDiagnostics

import Adapt
import KernelAbstractions
import KernelAbstractions as KA
import Statistics
import TOML
using LinearAlgebra: LinearAlgebra
import Tables
using KernelAbstractions: Backend, @kernel, @index, @Const

export FEATURES, supports, capabilities, BackendUnsupported,
    gpu_device_count, gpu_device, gpu_device!, gpu_name, gpu_arch,
    gpu_sm_count, gpu_max_threads_per_sm, gpu_memory_info, gpu_power, gpu_utilization,
    thread_fill_occupancy,
    gpu_event, gpu_elapsed, LaunchTimer, launch_times, first_launch_s, launch_lane, launch_tick, launch_tock!,
    LaunchOverhead, measure_launch_overhead, HostSnapshot, host_snapshot, backend_versions,
    gpu_sample, gpu_sampler_sources, sampler_source, SamplerSource, telemetry_child_main,
    with_gpu_sampler, GPUTelemetry, gpu_telemetry_stats, throttle_reasons, THROTTLE_REASON_BITS,
    measure_peak_flops, peak_flops_probe, PeakProbe, measure_gemm_flops,
    CompiledKernel, KernelResources, KernelOccupancy, compiled_kernels, kernel_resources, BLOCK_SIZE_SOURCES,
    KernelLaunch, LaunchRecording, LAUNCH_NOT_RECORDED_REASONS, LAUNCHES_DEFAULT, KernelTimes, kernel_times, kernel_times_by_kernel,
    MIX_CLASSES, SASS_RULES, AMD_RULES, MixLoop, InstructionMix, KernelInstructionMix, FP64IssueFloor,
    instruction_mix, kernel_instruction_mix, fp64_issue_floor,
    MEMORY_SPACES, MEMORY_CLASSES, MemoryAccess, SourceFrame, memory_sites, user_frame, is_exception_helper, IRAlloca,
    IR_CLASSES, IRMix, kernel_ir_mix,
    diagnostics_dict, GPUDIAGNOSTICS_SCHEMA,
    amd_gpu_metrics, amd_throttle_reasons, AMD_THROTTLER_BITS,
    CounterSet, COUNTER_SETS, HWDispatch, HWCounters, HWCounterAvailability,
    HWCounterCollector, RocprofV3, NsightCompute,
    hw_counter_command, hw_counter_provenance, hw_counter_export_command, hw_counters, hw_counter_derived,
    InstructionCounters, hw_counter_source_command, hw_counter_instructions,
    TRAFFIC_CLASSES, TRAFFIC_ORDERS, MeasuredAccess, MemoryTraffic, memory_traffic,
    CACHE_CLASSES, CacheTraffic, cache_traffic,
    hw_counter_summary, hw_counter_status, hw_counters_available, hw_counter_permission, hw_counter_kernels,
    hw_counter_window, hw_counter_by_kernel, hw_counter_limiter, kernel_name_stem, kernel_group, KA_ENZYME_KERNELS,
    NVIDIA_STALL_REASONS, PROFILER_ENV, profiler_attached

include("capabilities.jl")   # supports/capabilities trait + BackendUnsupported; declared per backend by ext/
include("device_api.jl")   # generics + CPU fallbacks + LaunchTimer; vendor methods in ext/ (hooks: backend_*)
include("amd_gpu_metrics.jl")   # the amdgpu `gpu_metrics` blob: throttler state, MI300 residencies, per-XCD clocks
include("sampler.jl")      # gpu_sample sources, the telemetry child, with_gpu_sampler, gpu_telemetry_stats
include("peakflops.jl")    # FMA-chain FP64 peak probe
include("launches.jl")     # the launch records of a recorded kernel (types)
include("resources.jl")    # compile-time resource report: registers / spills / LDS / occupancy
include("launch_records.jl")   # recording launches: the backend hook, the join and its checks
include("kernel_times.jl")     # per-kernel device time of a recorded block
include("memory_access.jl")     # memory instructions by space / spill tag / source line; the IR's surviving allocas
include("instruction_mix.jl")   # static instruction mix of the disassembly + loop nest + FP64-issue floor
include("counter_csv.jl")
include("hw_counters.jl")
include("rocprof.jl")           # AMD raw parser and architecture-qualified normalization
include("ncu.jl")
include("instruction_counters.jl")   # Nsight Compute's per-instruction metrics (the source page)
include("memory_traffic.jl")         # the static memory breakdown joined with them on the instruction offset
include("cache_traffic.jl")          # what L1, L2 and DRAM did with a kernel's traffic (the :caches preset)
include("counter_groups.jl")    # per-kernel tables over a multi-kernel collection, limiter labels
include("report.jl")            # diagnostics_dict (flat TOML-safe dicts), show methods, Tables.jl on GPUTelemetry
include("probes.jl")            # launch-overhead probe, host environment snapshot (cgroup quota, versions)

end
