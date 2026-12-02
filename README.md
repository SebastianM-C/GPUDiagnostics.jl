# GPUDiagnostics.jl

[![CI](https://github.com/SebastianM-C/GPUDiagnostics.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/SebastianM-C/GPUDiagnostics.jl/actions/workflows/CI.yml)
[![Docs](https://img.shields.io/badge/docs-stable-blue.svg)](https://SebastianM-C.github.io/GPUDiagnostics.jl/)

Vendor-neutral runtime diagnostics for [KernelAbstractions](https://github.com/JuliaGPU/KernelAbstractions.jl)
kernels. Everything dispatches on the KA `Backend`; the CUDA.jl and AMDGPU.jl extensions supply the
vendor methods, and the `CPU` backend gets host fallbacks so the plumbing runs (and is tested) without a
GPU. No kernel is modified by any of it.

Not registered yet: `pkg> add https://github.com/SebastianM-C/GPUDiagnostics.jl`.

## What it answers

| question | instrument | docs |
|---|---|---|
| Which device, how many, how much memory, power, utilization? | `gpu_device_count`, `gpu_device!`, `gpu_memory_info`, `gpu_power`, … | [device API](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/device_timing/) |
| How long does each kernel launch take, when launches are queued asynchronously? | `LaunchTimer` (one device-event pair per launch), `first_launch_s` | [kernel timing](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/device_timing/) |
| What did the device do while the code ran — power, clocks, temperature, achieved occupancy? | `with_gpu_sampler` (an out-of-process child, one TSV row per device per tick), `gpu_telemetry_stats` | [telemetry](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/telemetry/) |
| What FP64 / FP32 rate can scalar code reach on this device, at the clocks it holds? | `peak_flops_probe` / `measure_peak_flops` (FMA-chain probe swept over chains × launch size, never routed to matrix units; `measure_gemm_flops` is the matrix-unit reference) | [measured peak](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/peaks_probes/) |
| What does a launch cost; what is this host, really? | `measure_launch_overhead`, `host_snapshot` (threads vs cgroup quota, driver / runtime versions) | [probes](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/peaks_probes/) |
| Registers, spills, shared memory, theoretical occupancy of the kernels that actually ran, at which block size? | `compiled_kernels`, `kernel_resources` → `KernelResources` (`block_size_source`: static, predicted for an `ndrange`, recorded launches, suggested, assumed) | [resource report](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/resources_mix/) |
| Which kernels of code I do not instrument hold the device time, and with which block sizes were they launched (NVIDIA)? | `kernel_times(f, backend)` → `KernelTimes`; `compiled_kernels(f, backend; launches = true)` for the launches of each kernel (CUPTI, opt-in, process-wide) | [kernel timing](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/device_timing/) |
| Is the kernel's local memory / scratch spills or private arrays, and from which source lines? | `kernel_instruction_mix(...).memory` (spill-tagged subset of the local accesses), `memory_sites`, `kernel_ir_mix(...).allocas` | [memory traffic](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/memory_traffic/) |
| Which lines generate a kernel's memory traffic, measured (NVIDIA)? | `hw_counter_command(...; set = :traffic)`, `hw_counter_instructions`, `memory_traffic(mix, ics)`, `memory_sites(traffic)` | [memory traffic](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/memory_traffic/) |
| What did L1, L2 and DRAM do with that traffic, per kernel (NVIDIA)? | `hw_counter_command(...; set = (:traffic, :caches))`, `cache_traffic(h; traffic)` → `CacheTraffic` | [memory traffic](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/memory_traffic/) |
| What instructions is the kernel made of — here, or on a GPU I have not rented yet? | `kernel_instruction_mix` (AMD ISA / NVIDIA SASS by class, per loop; `target = "gfx942"` cross-compiles), `kernel_ir_mix`, `fp64_issue_floor` | [instruction mix](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/resources_mix/) |
| Hardware counters per dispatch on AMD or NVIDIA? | `hw_counter_command`, `hw_counters`, `hw_counter_derived` (rocprofv3 / Nsight Compute) | [hardware counters](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/hw_counters/) |
| How do I store or read all of that? | `diagnostics_dict(x; prefix)` (flat TOML-safe dicts, stable keys), `show`, Tables.jl on `GPUTelemetry` | [report layer](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/report/) |

Which of these a backend implements is declared through `supports(backend, :feature)` /
`capabilities(backend)`; an entry point of an undeclared feature throws `BackendUnsupported`. A value a
backend cannot report is `missing`, never a sentinel.

## Thirty seconds

```julia
using GPUDiagnostics, CUDA                      # or AMDGPU
backend = CUDABackend()

timer = LaunchTimer()
result, telem = with_gpu_sampler(backend, 0.5) do
    lane = launch_lane(timer, backend)
    for item in work
        e0 = launch_tick(timer, backend)
        my_kernel!(backend)(item; ndrange = n)  # asynchronous
        launch_tock!(timer, lane, backend, e0)
    end
    KernelAbstractions.synchronize(backend)
end

timer                                           # per-device first / median / max launch seconds
telem                                           # ticks, window, power / clock / occupancy means and busy medians
ck = only(compiled_kernels(() -> my_kernel!(backend)(first(work); ndrange = n), backend; pattern = r"my_kernel!"))
kernel_resources(backend, ck)                   # registers, spills, LDS, theoretical occupancy
m = kernel_instruction_mix(backend, ck)         # class × loop table; m.hot_loop is the per-slot floor
fp64_issue_floor(m; n_slots, peak_fp64_flops = measure_peak_flops(backend), kernel_time_s = median_launch_s)

merge!(manifest, diagnostics_dict(timer; prefix = "kernel_"), diagnostics_dict(telem; prefix = "sampler_"))
```

## Reading the numbers

The [caveats page](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/caveats/) collects the traps
that have already cost time: static counts are code, not execution; `compute_util` is not comparable
across vendors; `thread_fill_occupancy` is an upper bound; the `atomic_fallback` class is not spill
traffic; read busy medians, not window means. The
[`skills/gpudiagnostics`](skills/gpudiagnostics/SKILL.md) file is the same material as a one-page
decision guide for coding agents.

## Testing

`Pkg.test()` runs without a GPU (CPU fallbacks, fixtures of real rocprofv3 and ncu collections, a conformance
suite over the capability declarations). The hand-run hardware suite exercises the vendor paths:

```
GPUDIAGNOSTICS_GPU=cuda julia --project=test/gpu -e 'using Pkg; Pkg.resolve(); Pkg.instantiate(); include("test/gpu/runtests.jl")'
GPUDIAGNOSTICS_GPU=rocm …
```

Hardware the package has been exercised on (hand-run suite, or the probe / sampler / counter paths
through a production campaign). The rows date from v0.4.2; what ran again while v0.8.0 or v0.9.0 was
developed is marked as such:

| card | architecture | what ran |
|---|---|---|
| NVIDIA A100 PCIe 40 GB | sm_80 | hardware suite; swept peak probe (99 % of spec); sampler without GPM (Ampere). v0.8.0: hardware suite with the `traffic` preset (Nsight Compute 2026.3.1). v0.9.0: hardware suite with launch records, against Nsight Compute's block sizes, and with the `caches` preset collected together with `traffic`. The `fp32` metrics on known counts (Nsight Compute 2026.3.1) |
| NVIDIA H100 PCIe | sm_90 | hardware suite (also with the A100 in one process); probe, sampler, GPM. The hardware suite with the `fp32` preset on known counts (Nsight Compute 2026.3.1) |
| NVIDIA H100 NVL | sm_90 | v0.8.0: hardware suite with the `traffic` preset (Nsight Compute 2026.1.0); measured memory traffic of every kernel of a particle-in-cell step. v0.9.0: hardware suite with launch records, against Nsight Compute's block sizes, and with the `caches` preset collected together with `traffic` |
| NVIDIA H100 SXM | sm_90 | probe, sampler, GPM; Nsight Compute counter presets (`fp64`, `issue`, `occupancy`, `memory`, `l2`) |
| NVIDIA H200 SXM | sm_90 | probe, sampler, GPM |
| NVIDIA B200 | sm_100 | probe, sampler, GPM |
| NVIDIA B300 (Blackwell Ultra) | sm_103 | hardware suite; probe (1.20 TFLOP/s FP64, the datasheet figure); the ncu presets of v0.4.2 (ncu ≥ 2025.3) |
| NVIDIA RTX 5090 | sm_120 | hardware suite; probe; all ncu presets (`fp32` on known counts, and `dram`, with Nsight Compute 2026.3.1) |
| NVIDIA RTX 4080 SUPER | sm_89 | hardware suite; probe. v0.8.0: hardware suite without its measured part (no Nsight Compute on that machine). v0.9.0: hardware suite with launch records |
| AMD Instinct MI300X | gfx942 | rocprofv3 presets (`fp64`, `memory`, `issue`, `occupancy`, `l2`; the `fp32` counters on a known FMA count, and the `dram_write` counters on known-answer kernels, rocprofv3 1.4.1); `gpu_metrics` v1.6 / v1.9 decode and residencies; probe under the power cap |
| AMD Instinct MI350X | gfx950 | v0.8.0: hardware suite (static views, a two-counter collection); by hand, outside the suite: the five rocprofv3 presets collect (`amd_active_clock_GHz` reads too high there), scratch and spill cross-checks of the static memory view. v0.9.0: hardware suite with the suggested and predicted workgroup size (AMDGPU.jl 2.13.1, ROCm 10.2.1) |
| AMD Radeon Pro W7900 | gfx1100 | hardware suite; `issue` and `occupancy` presets (the part has no FP64 / TA / TCP / TCC counters) |

Two caveats that came out of that coverage: NVML GPM's FP64 utilization does not see the FP64 path on
sm_120 / sm_103 (#42), and a peak probe measured inside a profiled process is not a peak (#43).

## Porting a backend

A backend declares its features with `GPUDiagnostics.supports(::MyBackend, ::Val{:feature}) = true`
and implements the `backend_*` hooks behind them. The
[porting page](https://SebastianM-C.github.io/GPUDiagnostics.jl/dev/porting/) lists them; `:ir_mix` (a
GPUCompiler job over LLVM IR) is the one every GPU backend should have.

## Related packages

- [GPUInspector.jl](https://github.com/pc2/GPUInspector.jl) — NVIDIA-only inspection and micro-benchmarks
  (peak FLOPS, memory bandwidth, host-device / peer-to-peer transfers, stress tests). GPUDiagnostics is
  vendor-neutral through the KernelAbstractions backend, and adds the compile-time / static-code side
  (resource report, instruction mix, cross-compilation) plus the rocprofv3 / Nsight Compute collectors; it does not
  duplicate the bandwidth benchmarks.
- [NVTX.jl](https://github.com/JuliaGPU/NVTX.jl) — range and mark annotations for Nsight Systems
  timelines. Complementary: NVTX labels host regions for a profiler GUI, `LaunchTimer` measures
  individual kernels with device events at run time, without a profiler attached.
- [LIKWID.jl](https://github.com/JuliaPerf/LIKWID.jl) — hardware performance counters through LIKWID,
  primarily for the CPU (LIKWID also has NVIDIA and ROCm counter backends). GPUDiagnostics reaches the
  GPU counters through the vendor tools instead.
- CUDA.jl's `@profile` and AMDGPU.jl's profiling — the vendor packages' own integrated profilers, for
  per-kernel timelines of a single session.

## Provenance

Written with the help of [Claude Code](https://claude.com/claude-code) and developed and tested against
the needs of [ElectronDynamicsModels.jl](https://github.com/SebastianM-C/ElectronDynamicsModels.jl),
where it started as an in-repo sub-package. Design decisions, validation on real hardware and the
measurements quoted in the docs are the maintainer's; expect rough edges outside the paths that project
exercises.
