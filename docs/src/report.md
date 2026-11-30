# Report layer

```julia
merge!(manifest["gpu"], diagnostics_dict(kernel_resources(backend, ck); prefix = "kernel_"),
                        diagnostics_dict(m; prefix = "kernel_mix_"), diagnostics_dict(m.ir; prefix = "kernel_ir_"),
                        diagnostics_dict(timer; prefix = "kernel_"), diagnostics_dict(telem; prefix = "sampler_"))
r                                   # every result type prints as a small table (show)
using DataFrames; DataFrame(telem)  # GPUTelemetry is a Tables.jl column table
```

`diagnostics_dict` gives a flat `Dict{String, Any}` of TOML-safe scalars under stable keys: keys are
additive within a schema version, a value the backend could not report is omitted rather than written as a
sentinel, and every dict carries `gpudiagnostics_schema`. The IR counts are a separate dict so the
`kernel_mix_` and `kernel_ir_` families stay apart. The dict of a measured `MemoryTraffic` names its keys
`traffic_…`, so it can share a prefix with the static mix of the same kernel; the per-kernel cache view
(`CacheTraffic`) names its keys `caches_…` for the same reason.

`memory_sites` returns a vector of named tuples, which is a Tables.jl row table. Its row type is fixed, so a
table without rows still has its columns (`DataFrame(memory_sites(m; spaces = :shared))` is an empty frame
with the right names).
[`kernel_times`](@ref) returns a `KernelTimes`, also a Tables.jl row table with a fixed row type (its `rows`).
Its `diagnostics_dict` writes, under the stem `times_` (so that it can share a prefix with a `LaunchTimer`'s
dict), the block's figures `times_wall_s`, `times_busy_s`, `times_kernel_s`, `times_overlap_s`,
`times_outside_s` and `times_launches` (the four time figures absent when the launches were not recorded),
the recording's `times_status`, `times_reason` (absent when recorded) and `times_detail`, and one vector
per scalar row field in row order: `times_kernel_entry`, `times_kernel_name`,
`times_kernel_signature`, `times_kernel_device`, `times_kernel_matched`, `times_kernel_launches`,
`times_kernel_total_s`, `times_kernel_median_s`, `times_kernel_min_s`, `times_kernel_max_s`,
and `times_kernel_share`. The rows' block sizes are not written (a value per row would be a vector of
vectors); they are in the table.

Schema 2 (package 0.3) replaces the AMD-only counter keys with `raw_` and `derived_`
summary keys. Other result layouts are unchanged. See [counter migration](hw_counters.md).

## Related packages

- [GPUInspector.jl](https://github.com/pc2/GPUInspector.jl) — NVIDIA-only inspection and micro-benchmarks
  (peak FLOPS, memory bandwidth, host-device / peer-to-peer transfers, stress tests). GPUDiagnostics is
  vendor-neutral through the KernelAbstractions backend, and adds the compile-time / static-code side
  (resource report, instruction mix, cross-compilation) plus the rocprofv3 / Nsight Compute collectors.
- [NVTX.jl](https://github.com/JuliaGPU/NVTX.jl) — range and mark annotations for Nsight Systems
  timelines. Complementary: NVTX labels host regions for a profiler GUI, `LaunchTimer` measures
  individual kernels with device events at run time, without a profiler attached.
- [LIKWID.jl](https://github.com/JuliaPerf/LIKWID.jl) — hardware performance counters through
  LIKWID, primarily for the CPU; LIKWID also has NVIDIA (`nvmon`) and ROCm (`rocmon`) counter
  backends. GPUDiagnostics reaches the GPU counters through the vendor tools instead (NVML GPM
  counters in-process on NVIDIA, rocprofv3 / Nsight Compute for per-dispatch collections).
- [CUDA.jl's `@profile`](https://cuda.juliagpu.org/stable/development/profiling/) and
  [AMDGPU.jl's `@roc` profiling](https://amdgpu.juliagpu.org/stable/profiling/) — the vendor packages'
  own integrated profilers, for per-kernel timelines of a single session.
