---
name: gpudiagnostics
description: Use GPUDiagnostics.jl to answer "why is this KernelAbstractions kernel slow / what did the GPU do / what will it do on a GPU I don't have" — which instrument answers which question, the rules an agent gets wrong without being told (capabilities, missing vs nothing, what the classes mean, busy medians), how to store results and how to verify a change on hardware. Use when profiling or diagnosing a KA kernel on NVIDIA or AMD, reading a GPUDiagnostics manifest section, or changing GPUDiagnostics itself. Pointers into the docs, not a copy of them.
---

# GPUDiagnostics.jl — decision guide

**Read the docs as files, not URLs.** The documentation sources ship inside the installed package, so
read them verbatim instead of fetching the site (a URL fetch returns a lossy summary):

```
julia -e 'using GPUDiagnostics; println(pkgdir(GPUDiagnostics))'   # then read <pkgdir>/docs/src/<page>.md
```

Pages (`docs/src/`): `capabilities.md`, `device_timing.md`, `telemetry.md`, `peaks_probes.md`,
`resources_mix.md`, `memory_traffic.md`, `hw_counters.md`, `report.md`, `porting.md`, `caveats.md`; the docstrings are in
`src/*.jl` and the hardware suite in `test/gpu/runtests.jl`. The rendered site
(https://sebastianm-c.github.io/GPUDiagnostics.jl/dev/) is for humans. Everything dispatches on the
KernelAbstractions `Backend`; load CUDA.jl or AMDGPU.jl for the vendor methods.

## Symptom → instrument

| you see | reach for | read (`docs/src/`) |
|---|---|---|
| Many small launches; wall time ≫ kernel time | `measure_launch_overhead(backend)` for the per-launch floor; `LaunchTimer` medians vs `first_launch_s` | `peaks_probes.md`, `device_timing.md` |
| Kernel slower than its FLOP count predicts | `fp64_issue_floor(mix; n_slots, peak_fp64_flops = measure_peak_flops(backend), kernel_time_s)` — the fraction of the launch the FP64 pipe must be issuing; then GPM `fp64_util` from the sampler on NVIDIA | `resources_mix.md`, `telemetry.md` |
| Adding work stops scaling | `kernel_resources` (theoretical occupancy) against sampler `sm_occupancy_busy_mean` (achieved); `power_capped_fraction` and `sm_clock_MHz_busy_median` — a power-bound kernel gains per cycle, not per second; on MI300 `power_violation_fraction` vs `thermal_violation_fraction` (the SMU's own residencies) says which limiter held it, and `xcd_clock_min/max_MHz` whether the dies agree | `resources_mix.md`, `telemetry.md` |
| Results differ bitwise across vendors or compile options | `kernel_ir_mix` `fp64_contract` vs the native `fp64_fma` count: backend FMA contraction | `resources_mix.md`, `caveats.md` |
| "Will it fit / how will it run on the MI300X / H100 I have not rented" | `kernel_instruction_mix(backend, ck; target = "gfx942")` / `"sm_90"` cross-compiles the same kernel from any device of the vendor | `resources_mix.md` |
| Run was slow on a rented box, GPU numbers look fine | `host_snapshot(backend)`: Julia threads vs the cgroup CPU quota, BLAS threads, driver / runtime versions; `warnings` is data | `peaks_probes.md` |
| Need per-dispatch hardware counters on AMD or NVIDIA | `hw_counter_command` wraps the process, `hw_counters` parses, `hw_counter_derived` returns per-dispatch columns; `hw_counter_summary` reduces them. Check architecture and measurement denominators. | `hw_counters.md` |
| "Which kernels of the step hold the time and what limits each" (NVIDIA) | `hw_counter_command(...; section_set = :detailed, profile_from_start = false)` (or `set = :limiter`) with `hw_counter_window(backend) do … end` around steady-state steps; `hw_counter_by_kernel(csv)` → share, throughputs, top stalls, `limiter` per kernel | `hw_counters.md` |
| A kernel touches local memory / scratch: spills or private arrays, and which lines | `kernel_instruction_mix(backend, ck)`: `.memory` / `.hot_loop.memory` (`local_*` with its tagged `spill_*` subset), `memory_sites(m; hot_loop = true)` per Julia line; `m.ir.allocas` says which array is in memory and why (`:dynamic_index`, `:escapes`). Static: code, not execution; cross-compiles too | `memory_traffic.md` |
| Which lines generate the memory traffic of a memory-bound kernel, measured (NVIDIA) | `hw_counter_command(...; set = :traffic, profile_from_start = false)` around a window, `hw_counter_source_command` to export, `hw_counter_instructions` to read, `memory_traffic(mix, ics)` to join with the listing; `memory_sites(t; spaces = (:local, :global))` ranks lines by sectors requested (`by`). Executed shares, generic accesses resolved to where they went | `memory_traffic.md` |
| What L1, L2 and DRAM did with that traffic, per kernel (NVIDIA) | `set = (:traffic, :caches)` in the same run, `cache_traffic(h; traffic = t)` with `h` from `hw_counter_kernels(dir; provenance = hw_counter_provenance(collector; opts...))` (the keywords the command was built with): requested sectors and L1 hits per class, sectors L2 received from L1 per direction, DRAM bytes, and `checks` (the model expects loads and stores ≤ 0, atomics 0; a value outside is inconsistent with the model and does not say why: other launches or passes, other traffic on the device; the load check is `missing` when the kernel ran texture or surface loads). Launches are tied by name and order, checked by executed instructions when the raw page has them (`c.tie`, `c.notes`). No L2 hit rate or miss column on purpose. Kernel replay with `:none` and several passes is not one cache state (one pass is); `:all` is the kernel alone, application replay with `:none` the kernel in its step | `memory_traffic.md` |
| Which kernels of code I do not instrument hold the device time, without a profiler (NVIDIA) | `kernel_times(f, b)` (or `kernel_times(compiled_kernels(f, b; launches = true))`): per kernel launches, total / median device time, share of wall, block sizes; `busy_s`, `overlap_s`, `outside_s` for the block | `device_timing.md` |
| Need the results in a manifest / table | `diagnostics_dict(x; prefix)` per result; `GPUTelemetry` is a Tables.jl table | `report.md` |

## Rules an agent gets wrong without being told

- **Check before calling.** `supports(backend, :telemetry)` / `capabilities(backend)`; an undeclared
  feature throws `BackendUnsupported` (its message names the package to load). Do not `try`/`catch`
  around every call — branch on the capability.
- **`missing` ≠ `nothing`.** `missing` = the vendor cannot report it (HIP const size, SASS register
  count, occupancy without a calculator); `nothing` = does not exist / not asked for (a kernel with no
  loop → `hot_loop === nothing`, `ir = false`). Never turn either into `-1` or `NaN` in stored data:
  `diagnostics_dict` omits `missing` keys, and every dict carries `gpudiagnostics_schema`.
- **An occupancy is for one block size: check which.** `kernel_resources(b, ck).block_size_source` is
  `:given`, `:static`, `:predicted` (for the `ndrange` you passed, CUDA and AMD), `:launched` (recorded launches, CUDA;
  `launched_block_sizes` lists every size), `:suggested` (the runtime's suggestion: NOT a launch, and a
  dynamic KA kernel over a multi-dimensional or small range, or with `prefer_blocks`, gets another size)
  or `:assumed` (256). Quote an occupancy with its source; for a dynamic kernel pass `ndrange` or record launches.
  Every source assumes no dynamic shared memory at launch.
- **A recorded duration is the kernel's start-to-end window on the device, in that run.** Shares in
  `kernel_times` can sum past 1 when kernels overlap (`overlap_s` says how much); under concurrency a duration
  includes sharing the device; clocks change between and within runs (read the sampler's clocks first).
- **Recording launches is opt-in, all or nothing, and process-wide.** `compiled_kernels(f, b; launches = true)`
  (CUDA) fills `ck.launches`; check `ck.recording.status` first: `:not_recorded` (with `reason`) means NO
  launches, never a partial list. Other tasks' launches during `f` are in it. It steps aside under Nsight
  Compute and inside `CUDA.@profile`; inside `f`, `CUDA.code_sass` / `@device_code_sass` / `CUDA.@metrics` /
  `CUDA.@sample` throw, and `CUDA.@profile` is not supported: on the same task it takes the recording's buffer
  (`:buffers_unreturned`, 4 MiB left allocated each time), on another task it waits until the recording ends (never
  make `f` wait for such a task: it deadlocks). `:teardown_failed` stops all
  later recordings in the process. It synchronizes the block's contexts before returning. For code with no
  kernel of its own (library calls) use `kernel_times(f, b)`: `compiled_kernels` then returns no entry, and a
  recording that did not happen comes back as a table with no rows and `t.status` / `t.reason`. Under
  Nsight Compute take the block size from the collection: `kernel_resources(b, ck; block_size =
  Int(hc.dispatches[i].resources["workgroup_size"]))`.
- **Static counts are code, not execution.** `kernel_instruction_mix(...).total` includes cold
  exception paths; `.hot_loop.counts` is the per-iteration floor, nested loops counted once.
- **`atomic_fallback` is not spill traffic.** It is the private/shared address-space path LLVM emits
  for an atomic on a generic pointer; an address-space-1 pointer removes it.
- **Local memory is not the same as spills.** `local_mem_bytes` / `scratch_bytes` from `kernel_resources` covers spills
  AND private arrays / call-ABI stack. ptxas's `spill_store_bytes` vs `stack_frame_bytes` (NVIDIA)
  and `mix.memory.spill_*` vs `local_*` (both vendors; spills are the compiler-tagged subset) tell
  them apart.
  ptxas's `spill_*_bytes` are the entry function's; `callee_spill_*_bytes` and
  `exception_helper_spill_*_bytes` cover the functions that were not inlined, and the three add up to
  the mix's tagged bytes for the same compilation. Zero `spill_*` with non-zero ptxas spill bytes
  suggests the listing has no tags (the two come from separate compilations). When an alloca `escapes` to a device
  function, that function reads it through `generic_*` accesses on NVIDIA, which the `local_*` counts leave out
  (`spaces = (:local, :generic)` lists them, without saying which go to that array); in the one gfx950 listing
  checked the callee reads with a `scratch_load`, which is in `local_load`;
  `functions = !is_exception_helper` drops the exception path's code. A static share is not an executed share.
- **The measured join checks the code, not the name.** `memory_traffic(mix, ics)` refuses a profile whose
  instructions differ from the listing (predicate and opcode at every offset, operands on memory
  instructions: another specialization, target or package version) and says why; pass the whole collection
  (one entry per launch, the default of `hw_counter_instructions`) and it joins each launch of the matching
  kernel and sums them (an entry that already sums several launches, from `combine = true`, is refused). Counts are per warp (`executed`) or per
  predicated-on thread (`thread_executed`, `bytes`); an instruction whose predicate no thread took in a
  launch is in no class there (`accessed`). Sectors are what the accesses address, not what reached L2 or
  DRAM: they rank demand, and `:limiter` (throughputs) says whether it limits. `:l2` is not a read hit rate: it
  divides hits by all L2 sector lookups (NVIDIA's definition), and in measured runs write lookups were reported as
  hits (a stream whose every read missed: 50.67 % on an H100 NVL, 62.06 % on an A100) and the value exceeded 100 %,
  unexplained (`hw_counters.md`, item 9); use the cache view (`:caches`, `cache_traffic`) for what L2 and DRAM did. A sample is
  where the program counter was, with no stall reason, and the line table of a function that was not
  inlined can be wrong: trust `function_name` there. Durations of this collection are the profiler's
  measurement under replay, not a benchmark.
- **`compute_util` is per-vendor.** NVML = fraction of time any kernel was resident; amdgpu = closer to
  SM busy. Compare within a vendor only. `thread_fill_occupancy` is a static upper bound.
- **Read busy medians.** `<col>_busy_mean` / `_busy_median` (rows with `compute_util ≥ 0.5`), not window
  means; the sampler child needs a few seconds to start on NVIDIA (`first_sample_s`), so a window
  shorter than that has no samples. Separate the JIT launch: `launch_times(timer; skip_first = true)`.
- **Device order and count.** CUDA numbers devices fastest-first (not by PCI slot); AMDGPU.jl on an APU
  host exposes the integrated GPU as a device. Check `gpu_name(backend)` after `gpu_device!`.
- **Counters carry the profiler's units.** AMD `SQ_INSTS_*` are per-wave (× `wave_size` / slots); `*_sum` unit
  counters are event counts (never × wave); SQ wave-cycle counters are quad-cycles on CDNA, plain cycles on RDNA; the dispatch's cycles are
  `GRBM_GUI_ACTIVE / n_xcd` (14 GHz means the die sum was not divided). NVIDIA `smsp__*thread*` metrics are
  per-thread. Read `COUNTER_SETS[vendor][set].notes` before interpreting. On a power-capped part compare
  runs of the same work in cycles, not seconds; ncu durations are replays, not timings (with
  `clock_control = :base`, base-clock replays: compare shares, not seconds). NVIDIA stall reasons
  are cycles per issued instruction; `selected` / `not_selected` are not stalls. The `limiter`
  label is a rule of thumb whose `reason` quotes its inputs.
- **Peak probe.** `peak_flops_probe(backend, T)` sweeps chains × launch size and returns a `PeakProbe`
  (rate + winning geometry + sweep; `measure_peak_flops` is the rate alone), the FMA-chain rate at the
  clocks the device holds, never a matrix-unit peak (`measure_gemm_flops` is that, an upper reference);
  `Float64` requires the `:fp64` capability. Record the sampler's clock next to it on power-managed parts.
  A probe run under a counter collector carries `under_profiler` (`peak_probe_under_profiler` in the
  dict): it is not a peak; drop it.

## Storing results (manifest convention)

`merge!(section, diagnostics_dict(kernel_resources(b, ck); prefix = "kernel_"),
diagnostics_dict(mix; prefix = "kernel_mix_"), diagnostics_dict(mix.ir; prefix = "kernel_ir_"),
diagnostics_dict(timer; prefix = "kernel_"), diagnostics_dict(telem; prefix = "sampler_"),
diagnostics_dict(host_snapshot(b)))`. Keys are additive and never renamed; the IR counts are a
separate dict from the mix on purpose. Print any result for a human: `show(stdout, MIME"text/plain"(), x)`.

## Changing GPUDiagnostics itself

1. Unit suite without a GPU: `julia --project -e 'using Pkg; Pkg.test()'` (Aqua included — a duplicated
   struct or method overwrite fails precompile there, not in the REPL).
2. Hardware suite, one vendor per process, `Pkg.resolve()` first (the env dev-tracks the package):
   `GPUDIAGNOSTICS_GPU=cuda|rocm julia --project=test/gpu -e 'using Pkg; Pkg.resolve(); Pkg.instantiate(); include("test/gpu/runtests.jl")'`.
   With two visible devices the multi-device section runs.
3. A new capability = a `supports` method per extension + a conformance-suite branch (declared: shapes;
   undeclared: `BackendUnsupported`). A new hook = a `backend_*` name with a docstring on the porting
   page; private helpers keep the underscore and must not be `@ref`'d.
4. A value the vendor may not report is `missing` at the API boundary; `NaN` only inside the telemetry
   matrix; `nothing` only for "does not exist".
5. No hostnames or other infrastructure details in commits, PRs or issues; hardware model names are fine.
