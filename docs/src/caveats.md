# Caveats

Things that have already cost time, collected so they are read rather than remembered.

## Static counts are code, not execution

`kernel_instruction_mix` counts every instruction of the binary once, cold exception paths
included (bounds checks, `DomainError` helpers dominate a Julia kernel's code size and never
execute). The dynamic figure it stands in for is the hot loop's count: read `hot_loop` for the
per-iteration floor and `total` for code size. Nested loops are counted once inside their parent,
so an inner Newton loop of `n` iterations adds `(n − 1)` × its own count per slot on top.

## The instruction-mix `atomic_fallback` class

An atomic on a generic (flat) pointer makes LLVM emit private- and shared-address fallback paths
(`scratch_load/store`, `ds_*`) that a device-memory atomic never executes. They are counted as
`atomic_fallback`, not as memory traffic — read them as "these atomics take a generic pointer",
not as spills. An address-space-1 pointer removes the paths.

## IR mix versus machine mix

`kernel_ir_mix` counts the optimized LLVM IR *before* the backend: an IR `fma` count of 0 against
hundreds of `v_fma_f64` / DFMA is the backend's FMA contraction (Julia lowers `muladd` to a
`contract`-flagged `fmul`/`fadd` pair, counted as `fp64_contract`); IR `div` / `sqrt` against the
machine's reciprocal seeds + FMA sequences is its expansion. A backend that offers only the IR mix
therefore reports the arithmetic as written, not as issued.

## `fp64_util` is normalised to full-rate issue slots

The GPM `fp64_util` column is the fraction of the SM's full-rate FP64 issue slots: a saturated
FP64 FMA chain reads ≈ 0.9 on an H100 but only ≈ 1.5 % on a 1/64-rate consumer board. The same
holds on every part with a reduced FP64 path, datacenter ones included: an RTX PRO 6000
Blackwell (CC 12.0, driver 580) read 0.012 with an FP64 kernel at 84 % of the measured FP64
peak, and a B300 (CC 10.3) about 0.012 with ncu's FP64 pipe fraction at 0.89. Read it as
"FP64 issue relative to a full-rate part"; the pipe's own fraction of its peak is
`nvidia_fp64_pipe_peak_fraction` from the ncu `:fp64` preset.

## `compute_util` means different things per vendor

NVML's utilization is the fraction of the sample period during which *any* kernel was resident,
not SM busy; the amdgpu driver's `gpu_busy_percent` is closer to SM busy. Do not average
`compute_util` across vendors; compare within one.

## `thread_fill_occupancy` is an upper bound

It is the static ratio of a launch's threads to the device's resident-thread capacity. A memory-
or power-bound kernel does not get faster by filling more of it (an MI300X split-mode experiment
fit two groups at 90 % fill and gained 1.16×, power-pinned at TDP throughout). Hold it against the
sampler's achieved occupancy and clocks.

## `shared_mem_bytes` is what the compiler reserved

LLVM's AMDGPU backend promotes private arrays it cannot keep in registers to LDS, sized for the
kernel's maximum block size. `kernel_resources` reports that reservation — not what the source
declared — because the reservation is what caps resident blocks per CU.

## Local memory is more than register spills

On NVIDIA, a device function that was not inlined takes and returns aggregates through local
memory, and a private array indexed at run time lives there too. Every figure named after local
memory counts all of it: the driver's `local_mem_bytes`, Nsight Compute's local-memory tables and
its local load and store counters (`sass__inst_executed_local_*`,
`smsp__sass_inst_executed_op_local_*`, which include the generic `LD` / `ST` that go to local
memory). Reading any of them as spilling overstates the spills.

Three things do separate them: `ptxas --verbose` (`stack_frame_bytes` against
`spill_store_bytes` in `kernel_resources` for the kernel's entry function, `callee_spill_*_bytes`
for the functions that were not inlined), the allocator's
tags in the listing (`memory.spill_*` in `kernel_instruction_mix`, every function), and Nsight
Compute's `sass__inst_executed_register_spilling`. On sm_90 with Nsight Compute 2026.1.0 that
counter equalled the executed count on the tagged instructions in every kernel checked, and
read 0 for a kernel whose only local traffic was an aggregate passed to a function that was not
inlined. `CUDABackend(always_inline = true)` removes the out-of-line functions altogether (a
2.48× win on one production kernel).

## The AMD ISA dump regenerates with default compile options

`kernel_resources`' AMD ISA figures come from a `code_native` of the kernel's job with default
options; a non-default production option is not reflected there.

## Telemetry means over a window that includes JIT and idle are not the kernel's numbers

Read the `_busy_mean` / `_busy_median` statistics (rows with `compute_util ≥ 0.5`), and separate
the warm phase with `first_launch_s` / `launch_times(timer; skip_first = true)`. The sampler child
takes a few seconds to start on NVIDIA (it loads CUDA.jl for NVML); `first_sample_s` records it and
a window shorter than that has no samples.

## The launch probe's device time includes the event pair

`measure_launch_overhead`'s `device_s` brackets a one-instruction kernel with two device events,
whose own cost is a few microseconds — it is an upper bound and may exceed the host round trip.

## The peak probe is a geometry sweep, and a power-managed card reports a lower peak

With one fixed geometry (8 chains over 2^20 threads) the FMA-chain probe read ≈ 91 % of the vector
FP64 spec on an H100 but ≈ 54 % on an A100 at full boost clock. `peak_flops_probe` therefore sweeps
chains × launch size and records the winner (see [measured peak](peaks_probes.md)); read
`sweep_flops` when a card still comes out low. Treat the number as "attainable by scalar code at
the clocks the device holds", and cross-check with the sampler's clock columns: an MI300X under a
sustained FP64 load drops well below its rated clock, and its measured peak is the power-limited
one, which is the right denominator for a kernel that runs under the same cap.

## `test/gpu` needs `Pkg.resolve()` first

The `test/gpu` environment dev-tracks the package; a manifest resolved before a dependency was
added to `Project.toml` is not refreshed by `instantiate` alone.
