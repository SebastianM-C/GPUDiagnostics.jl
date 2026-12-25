# Resource report and instruction mix

```julia
cks = compiled_kernels(backend; pattern = r"_my_driver!") do   # kernels this block compiled or launched
    my_driver!(state)
end
r = kernel_resources(backend, only(cks))                    # r.block_size_source says which block size (below)
r.registers, r.local_mem_bytes, r.shared_mem_bytes           # per-thread regs, spill/stack bytes, LDS/block (missing if unreported)
r.occupancy.active_blocks_per_sm, r.occupancy.fraction       # the runtime's occupancy calculator (missing without one)
r.isa                                                        # AMD: sgpr/vgpr/spill counts, compiler occupancy
r                                                            # prints as a small table
```

Both vendor compilers report every kernel lookup to GPUCompiler's compile hook (the one the
`@device_code_*` macros use), so recording a block reaches kernels that are closures inside driver
functions (an AcceleratedKernels `foreachindex` body, say) without wrapping, recompiling or modifying
them. A kernel compiled before the block is recorded as long as the block launches it again through a
lookup (`@cuda`, `@roc`, a KernelAbstractions launch); a kernel object built before the block with
`launch = false` and only called inside it is not. While the block runs, the runtime bypasses its fast
kernel cache, so time the workload outside it. Recordings do not nest: an inner `compiled_kernels` or
`@device_code_*` replaces the outer hook while it runs. On Julia ≥ 1.12 the closure type carries the
enclosing function's name, which is what `pattern` matches. `shared_mem_bytes` is what the kernel
descriptor *reserves* — LLVM's AMDGPU backend promotes private arrays it cannot keep in registers
to LDS, sized for the kernel's maximum block size, and that reservation, not the source, is what
caps the resident blocks per CU. On NVIDIA the report also re-runs CUDA.jl's bundled `ptxas --verbose` on the
regenerated module PTX, which separates the call-ABI stack frame from true register spills and lists the device
functions assembled out of line (what `CUDABackend(always_inline = true)` removes). The report launches nothing
beyond what the recorded block does; the ISA dumps cost a few seconds of compiler time.

`local_mem_bytes` covers spills and private arrays together; [Memory traffic by cause](memory_traffic.md)
splits them by instruction, source line and array.

## Which block size the occupancy is for

Occupancy depends on the block size, and a KernelAbstractions kernel with a dynamic workgroup size
does not have one: the backend chooses it at each launch, from the kernel, the `ndrange` of the launch
and the backend's `prefer_blocks`. Every report says where its size came from, in `r.block_size_source`
(printed next to the size, written by `diagnostics_dict` as `block_size_source`). Without a `block_size`
keyword the first of these that exists is used ([`BLOCK_SIZE_SOURCES`](@ref)):

| source | the block size | when |
|---|---|---|
| `:given` | the `block_size` keyword | always, when passed |
| `:static` | the static workgroup size (`@kernel` launched as `k(backend, 256)`) | KA kernels with one |
| `:predicted` | what a launch over the `ndrange` keyword gets | CUDA and AMD, a dynamic KA kernel, `ndrange` passed |
| `:launched` | the size of most of the kernel's recorded launches (ties: the larger) | launches recorded (CUDA) |
| `:suggested` | the runtime's suggestion: `launch_configuration(fun).threads` on CUDA, `min(HIP.launch_configuration(fun).groupsize, HIP.max_threads_per_block(fun))` on AMD | CUDA and AMD |
| `:assumed` | 256 | otherwise |

```julia
r = kernel_resources(backend, ck; ndrange = (100, 100, 100))   # :predicted: the launch of ck over that ndrange
r = kernel_resources(backend, ck)                              # :launched when ck holds launches, else :suggested
r.launched_block_sizes                                         # threads per block => launches, e.g. [768 => 12, 1024 => 3]
```

Every source describes a launch that requests no dynamic shared memory: the occupancy is computed
without it, also for `:launched` (the records' dynamic shared memory is not read). A kernel that
requests some at launch can have a lower occupancy than the report says: fewer blocks fit when shared
memory, rather than registers or threads, is what limits them.

`:suggested` is not a launch. CUDA.jl's KernelAbstractions backend starts from that size, then bounds it by
the number of items and spreads it over the dimensions of the `ndrange` (per-dimension limits 1024 × 1024
× 64). With `prefer_blocks = true` it divides the items by the number of blocks the occupancy API asks for,
rounding the threads per block up, which aims at that many blocks but can give fewer: 200 items for 132
blocks give 2 threads per block and 100 blocks. A launch over a one-dimensional range of at least as many
items as the suggestion, with `prefer_blocks = false`, gets the suggested size; other ranges get other
sizes. The hardware suite launches two kernels (a light one, and one with 64 live accumulators) over 19
shapes (1 to 4 dimensions, 1 to 10⁷ items), with `prefer_blocks` off and on. In the runs for this change
(the suite's info line, not asserted; the logs are not in the repository), the launched size differed
from the suggestion in 52 of these 76 cases on an A100 PCIe and on an H100 NVL, and in 46 on an RTX 4080
SUPER (CUDA.jl 6.5.1, KernelAbstractions 0.10.9).

`ndrange` makes the size exact for one launch you know: the launch of a dynamic kernel over that `ndrange`
that passes no `workgroupsize`, the one the backend tunes. It calls the functions a KernelAbstractions
launch calls: KernelAbstractions' iteration space, launch mode and launch geometry, with the backend's
tuning, the function its `KernelInterface.launch_configuration` evaluates (CUDA.jl's
`CUDAKernels.launch_threads` with the `prefer_blocks` of the backend you pass; AMDGPU.jl's
`ROCKernels.launch_threads`). When the entry also holds recorded launches, the prediction is used: you
asked for that launch. An `ndrange` that would launch another specialization of the kernel (another
number of dimensions, or a linear instead of an N-dimensional launch), or that KernelAbstractions refuses
(a kernel built with a static `ndrange`), throws an `ArgumentError`, and so does an invalid one (not
integers, an empty dimension, a dimension that does not fit an `Int`), also next to `block_size`.

The prediction replays non-exported functions of KernelAbstractions' launch path and of the vendor
package's tuning, so it is made only with the exact released versions it was checked against:
KernelAbstractions 0.10.7, 0.10.8 and 0.10.9, with CUDA.jl 6.5.1 or 6.6.0, or AMDGPU.jl 2.12.0 or 2.13.1 (no
prerelease and no other patch release; `GPUDiagnostics._prediction_checked`, which each vendor extension
calls with its package's version). What ran: 0.10.9 with CUDA.jl 6.5.1, where the hardware suite
asserts the prediction equal to the recorded launch for the 76 cases above; 0.10.9 with CUDA.jl 6.6.0 on an RTX A4000, with the same assertions; 0.10.9 with AMDGPU.jl 2.13.1
on an MI350X, where the ROCm section of the suite asserts it equal to the launched workgroup for eight
shapes; 0.10.7 with AMDGPU.jl 2.12.0 on the same card model, where the investigation below (a script, not
this code) matched the same rule. 0.10.8 has the same launch files and was not run, nor was CUDA.jl 6.6.0 with 0.10.7 or 0.10.8: its launch-size code is that of 6.5.1. With another version, or on a backend without a prediction, the
`ndrange` is not used: the report falls back to the next source and a warning says so (a number that is
silently wrong would be worse than none). The hardware suites run their sweeps with the version check
bypassed, and fail on a version outside the sets with a message to add it once the sweep passes. The
vendor package's version became part of the check after the MI350X run described below; the ROCm
section's version check changed with it and has not run on an AMD card since.

On AMD the suggestion and the prediction come from an investigation on one card, outside the
repository: an AMD Instinct MI350X (gfx950) with AMDGPU.jl 2.12.0, ROCm_Runtime 10.1.1,
KernelAbstractions 0.10.7 and KernelInterface 0.4.6. There HIP suggested 1024 for each of the six
kernels tried, including one with a static workgroup of 128, whose maximum threads per block is 128
(hence the cap). The workgroup size each launch read with `@groupsize()` matched AMDGPU.jl's
`launch_threads` spread over the dimensions by KernelInterface's `threads_to_workgroupsize` for all
twelve dynamic shapes tried: 100 → 100, 2²⁰ → 1024, 100 × 100 → 100 × 10, 3 × 2000 → 3 × 341, 64³ →
64 × 16 × 1, 230 × 4 × 7 → 230 × 4 × 1, 200³ → 200 × 5 × 1, among others. Occupancy there depends on the
size: for a plain kernel 1.0 at 256 and 1024 threads, 0.9375 at 384 and 920, 0.75 at 768; for a
register-heavy one at most 0.5, and 0.375 at 384. This package's AMD suggestion and prediction were
written from those measurements. The ROCm section of the hardware suite checks both: the suggestion for
a dynamic and a static-128 kernel, and the prediction against the workgroup size each launch reads for
eight shapes. It passed on an MI350X with AMDGPU.jl 2.13.1, ROCm_Runtime 10.2.1, KernelAbstractions
0.10.9 and KernelInterface 0.4.7 (a newer stack than the investigation's; the run's output is not in the
repository). Other AMD architectures were not run. Launches are not recorded on AMD.

## Recording the launches (CUDA)

```julia
cks = compiled_kernels(backend; launches = true) do
    my_driver!(state)
end
ck.launches                       # Vector{KernelLaunch}: block, grid, start_s, duration_s, stream, device
ck.recording.status               # :recorded, or :not_recorded with ck.recording.reason / .detail
ck.recording.unmatched            # launches of functions no entry holds (cuBLAS, cuRAND): name => launch
kernel_resources(backend, ck)     # :launched, at the size of most launches; launched_block_sizes lists all
kernel_times(cks)                 # device time per kernel, see "Device API and kernel timing"
kernel_times(backend) do          # the same table straight from a block, also one that looks up no kernel
    my_driver!(state)
end
```

`launches = true` turns on CUPTI's activity tracing for kernels, through its legacy (process-wide)
API, plus a callback on the driver's launch functions (`cuLaunchKernel`, `cuLaunchKernelEx`,
`cuLaunchCooperativeKernel` and their per-thread-stream variants), for the extent of `f`. The callback
gives the function handle of each launch; its correlation id joins the kernel record to that handle,
and so to the recorded kernel. Kernel names alone are not enough: the same `@kernel` launched through
`CUDABackend()` and `CUDABackend(always_inline = true)`, two functions given the same `@cuda name`, or a
method redefined inside the block give distinct functions with one name. As a check that the records
and the callbacks were read sanely, a record joined to a recorded kernel must carry the runtime's name
of that kernel's function (`cuFuncGetName`). Names are not unique, so the check does not prove which
function ran; the correlation id does. A record joined to a function no entry holds (a vendor library's,
or a kernel object built before the block with `@cuda launch = false` and called inside it) is listed in
`unmatched` under the name in its record, whatever that name is; the driver is not asked to name a
handle after `f`, when it may no longer be loaded. The join relies on CUPTI giving a kernel record the
correlation id of its launch call with only the kernel activity enabled: the hardware suite checks it
on the stack named here (CUDA.jl 6.5.1 with the CUDA 13.4 runtime and its CUPTI 2026.3.1, on the three
cards of this page) and on an RTX A4000 with CUDA.jl 6.6.0 (CUDA 13.5, CUPTI 2026.4.1), and the name check guards it.

The recording is process-wide. Launches that other tasks make while `f` runs are in it, attributed to
the recorded kernel they launched when `f` looked that kernel up, otherwise listed in `unmatched`; the
block's wall and busy time are the process's during `f`. Its window opens when the recording has
started and closes when `f` returns or throws: a launch by another task while the recording starts, or
after `f` and before the recording has stopped, is neither counted nor in the result, and its record is
dropped by its correlation id (more than 4096 such launches make the recording `:records_unattributed`,
as their records can no longer all be told apart). Closing the window before the synchronization means
that every context a counted launch used is waited for. A kernel launched before the block is not in it,
even when it runs into the block. `launches` counts the launch callbacks in the window; a launch call
that fails inside `f` (and that `f` catches) is counted and has no record, which makes the recording
`:records_missing`. Launches through an API the callback does not follow are not followed: a CUDA graph
(`cuGraphLaunch`) launches its kernels without a launch callback, so a record of a recorded kernel
launched that way makes the recording `:records_unattributed`, a record of another function is listed
in `unmatched` (with the records, not in `launches`), and the contexts that only
such launches used are not waited for (a kernel still running there when the block ends makes it
`:timestamps_missing` or `:timestamps_invalid`). Graph launches were not tried.

When `f` returns, the recording synchronizes every context the block launched in that CUDA.jl still
holds (the active primary contexts and the current one; a record flushed before its kernel ended has no
timestamps), all of them even when one throws; the first error then propagates. `compiled_kernels`
therefore returns only once those kernels have finished, and an asynchronous kernel error surfaces
there. A context the block destroyed (or one CUDA.jl does not hold) is not waited for, its handle is
not passed to the driver again, and the detail says so; a kernel compiled for it then has no name, so
its records fail the name check. It waits for at most 64 contexts; a block that launched in more is
`:too_many_contexts`. When `f` throws, its kernels are waited for before the recording stops and the
exception propagates unchanged; whatever fails in the recorder after that, the recording is stopped,
CUDA.jl's lock released and the slot released or closed as below. The recording is all or nothing: a
dropped record, a buffer that did not come back, a launch without a record, a record of a recorded
kernel without a launch callback, a failed name check, two records or two callbacks of one correlation
id, or a record whose interval is not inside the block (`0 ≤ start ≤ end`, ending before the
synchronization after `f` ended) makes it `:not_recorded` ([`LAUNCH_NOT_RECORDED_REASONS`](@ref)), with
a warning, and every entry's `launches` is `nothing`. So is a record CUDA.jl's reader rejects, a
completed buffer the recording did not hand out (which is not read), and a failure of the recorder
after `f` (`:recorder_failed`, with `f`'s result kept).

Recording is off by default ([`LAUNCHES_DEFAULT`](@ref)), for two things nothing can detect beforehand.
Code inside the block that subscribes to CUPTI itself (`CUDA.code_sass`, `CUDA.@device_code_sass`)
throws `CUPTIError` code 39 (`CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED`) in the caller's code. And
another client of CUPTI's legacy activity API in the process (one that is not CUDA.jl's, and that did
not subscribe to callbacks) is disrupted: the recording replaces its buffer callbacks, takes the records
CUPTI still held for it (the flush at the start), disables the kernel activity kind when it stops, and
leaves this package's callbacks registered, so that client can lose collection also after the call
returned. What can be detected makes the recording step aside before `f` runs: an attached profiler
([`profiler_attached`](@ref); Nsight Compute holds CUPTI), CUDA.jl's own tracing (inside `CUDA.@profile`,
whose records then stay intact), another recording with launches (a nested call), CUDA.jl internals the
recording reads that are missing, CUPTI refusing to start, or anything else that throws while it starts.
`f` then runs once, unrecorded, and the entries say why; the call never throws before `f`.

The recording holds CUDA.jl's CUPTI lock (`CUPTI.activity_lock`) for its extent, and starts only if no
task holds it. The lock is reentrant, and CUDA.jl's tools take it in two ways. `CUDA.@profile` waits for
it, and inside a recorded block it is not supported. On the same task it runs, registers its own buffer
callbacks and takes the kernel records, the buffer the recording had handed out among them: that
recording ends `:buffers_unreturned`, and with CUDA.jl 6.5 the buffer stays allocated (4 MiB each time this happens, so
repeating it adds up), as the recorder cannot tell it from a buffer CUPTI still holds; CUDA.jl 6.6 takes the
buffer over and frees it. The other way round, a buffer that a `CUDA.@profile` left with CUPTI and the next
recording flushes out is not freed with CUDA.jl 6.6 (8 MiB each time). On another task
it waits until the recording ends, so an `f` that waits for such a task never finishes, whatever code
`f` calls. The hardware suite checks both, and that the
recording after each, and a `CUDA.@profile` after them, get their own records. `CUDA.@metrics` and
`CUDA.@sample` refuse a held lock, so inside `f` they throw in the caller's code (checked by the hardware
suite where the process may read the performance counters).

CUPTI has no call to remove buffer callbacks: every recording that registered its own (also one CUPTI
then refused) leaves them registered. Without a recording they hand out no buffer, so a later client of
the activity API that enables records without registering callbacks of its own gets none: CUPTI drops
them. CUDA.jl registers its own each time it traces (`CUDA.@profile`). A recording starts with a flush
before it hands out any buffer: a buffer CUPTI still holds for another client comes back to the
recording, which neither reads nor frees it, so that client also loses what CUPTI still held for it. In
the hardware suite this happened after a `CUDA.@profile` inside a recorded block followed by one on
another task, not after the latter alone. In a cut-down run on one card, CUDA.jl's callback had handed
that buffer out for driver API records of the main thread while the second profile ran, and that
profile's flush did not take it back. The recording's `detail` notes such buffers. At its stop the
recording waits until no callback of its own is running (at most a second). If a step of stopping the
tracing fails (disable, unsubscribe, flush, that wait) or freeing the buffers throws, CUPTI may still
hold the recording's buffers: they are left allocated, the recording is `:teardown_failed`, and every
later recording in the process steps aside with the same reason and the original error. A buffer CUPTI
did not hand back is never freed either.

Inside a recorded block the package's own functions work and the recording completes:
`kernel_instruction_mix` (which compiles and runs `nvdisasm`), `kernel_resources`, `hw_counter_window`,
`LaunchTimer` and `with_gpu_sampler` (the hardware suite runs each there).

Cost, from one run of a script outside the repository on an RTX 4080 SUPER with Julia 1.13.4, CUDA.jl
6.5.1 and CUPTI 2026.3.1 (medians, not asserted by the suite). Each figure is the end-to-end difference
between `compiled_kernels(f, backend; launches = true)` and `launches = false` around the same `f`, so it
includes everything the recording adds: starting CUPTI (with its flush) and stopping it, the launch
callback, CUPTI writing the records, the synchronization after `f`, reading the records and the join.
The first recording in a session took 0.99 s around a single launch, 0.98 s of it Julia compilation as
`Base.cumulative_compile_time_ns` counts it; later ones add about 0.3 ms around a single launch (0.98
against 0.65 ms). A block of 300 launches of three small kernels took 42.85 against 41.91 ms (3.1 µs more
per launch, the fixed part included); a loop of 100 000 launches of a 4096-item kernel took 0.350
against 0.214 s (1.37 µs more per launch). The compile hook alone already makes that loop 0.214 s
against 0.147 s bare. All 100 000 launches were recorded, none dropped. Memory while the block runs,
as allocated: CUPTI's records, 248 bytes each (the record of the CUDA 13.4 runtime), in 4 MiB buffers
allocated as needed (100 000 records fill six, about 252 bytes per launch, and a single launch takes a
whole buffer); the callback's entries, 16 bytes each, in 1 MiB chunks of 65 536 allocated as needed
(two for 100 000 launches, about 21 bytes per launch, and a whole chunk for one); and about 210 KiB of
fixed bookkeeping per recording. Not counted: CUPTI's own memory and its device-side buffers, and the
reader's temporary objects. The result holds 80 bytes per launch (a `KernelLaunch`), plus the vectors
that hold them and the names of `unmatched`.

On the device, in measurements for this change (scripts outside the repository, see [Device API and
kernel timing](device_timing.md)), recording changed what `LaunchTimer` read by less than 1 µs per
launch, or less than the spread between repetitions, for every kernel measured but one, a memory-bound
kernel on an H100 NVL. CUPTI's concurrent-kernel records keep kernels of different streams overlapping.

### Under Nsight Compute

A process that Nsight Compute profiles holds CUPTI, so a recording there steps aside
(`:profiler_attached`). The collection has the block size of every launch it profiled, and the
resource report takes it as given. With `profile_from_start = false` Nsight Compute collects only inside
[`hw_counter_window`](@ref), so the workload opens one around the launches to profile:

```julia
# my_workload.jl
hw_counter_window(backend) do
    my_driver!(state)
end
```

```julia
cmd = hw_counter_command(backend, `julia --project my_workload.jl`; dir, name = "step", profile_from_start = false)
run(cmd)
hc = hw_counters(dir; name = "step", kernel = "my_kernel")          # one entry per profiled launch
sizes = [Int(d.resources["workgroup_size"]) for d in hc.dispatches]   # threads per block of each launch
r = kernel_resources(backend, ck; block_size = first(sizes))          # block_size_source = :given
```

The hardware suite checks that the two agree for one workload: five launches of three kernels,
recorded in a plain process and collected under Nsight Compute in another, give the same block size for
every launch, in launch order.

## Static instruction mix (native or cross-compiled)

```julia
m = kernel_instruction_mix(backend, only(cks))                 # this device's code
m.counts.fp64_fma, m.counts.fp64_add, m.counts.fp64_mul         # whole binary, every path once
m.hot_loop.counts, m.hot_loop_confidence                        # the per-slot loop: one pass, nested loops once
m942 = kernel_instruction_mix(backend, only(cks); target = "gfx942")   # the MI300X code, without an MI300X
m90 = kernel_instruction_mix(backend, only(cks); target = "sm_90")     # the H100 code, from any CUDA context
fp64_issue_floor(m; n_slots = n_work_items * n_iterations_per_item, peak_fp64_flops = measure_peak_flops(backend),
    kernel_time_s = median_launch_s)                            # FP64-pipe time floor and fraction
```

The disassembly (AMD ISA text from `code_native`; NVIDIA SASS from CUDA.jl's bundled `nvdisasm` on
the cubin) is counted by class — FP64 fma / add / mul / transcendental seeds / other / CDNA packed,
FP32, CDNA packed FP32 (`fp32_packed`: `v_pk_fma/mul/add_f32`, which the FP32 hardware counters count once), integer, scalar, memory loads / stores / atomics, constant loads, LDS, control, waits, nops,
other (`MIX_CLASSES`) — for the whole kernel and for every loop of its control-flow graph (natural loops
from dominators), the hot loop being the outermost loop with the most instructions. On AMD the
loop nest is checked against the LLVM assembly printer's own loop annotations (`:high` confidence
when they agree); SASS has none, so the CFG result stands alone (`:medium` with a single dominant
outer loop). `target = "gfx942"` / `"sm_90"` compiles the same kernel — same function, argument
types, `always_inline`, static workgroup size — for another architecture through GPUCompiler, so
the code a rented machine will run can be read before renting it (e.g. whether the CDNA3 compiler
emits `v_pk_fma_f64` at all — for the scalar FP64 kernels this was developed on it does not; or
that ptxas pads an sm_120 hot loop with NOPs where the sm_90 loop has none). Static counts count
code, not execution; against Nsight Compute on an RTX 5090 the hot-loop DFMA / DADD+DMUL counts of
an FP64 Newton-iteration kernel reproduced the measured per-slot warp-instruction counts exactly.
`fp64_issue_floor` divides a per-slot FP64 count × executed slots by the
measured FP64 lane-instruction rate (`measure_peak_flops` / 2 — an FMA is 2 FLOP): the time the
FP64 pipe alone needs per launch, assuming every FP64 instruction issues at the FMA rate.

The classifiers are ordered rule tables, `SASS_RULES` / `AMD_RULES :: Vector{Pair{Regex, Symbol}}`,
built on the mnemonic grammars (SASS: the leading operand-type letter `D`/`F`/`H`/`I`/`U`, the
`LD`/`ST`/`ATOM`/`RED` + `G`/`L`/`S`/`C` memory suffixes; AMD: the `v_`/`s_`/`ds_`/`global_` prefixes and
`_f64`/`_f32` suffixes) with a short exception list ahead of each generic rule; the last rule is a
catch-all whose hits are `other` but reported as `unclassified` / `unclassified_opcodes` / `coverage`
(1.0 on all four validated targets). The vectors are mutable — `pushfirst!(SASS_RULES, r"^MYOP" =>
:int)` overrides for the session. `kernel_ir_mix` (also the `ir` field of `kernel_instruction_mix`)
walks the OPTIMIZED LLVM IR of the same job with LLVM.jl, typed by opcode and operand type (with the `contract` fast-math flag counted as `fp64_contract`: Julia lowers `muladd` to a
contract-flagged `fmul`/`fadd` pair, which the AMD backend fuses only at instruction selection)
(`IR_CLASSES`: fp64 fma / add / mul / div / neg / sqrt / cmp / cvt / intrinsic, fp32, int, memory,
call, control, other) — the arithmetic before the backend: IR `fma` 0 against 132 `v_fma_f64` /
301 DFMA is the backend's FMA contraction, IR `div` 14 / `sqrt` 3 against the machine's
reciprocal seeds + FMA sequences its expansion. Whole-module totals (no IR loop attribution).

Gotchas: CUDA.jl's `code_sass` loads the module on the current device (via CUPTI), which an
`sm_90` cubin cannot do on an `sm_120` GPU — the extension compiles with `CUDACore.compile` and runs
`nvdisasm` on the image directly, so no CUPTI and no device of the target architecture are needed.
AMDGPU.jl caches the OCLC ISA-version device library under an ISA-agnostic key; the extension evicts
it around a cross-compile so gfx942 links `oclc_isa_version_942`, not the current device's.
