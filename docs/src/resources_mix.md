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
requests some at launch has a lower occupancy than the report says.

`:suggested` is not a launch. CUDA.jl's KernelAbstractions backend starts from that size, then bounds it by
the number of items and spreads it over the dimensions of the `ndrange` (per-dimension limits 1024 × 1024
× 64). With `prefer_blocks = true` it divides the items by the number of blocks the occupancy API asks for,
rounding the threads per block up, which aims at that many blocks but can give fewer: 200 items for 132
blocks give 2 threads per block and 100 blocks. A launch over a one-dimensional range of at least as many
items as the suggestion, with `prefer_blocks = false`, gets the suggested size; other ranges get other
sizes. The hardware suite launches two kernels (a light one, and one with 64 live accumulators) over 19
shapes (1 to 4 dimensions, 1 to 10⁷ items), with `prefer_blocks` off and on: its log (an info line, not
asserted) counts the launched size differing from the suggestion in 52 of these 76 cases on an A100 PCIe
and on an H100 NVL, and in 46 on an RTX 4080 SUPER (CUDA.jl 6.5.1, KernelAbstractions 0.10.9).

`ndrange` makes the size exact for one launch you know: the launch of a dynamic kernel over that `ndrange`
that passes no `workgroupsize`, the one the backend tunes. It calls the functions a KernelAbstractions
launch calls: KernelAbstractions' iteration space, launch mode and launch geometry, with the backend's
tuning, the function its `KernelInterface.launch_configuration` evaluates (CUDA.jl's
`CUDAKernels.launch_threads` with the `prefer_blocks` of the backend you pass; AMDGPU.jl's
`ROCKernels.launch_threads`). When the entry also holds recorded launches, the prediction is used: you
asked for that launch. An `ndrange` that would launch another specialization of the kernel (another
number of dimensions, or a linear instead of an N-dimensional launch) throws an `ArgumentError`, and so
does an invalid one (not integers, an empty dimension), also next to `block_size`.

The prediction replays non-exported functions of KernelAbstractions' launch path, so it is made only
with the KernelAbstractions versions it was checked against, 0.10.7 to 0.10.9
(`GPUDiagnostics._KA_GEOMETRY_CHECKED`). What ran: 0.10.9 with CUDA.jl 6.5.1, where the hardware suite
asserts the prediction equal to the recorded launch for the 76 cases above; 0.10.7 with AMDGPU.jl on an
MI350X, where the investigation below (a script, not this code) matched the same rule. 0.10.8 has the
same launch files and was not run. With another version, or on a backend without a prediction, the
`ndrange` is not used: the report falls back to the next source and a warning says so (a number that is
silently wrong would be worse than none). The hardware suite runs its sweep with the version check
bypassed, and fails on a version outside the range with a message to extend it once the sweep passes.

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
written from those measurements; the ROCm section of the hardware suite checks both on eight shapes,
and has not run on an AMD card yet. Launches are not recorded on AMD.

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
FP32, integer, scalar, memory loads / stores / atomics, constant loads, LDS, control, waits, nops,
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
