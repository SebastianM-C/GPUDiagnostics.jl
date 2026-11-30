# Memory traffic by cause

Local memory (NVIDIA) and scratch (AMD) are thread-private, but they are stored in device memory
and go through the same caches as global data: an access to them is a memory access, not a
register read. A kernel gets there for one of three reasons, and each needs a different fix:

| cause | what the compiler did | typical fix |
|---|---|---|
| register spills | more values live at once than registers; the allocator stores some and reloads them | fewer live values: split the work into passes, recompute instead of keeping, a lighter element type |
| private arrays | a tuple, `MArray` or struct indexed at run time needs an address, and registers have none | make the index a compile-time constant: `ntuple(f, Val(N))`, `Base.Cartesian.@nexprs`, `@inline` small helpers, separate scalars for accumulators |
| call-ABI stack | a device function that was not inlined takes or returns an aggregate through the stack | `@inline`, or `CUDABackend(always_inline = true)` (which leaves functions declared `@noinline` out of line) |

The kernel-level figures of [`kernel_resources`](@ref) are sizes, not traffic: `local_mem_bytes`
and `scratch_bytes` are what a thread reserves, ptxas's `stack_frame_bytes` is the frame of a
function (private arrays, call-ABI slots and spill slots together) and its `spill_store_bytes`
the static size of the spill stores (width × instructions). ptxas reports them per function:
`kernel_resources` gives the entry function's, and next to them the spill bytes of the device
functions that were not inlined (`callee_spill_*_bytes`) and of the exception path
(`exception_helper_spill_*_bytes`). The static views on this page say which instructions, which
source lines and which arrays, in every function of the kernel's code, without a profiler and
for any target the kernel can be cross-compiled to. How often each instruction runs is not in
them: that is [measured](@ref "Measured: counters per instruction") on NVIDIA and joined on.

```julia
cks = compiled_kernels(backend; pattern = r"my_kernel") do
    my_driver!(state)
end
m = kernel_instruction_mix(backend, only(cks))     # or target = "sm_90" / "gfx942"
m.memory.local_load, m.memory.spill_load           # whole kernel, static; spill ⊆ local
m.hot_loop.memory                                  # one pass through the hot loop
memory_sites(m; hot_loop = true)                   # local accesses per source line (a Tables.jl table)
memory_sites(m; functions = !is_exception_helper)  # the same without the exception path's code
m.ir.allocas                                       # the private arrays the optimizer left in memory, and why
t = memory_traffic(m, hw_counter_instructions("prof/step_source.csv"))   # measured weights (NVIDIA), below
```

## The memory instructions of the machine code

[`instruction_mix`](@ref) gives every memory instruction an address space ([`MEMORY_SPACES`](@ref):
global, generic/flat, local/scratch, shared/LDS), a direction, a per-lane width and a spill flag,
and sums them per kernel and per loop over [`MEMORY_CLASSES`](@ref). Both vendors' listings mark
the spills the register allocator inserts:

| | local access | spill tag | source line |
|---|---|---|---|
| NVIDIA SASS (`nvdisasm`) | `LDL` / `STL` | `(*"SpillRefill"*)` after the operands | `--print-line-info-inline`: one `//## File "…", line N inlined at "…", line M` line per inlined frame before the instructions |
| AMD ISA (LLVM asm printer) | `scratch_*`; `buffer_* … s[0:3], s33` on targets without architected flat scratch (such as gfx90a) | `; 8-byte Folded Spill` / `; 4-byte Folded Reload` comment | the comment of each `.loc`: `kernel.jl:25 @[ ntuple.jl:68 @[ … ] ]` |

So `local_load - spill_load` is the part the allocator did not tag: private arrays and the
call-ABI stack in ordinary kernels (see [Limits](@ref) for when it is more). On NVIDIA the tags
can be held against `ptxas --verbose`: the hardware suite asserts that the tagged bytes of the
listing equal the spill bytes ptxas prints for the entry function plus its callees, on a kernel
that spills under a register cap and on one whose spills are in a callee. The AMD tags have no
such cross-check.

The line tables come with the default debug level (CUDA.jl passes ptxas `--generate-line-info`,
the AMDGPU printer annotates every `.loc`); at `julia -g0` the listing has none and `line_info`
is `false`. Each [`MemoryAccess`](@ref) also carries the function it is in and, on NVIDIA, its
offset in the kernel's code.

[`memory_sites`](@ref) groups the accesses by source line. Its default frame,
[`user_frame`](@ref), is the innermost frame outside Julia's own sources, the standard library and
installed packages, so a tuple read inlined from `Base.getindex` is filed under the line that
indexes the tuple. On the hardware suite's kernel, a 64-element `Float32` tuple read at a run-time
index (RTX 4080 SUPER, sm_89):

```
local-memory sites:
  test/gpu/runtests.jl:58                 3 accesses (3 ld, 0 st), 3 in the hot loop
  test/gpu/runtests.jl:55                32 accesses (0 ld, 32 st)
  …/CUDACore/src/device/runtime.jl:149    8 accesses (0 ld, 8 st)
  …/CUDACore/src/device/runtime.jl:152    1 accesses (0 ld, 1 st)
```

Line 58 is the read in the loop, line 55 the `ntuple` that fills the array (32 `STL.64`, 256 bytes),
and the last two are the exception path's message arguments, outside the loop. They sit in the
runtime's `gpu_report_exception`, a function of its own in the kernel's code:
`memory_sites(m; functions = !is_exception_helper)` leaves such functions out (see
[`is_exception_helper`](@ref)), and every [`MemoryAccess`](@ref) names its function.

## The allocas of the optimized IR

`kernel_ir_mix(backend, ck).allocas` (also `m.ir.allocas`) lists every `alloca` that survived
LLVM's optimizer as an [`IRAlloca`](@ref): the array's IR type and size, its loads and stores
(through GEPs, casts, phis and selects), the subset through a run-time index, where its address
is handed on, and the source stack of every access. `reasons` says what the walk found, which
is a reason an alloca can stay in memory, not a proof that it is the only one:

- `:dynamic_index` — some access uses an offset the walk cannot reduce to a constant;
- `:escapes` — its address is passed to a call (a device function that was not inlined, `vprintf`
  for an exception message) or written to memory. Whether the callee keeps it is not examined;
- `:memcpy` — it is copied as a block.

The IR list is the candidate set, not the result: the backend can still promote an alloca the IR
keeps. AMDGPU's PromoteAlloca turns small arrays into vector registers or LDS (the fixtures'
64-element `Float32` tuple stays in scratch on gfx942; a 16-element one was promoted in a check
by hand that no fixture covers; an LDS promotion shows up as `shared_mem_bytes` without
`@localmem`), and ptxas may keep a small local array in registers. Compare an alloca's `bytes` with the local sites of the machine code and with
`kernel_resources`' `stack_frame_bytes` (NVIDIA) or `scratch_bytes` (AMD) to see which remain.

## Limits

- **Static counts are code, not execution.** The hot loop's breakdown is the code of the loop
  (nested loops counted once, both sides of a branch included); the whole-kernel counts include
  cold paths. A share of static
  instructions is not the share of executed ones: cold exception code dilutes it and loops
  concentrate it (`functions = !is_exception_helper` removes the exception functions, not the
  cold branches inside the kernel). Use the static view to classify and locate, and the
  measured one (below) for how much.
- **No tag is not the same as no spill.** `spill_*` is zero for a listing without tags, whether the
  kernel has no spills or the disassembler printed no annotations. On NVIDIA, a non-zero
  `spill_store_bytes` from `kernel_resources` next to a zero here suggests the tags are missing
  (the two come from separate compilations, see the next item).
- **The ptxas figures and the listing are two compilations.** `kernel_resources` assembles
  regenerated PTX with ptxas's default options, the listing disassembles the kernel as CUDA.jl
  builds it. They agreed on the hardware suite's kernels; a kernel built with other assembler
  options (a higher debug level) can differ.
- **A generic access can be local traffic.** A device function that receives a private aggregate
  by address reads it through generic instructions (SASS `LD`/`ST`): the instruction does not
  name the space, and an access through that address goes to local memory. The static `local_*`
  counts leave these out. An [`IRAlloca`](@ref) whose `escapes` names a device function is the
  sign; `memory_sites(m; spaces = (:local, :generic))` lists the generic accesses next to the
  local ones, without telling which of them go to that array.
- **Untagged local accesses are not always arrays or call stack.** In a very large function the
  allocator can keep values in stack slots without tagging the accesses. This was seen on a
  generated straight-line function with a 25 kB frame and is not covered by a fixture.
- **AMD scratch through a buffer is recognised by its registers.** On targets without
  architected flat scratch, a `buffer_*` access through the private segment descriptor (`s[0:3]`)
  or with the frame or stack pointer as offset counts as scratch. Kernels compiled from Julia
  use no raw buffer intrinsics, so that holds for them; hand-written buffer loads through
  `s[0:3]` would be misfiled. The spill tags were checked on gfx942 output and the buffer form on
  gfx90a (the fixtures); other targets are not covered.
- **A spill's line is where the allocator put it.** A refill sits next to the use of the spilled
  value, which is near, not at, the cause; spill code the allocator places at block boundaries
  often carries line 0 and is listed as `(no line info)`.
- **Line tables name the instruction's line, not the array's.** ptxas files a local load under the
  operation that consumes it (`float.jl` for a `+`); `user_frame` usually lands on the right user
  line anyway. Pass `frame = first` to see the innermost frame, `frame = last` for the outermost
  one (the kernel's line, or the callee's own line inside a function that was not inlined).
- **Generic is what the ISA says.** SASS `LD`/`ST`/`ATOM`/`RED` are generic-address operations per the
  SASS documentation, AMD `flat_*` likewise; ptxas's predicated-off padding (`@!PT LDS RZ, [RZ]`) is
  not counted as an access.
- **Scalar and constant loads are not in the breakdown.** `LDC`, `ULDC` and AMD `s_load_*` (kernel
  arguments, constants, and on AMD also a load from global memory that every lane shares) are the
  mix's `smem` class and have no address space here. Neither have a few rare operations: AMD
  `ds_append` / `ds_consume`, the LDS side of `global_load_lds_*`, NVIDIA's tensor-memory
  accelerator loads and stores.
- **The AMD atomic fallback paths are left out.** For an atomic on a generic pointer LLVM emits a
  private and a shared path next to the global one. The breakdown assumes the pointer is device
  memory, as a kernel's arrays are, and does not list those paths.

## Measured: counters per instruction

The static views say what each access is and where it comes from, not how often it runs. On
NVIDIA that is measurable per instruction, and the measurement joins onto the listing:

```julia
# the workload (run.jl) marks a steady-state window
hw_counter_window(backend) do
    step!(state)
end

# the driver: collect the :traffic preset over the window, export the per-instruction page
cmd = hw_counter_command(NsightCompute(), `julia --project run.jl`; set = :traffic,
    dir = "prof", name = "step", profile_from_start = false)
run(cmd)
run(hw_counter_source_command("prof"; name = "step", output = "prof/step_source.csv"))

# join the profile with the listing of the same kernel, recorded in this process
ics = hw_counter_instructions("prof/step_source.csv")
m = kernel_instruction_mix(backend, ck)
t = memory_traffic(m, ics)
t.memory.local_load / t.executed                 # a share of executed instructions
memory_sites(t; spaces = (:local, :global))      # per source line, largest sector volume first
```

Nsight Compute collects a set of metrics per instruction address (`ncu --query-metrics-collection
source` lists them); the `:traffic` preset of [`COUNTER_SETS`](@ref) asks for those and for the
kernel-level counters their sums must reproduce. [`hw_counter_instructions`](@ref) reads them
from the report's source page, and [`memory_traffic`](@ref) joins them onto the listing by the
instruction offset. The listing comes from a compilation in this process and the profile from
the process that ran under the profiler, so the join first checks that both describe the same
code (the same number of instructions, the same memory opcode at the same offsets) and throws
otherwise. Given the whole collection it picks the kernel whose code matches, which avoids
matching names: the profiler prints a demangled signature, a recorded kernel has a Julia name.

Every memory instruction becomes a [`MeasuredAccess`](@ref):

| field | from | meaning |
|---|---|---|
| `executed` | `inst_executed` | executions per warp |
| `thread_executed` | `thread_inst_executed_true` | executions by threads whose predicate was true |
| `space` | `memory_type` | the address space the access had when it ran: a generic access is in the space it went to |
| `sectors`, `sectors_ideal` | `memory_l2_theoretical_sectors_global` and `_ideal` | 32-byte sectors a global access requested, and the number with a warp's threads in consecutive memory: 4 per warp for 32-bit data |
| `local_sectors` | `memory_l2_theoretical_sectors_local` | sectors a local access requested |
| `samples` | `smsp__pcsamp_sample_count` | warp samples taken at the instruction |

`t.memory` holds the executed counts over [`TRAFFIC_CLASSES`](@ref): `local_*` with its
`spill_*` subset (the tagged instructions) and its `local_generic_*` subset (generic
instructions that went to local memory), `global_*` and `shared_*`. `t.executed` is the
executed count of all instructions of the kernel, the denominator of a share.

[`memory_sites`](@ref) of a `MemoryTraffic` is the site table with measured columns
(`executed`, `share`, `bytes`, `sectors`, `sectors_ideal`, `local_sectors`, `samples`). `by`
orders it: `:sectors` (the default) by the sectors requested, global and local together, which
is the volume a memory-bound kernel is limited by; `:excess` by what a coalesced layout would
save; `:executed`, `:bytes`, `:samples`, or a function of a row.

### What the calibration kernels show

`test/gpu/traffic_probe.jl` has seven kernels whose answers are known before the run. The
hardware suite runs them under Nsight Compute and asserts the answers; `test/fixtures/traffic/`
keeps the capture of three of them (H100 NVL, sm_90, Nsight Compute 2026.1.0), which the unit
suite joins with the package's listings of the same kernels:

| kernel | measured |
|---|---|
| a load through a random permutation | the gathered load requested 1,048,477 sectors where 131,072 would do (32 per warp against 4); the index load and the store requested 131,072 each |
| an aggregate passed to a device function that was not inlined | 32,768 local stores in the kernel; the callee's 2,048 reads are generic instructions that went to local memory; no spill |
| 24 `Float64` values live across a loop under a 32-register cap | every local access is a tagged spill: 1,531,904 executions, the value of `sass__inst_executed_register_spilling` |

In all three the per-instruction sums reproduce the kernel-level counters of the same collection
exactly: executed instructions, local and global loads and stores, sectors. The second row is
the case the static view cannot settle: by count the callee's read ties with the kernel's own
store (one per warp each), by sectors it is six times larger, because each thread reads a
different element of its private copy.

### Limits of the measured view

- **NVIDIA only.** The counter definitions of rocprofv3 (`counter_defs.yaml` of rocprofiler-sdk
  in ROCm 7.0 and 7.2) list no scratch or spill counter for gfx942, gfx950 or gfx1100; that was
  read from the definitions, not checked on hardware.
- **Not a timing.** The per-instruction metrics are collected by patching the kernel's code, in
  five replay passes per launch on sm_90: profile a window, and read counts, not durations.
- **A sample lands on the instruction that waits.** That is the consumer of a load, not the
  load: read `samples` per function or loop, and `sectors` per line.
- **The line table of a device function that was not inlined can be wrong.** In the fixture, the
  callee's read is filed under a line of another file. The function name is right:
  `MemoryAccess.function_name`, and the `functions` filter.
- **The same-code check compares opcodes, not operands.** Two builds that differ only in
  operands pass it.
- **`sass__inst_executed_local_loads` and its siblings need the hardware counters.** Nsight
  Compute derives them from `smsp__sass_inst_executed_op_local_ld` etc. and leaves them out of
  the report, without a message, when those are not collected. The preset asks for the hardware
  counters.
