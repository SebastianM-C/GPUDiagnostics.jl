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
that spills under a register cap and on one whose spills are in a callee. On AMD the listing
carries the compiler's own count, `.vgpr_spill_count`, and the tagged spill-store bytes were four
times it in the two listings compared: 1,288 B and 322 in the gfx942 fixture, 2,752 B and 688 for
a kernel with 300 live `Float64` compiled on an MI350X (that listing is not in the repository).
This holds the tag parser against the compiler's metadata of the same listing; it is not a
measurement of spill traffic.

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
  local ones, without telling which of them go to that array. This is NVIDIA's case: in the
  gfx950 listing of the same kind of kernel the callee reads with a `scratch_load`, which is
  local in the listing itself.
- **A frame can reserve device memory for every thread the card can hold.** Two observations on
  one MI350X (the ROCm 7.2.4 image, AMDGPU.jl 2.12.0), not a rule of the runtime: at the first
  launch of a kernel, free device memory fell by 524,288 B (256 compute units × 32 waves × 64
  lanes) for every byte by which its `scratch_bytes` exceeded the largest launched before,
  whatever the launch size. From a largest frame of 1,396 B to one of 4,100 B it fell by
  1,354 MiB (2,704 × 524,288 B = 1,352 MiB), and from 4,100 B to 32,772 B by 14,338 MiB
  (14,336 MiB). In the same session the compile of a 131,076 B frame for gfx950 failed with
  `stack frame size (131076) exceeds limit (131056)`.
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
ics = hw_counter_instructions("prof/step_source.csv")    # one entry per profiled launch
m = kernel_instruction_mix(backend, ck)
t = memory_traffic(m, ics)                       # every launch of this kernel, summed
t.memory.local_load / t.executed                 # a share of executed instructions
memory_sites(t; spaces = (:local, :global))      # per source line, largest sector volume first
```

Nsight Compute collects a set of metrics per instruction address (`ncu --query-metrics-collection
source` lists them); the `:traffic` preset of [`COUNTER_SETS`](@ref) asks for those and for the
kernel-level counters their sums are held against. [`hw_counter_instructions`](@ref) reads them
from the report's source page, and [`memory_traffic`](@ref) joins them onto the listing by the
instruction offset. The listing comes from a compilation in this process and the profile from
the process that ran under the profiler, so the join first holds one against the other: the
same number of instructions, the same predicate and opcode at every offset, the same operands
on every memory instruction. It throws otherwise. Given the whole collection it takes the
launches whose code passes, which avoids matching names: the profiler prints a demangled
signature, a recorded kernel has a Julia name. Two specializations of one kernel can have the
same shape: when they differ in a constant the join takes the one whose every operand matches;
when they are the same code instruction for instruction it cannot choose, and
`memory_traffic(m, ics; kernel = "…")` selects by a part of the profiler's name. That name is
spelled as in the other counter results (`hw_counter_by_kernel`, `hw_counter_kernels`): the
source page writes an integer template argument as `<(int)3, …>` where the raw page writes
`<3, …>`, and the reader keeps the second form (for `(int)` and `(bool)`, the casts seen in
captures), so a name taken from either selects here; a `Regex` is matched against the kept form. Each launch is
joined on its own and the
launches are summed afterwards, because what an instruction did is a fact of one launch: whether
any thread took its predicate, and where a generic access went. The source page has no launch
ID, so each entry of `hw_counter_instructions` records which launch of its kernel name it is
(`ordinals`: 1 for the first block of that name in the export, 2 for the second, …), and the
joined result records the ordinals of the launches it took; the raw page lists the launches of
a name in the same order, by ID.

Every memory instruction becomes a [`MeasuredAccess`](@ref):

| field | from | meaning |
|---|---|---|
| `executed` | `inst_executed` | executions per warp, whatever the predicate |
| `accessed` | both | the executions that count as accesses, per launch `min(executed, thread_executed)`: none where no thread took the predicate |
| `thread_executed` | `thread_inst_executed_true` | executions by threads whose predicate was true |
| `space` | `memory_type` | the address space the access had when it ran: a generic access is in the space it went to |
| `bytes` | `memory_access_size_type` | `thread_executed` × the access width (an atomic: its operand once) |
| `sectors`, `sectors_ideal` | `memory_l2_theoretical_sectors_global` and `_ideal` | 32-byte sectors the global accesses addressed, and the tool's ideal number for the threads that took part: 4 per full warp for aligned 32-bit data |
| `local_sectors` | `memory_l2_theoretical_sectors_local` | sectors the local accesses addressed |
| `samples` | `smsp__pcsamp_sample_count` | periodic samples of the program counter taken at the instruction |

`t.memory` holds the executed counts over [`TRAFFIC_CLASSES`](@ref): `local_*` with its
`spill_*` subset (the tagged instructions) and its `local_generic_*` subset (generic
instructions that went to local memory), `global_*` and `shared_*`. `t.executed` is the
executed count of all instructions of the kernel, the denominator of a share. A memory
instruction whose predicate no thread took in a launch counts in `t.executed` and in no class
for that launch: it accessed nothing, and the hardware counters leave it out as well. In eight
of ten 3D flux kernels of a particle-in-cell code one such `STL` was reached up to 1.86 million
times in a launch, against 69.2 million executed local stores, and the kernel-level counter of
executed local stores equals the sum without it. (Those captures are not in the repository; the
unit suite has the case as a synthetic profile.)

[`memory_sites`](@ref) of a `MemoryTraffic` is the site table with measured columns
(`executed`, `share`, `bytes`, `sectors`, `sectors_ideal`, `excess`, `local_sectors`,
`samples`). `by` orders it: `:sectors` (the default) by the sectors addressed, global and local
together; `:excess` by the sectors beyond the ideal number; `:executed`, `:bytes`, `:samples`,
or a function of a row. The sector counts are the tool's theoretical ones, what the accesses
address: they rank demand. Whether that demand is what limits the kernel is a question for the
throughputs (`:limiter`) of the same kernel. The `:l2` preset's hit rate does not answer it: it
divides hits by every L2 sector lookup, writes included, and counts write lookups as hits, so a
kernel whose every read misses can show 50 % or more (item 9 of [Reading the counters](@ref)).

For a run manifest, `diagnostics_dict(t; prefix = "kernel_")` gives the totals of a
`MemoryTraffic` as flat keys: `traffic_kernel` (the profiler's full name of the kernel, argument
types included), `traffic_<class>` for every class, `traffic_executed`, `traffic_launches`,
`traffic_samples`, `traffic_unclassified`, `traffic_line_info` and the sectors per address space
(`traffic_sectors_global`, `traffic_sectors_global_ideal`, `traffic_sectors_local`). A sector
total is written only when it is one: `traffic_unclassified` is 0 and every access that went to
that space, or to a space the profile does not resolve, has the value.

### What the calibration kernels show

`test/gpu/traffic_probe.jl` has seven kernels whose answers are known before the run. The
hardware suite runs them under Nsight Compute and asserts the answers; `test/fixtures/traffic/`
keeps the capture of three of them (H100 NVL, sm_90, Nsight Compute 2026.1.0), which the unit
suite joins with the package's listings of the same kernels:

| kernel | measured |
|---|---|
| a load through a random permutation | the gathered load addressed 1,048,477 sectors where 131,072 would do (32 per warp against 4); the index load and the store 131,072 each |
| an aggregate passed to a device function that was not inlined | 32,768 local stores in the kernel; the callee's 2,048 reads are generic instructions that went to local memory; no spill |
| 24 `Float64` values live across a loop under a 32-register cap | every local access is a tagged spill: 1,531,904 executions, the value of `sass__inst_executed_register_spilling` |

In all three the per-instruction sums equal the kernel-level counters of the same collection:
executed instructions, local and global loads and stores, tagged spills, and the sector totals
(which are sums of the same per-instruction metric, so that equality checks the attribution,
not the sector counts themselves). The kernels have no shared-memory and no atomic access, so
those classes are not calibrated.

The second row is the case the static view cannot settle. The kernel fills its 16-element
tuple with 16 stores at fixed offsets; the callee reads one element at an index that differs
from thread to thread. Each of those 17 instructions runs once per warp and moves 8 bytes per
thread. A store addresses 16,384 sectors (8 per warp, the ideal for 64-bit data); the read
addresses 105,506 (51.5 per warp). By executed count the read is 1 of the kernel's 17 local
accesses per warp, by sectors it is 29 % of them. A store is held against a load here, so the
comparison shows the difference without isolating the index; the count does follow from how
local memory is laid out. The CUDA Programming Guide ("Local Memory") says it is "organized
such that consecutive 32-bit words are accessed by consecutive thread IDs": one offset is one
contiguous run for a warp, and 16 equally likely offsets spread a warp's 64-bit read over
4 × 2 × 16 × (1 − (15/16)⁸) ≈ 51.6 sectors.

### Limits of the measured view

- **NVIDIA only.** AMD has no counter for scratch or spills: `rocprofv3 -L` (1.4.1) on an
  MI350X lists `SQ_INSTS_VMEM_RD` and `_WR`, which count global, flat and scratch accesses
  together, and the counter definitions of ROCm 7.0 and 7.2 have none for gfx942 or gfx1100
  either. What rocprofv3 does have is PC sampling (`--pc-sampling-beta-enabled`): samples per
  instruction, with the source line when the code has debug information, and in the stochastic
  mode a stall reason for the samples in which the wave did not issue. AMD's
  [documentation](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-pc-sampling.html)
  says a host-trap sample can land up to two instructions from the one it belongs to and that
  the stochastic mode has no such skid. Both modes ran on that card; no capture of them is
  kept here, and this package does not read their output yet.
- **Counts, not timings.** The collection replays every launch several times (five passes on
  sm_90 with Nsight Compute 2026.1.0 and on sm_80 with 2026.3.1), so the counts agree with each
  other when a launch does the same work in every pass. The duration is the profiler's
  measurement under its own conditions (serialized launches, cache control), not a benchmark.
  A collection of a whole solver step is slow: one step of about 360 launches of a
  particle-in-cell code took 5 minutes to collect on the first configuration and 30 on the
  second (card and tool version both differ, so the cause is not separated), against a fraction
  of a second unprofiled. Profile one step in a window, and raise
  `timeout_s` of [`hw_counter_command`](@ref) (600 s by default) for it.
  Kernel replay, the default, saves the memory a kernel can access before the first pass and
  restores what it writes before each later one, and NVIDIA's
  [profiling guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/index.html) says the
  time for that grows with the memory a kernel accesses, "especially written". A step that
  works on gigabytes of state pays that at every launch. `replay_mode = :application` runs the
  whole workload once per pass instead and saves nothing, which needs a workload that launches
  the same kernels in the same order every time; it has not been tried with this preset.
  In kernels that scatter with atomics onto a shared grid, the executed instructions summed
  over the per-instruction pass and the kernel-level `smsp__inst_executed` differed by up to 1
  in 100,000, in either direction, while the memory classes and the sectors were equal. The
  spill counter needs Nsight Compute 2025.1 or newer.
- **Sectors are addressed, not fetched.** A repeated access that the L1 cache serves counts its
  sectors every time. `sectors_ideal` is the tool's number for the threads that took part, so
  the excess depends on how many did as well as on the layout. The gather above is one where
  nearly every thread has a sector of its own; a gather with locality addresses fewer.
- **A sample is where the program counter was.** `samples` counts every state of the warp, and
  the preset collects no stall reason with it. In one run of the stride kernel 1,043 of 1,131
  samples were on the store after the load, not on the load (that capture is not in the
  repository): read samples per function or loop. Sample counts differ from run to run. The
  site table has the samples on memory instructions only; `t.samples` is the kernel's total.
- **A predicate that is true in some executions only.** A launch has one executed count per
  instruction, so `accessed` is a bound: `min(executed, thread_executed)`. It is exact for an
  instruction no thread took and for one every thread of every execution took; in between (a
  predicate taken by some warps, or by some threads of a warp) it can exceed what the hardware
  counters count: two full warps of which one took the predicate give 2. In the 26 captured
  launches the classes it gives equal the kernel-level load and store counters.
- **One space and one direction per instruction.** An instruction that copies between two
  address spaces (`LDGSTS`) is its global side; an atomic's `bytes` are its operand once, not
  its read and its write.
- **Spills are the tagged local ones.** `spill_*` counts tagged instructions in local memory,
  as a subset of `local_*`. `sass__inst_executed_register_spilling` also counts spills to
  shared memory (0 in every capture here) and counts a tagged instruction at every execution,
  whatever its predicate: in the eight kernels above it exceeds `spill_*` by exactly the
  executions that were left out. Neither counts stack slots the compiler fills without the tag.
- **The line table of a device function that was not inlined can be wrong.** In the fixture, the
  callee's read is filed under a line of another file. The function name is right:
  `MemoryAccess.function_name`, and the `functions` filter.
- **The same-code check is of the code's shape.** Operands are compared on memory instructions
  only (the two tools print branch targets and annotations differently), so two builds that
  differ in a constant or a branch target pass, with every access at the same place. When some
  launches match the listing on every operand, only those are taken; branch targets are never
  compared.
- **An instruction outside the classifier's table is counted, not attributed.**
  `t.unclassified` is the executed count of instructions the profiler labels as memory accesses
  and the listing does not classify (0 in every capture here).
- **Launches are summed after the join.** An instruction whose access went to different address
  spaces in different launches has one `MeasuredAccess` per space. A field is summed over the
  launches in which the instruction ran and is `missing` when one of them lacks it.
  `hw_counter_instructions(...; combine = true)` sums raw counters before any join, which
  cannot tell those cases apart: it is for reading counts, and the join refuses an entry that
  sums several launches.
- **One code section.** A listing that gives a device function a section of its own has no
  loaded offsets there and does not join.
- **The export is the tool's own.** The reader takes whole kernels, one block per launch; a
  report filtered to part of a kernel does not join, and an `==ERROR==` line in the export is an
  error.
- **What is in the repository.** The fixtures are three calibration kernels on one card. The
  figures from other kernels and from the second configuration quoted on this page were
  measured with the same code and are not kept as fixtures.
- **Derived metrics need their hardware counters.** Asked for `sass__inst_executed_local_loads`
  without `smsp__sass_inst_executed_op_local_ld`, Nsight Compute 2026.1.0 left it out of the
  report without a message. The preset asks for the hardware counters.
