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
What L1, L2 and DRAM did with the sectors is the per-kernel view of
[What the caches did with the traffic](@ref).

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
  second (card and tool version both differ, so the cause is not separated; those collections
  are not in the repository), against a fraction of a second unprofiled. Profile one step in a window, and raise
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

## What the caches did with the traffic

The per-line table says which lines request which sectors. What L1, L2 and DRAM then did with
all of it is in Nsight Compute's kernel-level counters, which the `:caches` preset collects:
the sectors of global and of local loads that hit in L1, the sectors L2 received from the L1TEX
unit per operation, and the bytes DRAM read and wrote. Collected in the same run as `:traffic`,
they describe the same launches, and [`cache_traffic`](@ref) puts them next to the sectors each
class requested:

```julia
opts = (; set = (:traffic, :caches), profile_from_start = false)
cmd = hw_counter_command(NsightCompute(), `julia --project run.jl`; dir = "prof", name = "step", opts...)
run(cmd)
run(hw_counter_source_command("prof"; name = "step", output = "prof/step_source.csv"))

prov = hw_counter_provenance(NsightCompute(); opts...)               # the settings the command passed
hs = hw_counter_kernels("prof"; name = "step", provenance = prov)    # one HWCounters per kernel name
t = memory_traffic(m, hw_counter_instructions("prof/step_source.csv"))
c = cache_traffic(only(filter(h -> h.kernel == t.kernel, hs)); traffic = t)
c.classes        # requested sectors and L1 hits per class
c.checks         # the two pages held against each other
c.notes          # why a value is unknown, and how the launches were tied
```

The view is per kernel: per class at L1, per direction at L2 and at DRAM, because the counters
are split that way. Nothing is shared out to lines or classes by proportion. On the fixture's
private-array kernel (H100 NVL, Nsight Compute 2026.1.0, `test/fixtures/caches/`):

```
CacheTraffic: gpu_cache_private_ (1 launch)
  the kernel alone, from empty caches: the caches were flushed before every pass (kernel replay, cache_control = :all, 5 passes)
  launches tied by name and launch order; executed instructions 489,472 on the per-instruction page, 489,472 on the raw page
                requested  L1 hits
  global load      16,384        0  (0.0 %)
  local load      993,248  935,144  (94.2 %)
  global store      8,192        —
  local store     524,288        —
  L2, sectors from L1: read 74,487 (2.3 MiB), write 532,480 (16.2 MiB), atomic 0
  DRAM: read 530.8 KiB, written 640.2 KiB (while the launches ran, not only theirs)
  loads:   L2 reads 1 below requested − L1 hits (74,488)
  stores:  L2 writes equal to requested (532,480)
  atomics: L2 atomics equal to requested (0)
```

The profiler does not write its settings into the files the readers parse, so the provenance
(`cache_control`, `replay_mode`, `counter_set`) is the caller's statement of how the collection
was made. [`hw_counter_provenance`](@ref) builds it from the keywords the command was built with,
defaults included, so the two cannot differ by a retyped value; the reader still does not check
it against the collection. Without it the view says the cache settings are unknown. A value the collection lacks is shown as unknown, with
the reason (no traffic given, accesses the profile does not place, a metric not collected), never
as 0 or as "no traffic".

### Which launches

The source page has no launch ID. Each entry of [`hw_counter_instructions`](@ref) records which
launch of its kernel name it is, the join records the launches it took (`t.ordinals`), and
`cache_traffic` takes the raw page's launches of that name in ID order at those positions. That
assumes the source page lists a name's launches in the raw page's ID order, which Nsight Compute
does not document. It held in four collections of one step of a particle-in-cell code (347
launches each, two on an H100 NVL with Nsight Compute 2026.1.0 and two on an A100 PCIe with
2026.3.1; their output is not in the repository): the k-th launch of every name on one page had
the executed-instruction count of the k-th on the other to within 0.45 %.

Name and order cannot establish that two pages are of one collection, and `cache_traffic` refuses
only what it can detect: different names, a traffic that does not record its launches, more
launches joined than the raw page has of the name, launches of the name from more than one
process or device (the order is per process, and such collections are not supported), and,
when the raw page has `smsp__inst_executed.sum` (`:traffic` collects it), executed-instruction
totals of the selected launches more than 1 % apart from the traffic's. The tolerance is a
keyword, `executed_tolerance`; 1 % is about twice the largest difference measured between the
two pages of one collection, 8 in 1,767 instructions (0.45 %) in a reduction launch of the
particle-in-cell step above, whose work depends on timing; a smaller launch can differ by more.
Without that counter the launches are tied by name and order only, and the result says so
(`c.tie`, `c.notes[:tie]`). Two collections of the same work execute the same instructions, so
pages of two such runs pass. A directory that holds reports of several runs under one name can
also give the source page of another run than the raw page: [`hw_counter_source_command`](@ref)
with `name` takes the newest report; pass the report's path to be sure.

### The checks

Requested sectors, L1 hits and L2 counts describe one flow, so they are held against each
other, per direction because L2 has no address space. The two sides do not count exactly the
same population: the L1 hit counters count LSU loads (`l1tex__t_sectors_pipe_lsu_mem_*`), the
L2 counts everything the L2 received from the L1TEX unit, and the static classifier files
texture, surface and `LDGSTS` loads under global loads. A joined kernel that executed such a
load has no load check (`missing`, with that reason). Measured with `(:traffic, :caches)` in one
collection on an H100 NVL (sm_90, Nsight Compute 2026.1.0), an H100 PCIe (sm_90, 2026.3.1) and an
A100 PCIe 40 GB (sm_80, 2026.3.1), on the probe kernels behind this page (stream, tables,
gathers, misaligned and spaced loads, private arrays, spills, the call ABI, predicated loads,
reductions and atomics, paired and misaligned stores) and on one Float32 step of a 3D
particle-in-cell code (347 launches of 32 kernels). The outputs of those runs are not in the
repository; the fixture holds seven of the probe kernels on the H100 NVL.

| check | the model expects | measured |
|---|---|---|
| `loads`: L2 reads minus (requested loads − L1 hits) | ≤ 0 | A100: 0 in every launch (twice 21 probe launches; the 323 of the particle step's 347 launches that load). H100 NVL and H100 PCIe: 0, or below where many SMs read the same sectors at once: −9,584 of 16,896 for the fixture's table, −20,385 to −20,803 in three runs of a 256 MiB gather (H100 NVL), −0.39 % summed over the particle step's 323 launches with loads (0 in 219 of them); and a few sectors below in the private-array kernel of the recaptures, −1 (H100 NVL, the fixture) and −3 (H100 PCIe), which is not explained |
| `stores`: L2 writes minus requested stores | ≤ 0 | 0, or below where two requests wrote parts of one sector: two warps writing alternate words of the same sectors (no word written twice), the probe's `cache_pair_store`: L2 received 9.2 % fewer write sectors than requested (H100 NVL; the fixture), 11.5 % fewer (H100 PCIe), 31.3 % fewer (A100), and never fewer than the distinct sectors (half the requested); a store shifted by one word, which two warps share at each boundary, −1.4 % (H100 NVL), −1.9 % to −2.1 % (H100 PCIe), −12.6 % (A100); stencil kernels of the particle step up to −17 % |
| `atomics`: L2 atomic and reduction sectors minus requested atomics | 0 | 0 for a reduction, an atomic with return and a reduction onto 64 words, on all three cards; the particle step has no global atomics |

The H100 deficit in loads fits the L2 Request Coalescer, which in Nsight Compute's description
"processes incoming requests for L2 and tries to coalesce read requests before forwarding them
to the L2 cache" (Profiling Guide, units). Nsight Compute lists its metrics (`lrc__*`) for gh100
and none for ga100, in both 2026.1.0 and 2026.3.1. In the global-only kernels the deficit was
within 8 % of `lrc__request_sectors_op_read_coalescing_achieved_type_hardware`, a counter from
other passes (gather 20,580 against 20,800; the probe's small gather 11,474 against 11,472): that
fits the explanation, it does not establish it. No NVIDIA text explains the store deficit, and
where the sectors of two requests are merged (in L1 or after it) is not established; it was
seen only where two requests wrote parts of one sector.

A value outside what the model expects is printed and warned about. It is inconsistent with the
model and does not say why: other launches or passes than the join's, and other traffic on the
device during the collection, are among the causes; the Profiling Guide says that "GPU engines
other than the one measured by a metric (display, copy engine, video encoder, video decoder,
etc.) potentially access shared resources during profiling. Such chip-global shared resources
include L2, DRAM, PCIe, and NVLINK." With 15 cache counters next to `:traffic` (eight passes on
the A100) the loads check of private-array kernels moved by up to 6 % in either direction between
runs; with the eight of `:caches` it was 0 in every launch on that card. Collect the two presets
alone.

The check the per-line table first suggests, that the L1 sector counter of a class equals the
sectors the class requested, held on both H100 cards and not on the A100. On the H100 cards it
was exact in every class of every launch, the particle step included on the H100 NVL. On the A100
the L1 counter fell short for loads whose requests share sectors: −8.5 % for a misaligned load,
−0.6 % for the local loads of a private array, −4.0 % summed over the particle step's global
loads, −9.1 % in one launch. In the global-only kernels the missing sectors equalled the L2 reads
minus the L1 misses: the counter skipped sectors that still went to L2. The H100 PCIe ran the same
Nsight Compute version as the A100 and was exact, so the difference is not the tool version; the
driver, the allocations and the collection history were not controlled, so the cause is not
established beyond that. The view takes the requested sectors from the per-instruction page and
the L1 hits from the cache counters, and leaves the L1 sector and miss counters out.

### The cache state the passes started from

How a collection treats the caches decides what the view describes, so the result carries the
collection's `cache_control`, `replay_mode` and replay passes per launch, and its `show` names the
case. The test: an 8 MiB table written by one launch and read by the next (collections of five
launches, the write, two reads and two others, with 20 metrics; their output is not in the
repository).

| collection | the read of the table | describes |
|---|---|---|
| kernel replay, `cache_control = :all` (the default) | every L2 read from L1 a miss, 8.0 MiB read from DRAM (A100 and H100 NVL) | the kernel alone, from empty caches |
| kernel replay, `cache_control = :none`, 5 passes (A100) and 4 (H100 NVL) | 28,832 L2 read misses of 262,144 (A100), 31,328 (H100 NVL), with 8.0 MiB read from DRAM in both | not one cache state: the L2 misses and the DRAM reads disagree |
| application replay, `cache_control = :none` | 1 KiB read from DRAM (A100), 0 B (H100 NVL) | the kernel inside its step |

The Profiling Guide gives the mechanism: kernel replay saves the memory a kernel can access
before the first pass and restores what it writes before each later one, "If NVIDIA Nsight
Compute determines that only a single replay pass is necessary to collect the requested metrics,
no save-and-restore is performed at all", and "application replay also allows to disable Cache
Control". So under kernel replay without cache control one pass sees the caches as the work
before the launch left them, while with several passes the passes can have started from
different cache states, as in the table; `cache_traffic` says which from the pass count and warns
in the second case (and when the pass count is not known). Under application replay each pass is
a run of the application, and the launch sees the caches as that run's earlier work left them,
which is the same in every run only as far as the application's work is. `(:traffic, :caches)`
under application replay took nine passes per launch on the A100 and passed both checks; it was
not run on the H100 cards.

### DRAM

`dram_read_bytes` and `dram_write_bytes` are what DRAM did while the launches ran. Their sum
equalled the `:memory` preset's `dram__bytes.sum` in all 61 launches compared on both cards
(collections of the probe kernels with both counters; not in the repository; the fixture does not
have `dram__bytes.sum`). Neither is the launch's own traffic in a simple way.

The RTX 50 series (gb202 to gb207) names the two counters `dram__bytes_op_read` and
`dram__bytes_op_write` (`ncu --query-metrics --chip`, Nsight Compute 2026.3.1). Nsight Compute
leaves a metric the chip does not have out of the export without a message, so a `:caches`
collection that asked for the first names alone had no DRAM bytes on those cards, and
`cache_traffic` reported them as `missing` without saying why. The command asks for both names
and `cache_traffic` reads the one that is there; the readers warn of a preset metric that no
launch has (Nsight Compute 2026.3.1 on an RTX 5090: 67.3 MB read and 13.5 MB written for a kernel
that reads and writes 64 MiB).

**Reads can exceed the sectors L2 was asked for.** A kernel reading one `Float32` every *s* bytes
asks for one sector per thread. DRAM bytes read divided by 32 B times the sectors L2 received
from L1 (1.00: one 32-byte sector read from DRAM per sector requested), from empty caches
(collections of the probe kernels on each card, with the `:caches` counters and in some runs
more; their output is not in the repository):

| card, Nsight Compute | L2 fetch granularity limit (bytes) | *s* = 32 B | 64 B | 96 B | 128 B to 512 B |
|---|---|---|---|---|---|
| A100 PCIe, 2026.3.1 | 32 (set) | 1.00 | 1.00 | 1.00 | 1.00 |
| A100 PCIe, 2026.3.1 | 64 (default) | 1.00 | 2.00 | 2.00 | 2.00 |
| A100 PCIe, 2026.3.1 | 128 (set) | 1.00 | 2.00 | 3.00 | 4.00 |
| H100 NVL, 2026.1.0, and H100 PCIe, 2026.3.1 | 64 (default; also set to 64 on the H100 NVL) | 1.00 | 2.00 | 2.50 | 3.00 |
| H100 NVL, 2026.1.0, and H100 PCIe, 2026.3.1 | 32 or 128 (set) | 1.00 | 2.00 | 3.00 | 4.00 |

The limit is the context's, which the CUDA driver API documents as "CU_LIMIT_MAX_L2_FETCH_GRANULARITY
controls the L2 cache fetch granularity. Values can range from 0B to 128B. This is purely a
performance hint and it can be ignored or clamped depending on the platform."
([CUDA driver API, Context Management, `cuCtxSetLimit`](https://docs.nvidia.com/cuda/cuda-driver-api/group__CUDA__CTX.html);
it read 64 by default on all three cards). On the A100 the table matches the limit's values: as if
a sector that misses brings its 32, 64 or 128 B block. The H100 cards did not follow them: at the
default the counters fit 64 B blocks for sectors found missing in the first L2 partition and
128 B for those fetched across the fabric to the other, and setting 32 B gave 128 B blocks; why is
not established, and a hint the driver may ignore or clamp does not explain it. A gather through a
random permutation read 2.47 times the sectors L2 received from L1 on the H100 NVL and 1.80 times
on the A100. With ECC on (both cards here), a store that writes part of a sector also reads it:
the Profiling Guide says "If ECC is enabled, L2 write requests that partially modify a sector
cause a corresponding sector load from DRAM", and a kernel storing one `Float32` per sector read
94 % of those sectors from DRAM on both cards. A kernel with no load can therefore read DRAM; ECC
off was not tried.

**Writes are not the launch's stores.** L2 keeps written sectors and writes them back when it
evicts them, during this launch or a later one, and the tool's own save and restore of memory
passes through it too. Stored bytes against DRAM writes, from empty caches (the same kind of
collections). The columns differ in what else was allocated and launched, which is the point:
the same fill wrote different amounts.

| fill | H100 NVL, 2026.1.0 | A100 PCIe, 2026.3.1, in a run with 4 GiB of other arrays and launches before it | A100, nothing else allocated | A100, next to an unused 4 GiB buffer |
|---|---|---|---|---|
| 4 MiB | 0 B | 117 % | 0 B | 0 B |
| 32 MiB | 19 % | 102 % | 46 % | 105 % |
| 1 GiB | 97.5 % | 98.4 % | | |

So read a kernel's DRAM writes as what reached DRAM while it ran, not as what it produced.

### What the view leaves out, and why

Each of these was a candidate; kernels with known answers showed that it does not count what
its name suggests, so it is not in the view. The descriptions are those of `ncu --query-metrics`
(identical in 2026.1.0 and 2026.3.1); the measurements are from collections of the probe kernels
(not in the repository).

- **L2 hits and misses.** `lts__t_sectors_srcunit_tex_op_read_lookup_miss` is "# of LTS sectors
  from unit L1TEX for reads that missed", and the Profiling Guide classifies a sector access as a
  hit "if the tag is present and the sector-data is present within the cache line". Measured: on
  the A100, reads 64 B or more apart gave misses equal to the lookups with the fetch-granularity
  limit at 32 B, twice the lookups at 64 B and four times at 128 B, so the count of misses
  exceeded the lookups, as if it counted the sectors a miss fetched. A miss in the partition the
  request reached first was not a DRAM read: under application replay the read of the table above
  had 68,000 L2 misses from L1 and read nothing from DRAM (H100 NVL). Write lookups were reported
  as hits whether or not the line could have been there. A hit rate built from these is not a
  share of reads L2 served.
- **The L2 counters of all sources.** `lts__t_sectors_op_read` is "# of LTS sectors for reads"
  from every source, and on parts with two L2 partitions the fabric between them is one ("The LTC
  fabric is the communication fabric for the L2 cache partitions"; the Profiling Guide's L2 table
  has an "L2 Fabric Total" row). A stream of `Float64` whose L1 sent 4,194,304 read sectors
  counted 6,290,873 L2 reads on the H100 NVL: 2,095,272 from the fabric, and 1,297 from no source
  this collection splits out, which are not explained.
- **An L2 hit rate.** The `:l2` preset's ratio is over all lookups, write lookups reported as hits
  (item 9 of [Reading the counters](@ref)); the view adds none, so it cannot disagree with that one.
- **L1 hits of stores and atomics.** The Profiling Guide's L1 table says "Atomics and reductions
  are passed through to the L2 cache", and L1 passed every store sector on as well: in a kernel
  whose local-store lookups hit L1 97 % of the time, all 8,634,368 store sectors reached L2 (A100
  PCIe, Nsight Compute 2026.3.1). A store's hit or miss says nothing about traffic.
- **The L1 sector and miss counters of loads.** On the A100 they skipped sectors of requests that
  share sectors (above); the requested sectors and the L1 hits give the same flow on all three
  cards.

### A step of a particle-in-cell code

One Float32 step of the 3D particle-in-cell case of the stress test that motivated this view, from
empty caches, summed over its 347 launches (323 of them load from global or local memory; the
other rows count all 347). The outputs of these runs are not in the repository.

| | H100 NVL, Nsight Compute 2026.1.0 | A100 PCIe, 2026.3.1 |
|---|---|---|
| requested loads (global + local) | 38.0 GiB | 38.0 GiB |
| of which L1 hits | 19.6 GiB | 19.7 GiB |
| L2 reads from L1 | 18.3 GiB | 18.3 GiB |
| L2 writes from L1 | 24.4 GiB | 24.5 GiB |
| DRAM read / written | 15.9 / 17.1 GiB | 15.8 / 20.2 GiB |
| replay passes per launch with `(:traffic, :caches)` | 5 | 6 |

The two columns differ in card and in tool version, so they do not isolate either. A second
collection of the same step on the H100 NVL, with the L1 sector counters added to these, gave the
same sums to within 0.3 %.

Its flux kernel with a private array requested 62.2 M sectors of local loads in one launch, of
which L1 served 99.4 %, and 56.0 M sectors of local stores, all of which reached L2: with its
global stores that is 3.0 GiB written to L2 and 2.6 GiB written to DRAM in one launch (A100). The
per-line table shows where those local accesses are; this view shows that they leave the SM.

### Limits of the cache view

- **NVIDIA only.** `cache_traffic` refuses an AMD collection. What AMD's counters offer was read,
  not run: a `rocprofv3 -L` listing of an MI350X (gfx950) has L1 (TCP) totals per direction and
  its requests to L2 by kind (`TCP_TCC_READ_REQ_sum`, `TCP_TCC_WRITE_REQ_sum`, the atomic ones),
  L2 (TCC) requests, hits and misses (`TCC_HIT_sum`, `TCC_MISS_sum`, "UC reads count as misses"),
  "Total number of 32B data sectors in read requests" (`TCC_READ_SECTORS`, and the write and
  atomic ones), and requests to memory in 32-byte units (`TCC_EA0_RDREQ_DRAM_32B`, "Number of
  32-byte TCC/EA read requests due to DRAM traffic, 1 64-byte request will be counted to 2,
  128-byte as 4", and `TCC_EA0_WRREQ_WRITE_DRAM_32B`, with atomic requests counted by other
  counters). The listing describes none of them as split by address space or per instruction.
  Whether they would add up to a chain like the one above was not examined.
- **Three cards, two tool versions.** sm_90 with Nsight Compute 2026.1.0 and 2026.3.1, sm_80
  with 2026.3.1. Other architectures and versions are not covered; the pass counts are the
  tool's grouping for these versions.
- **The checks are of the summed launches.** A deficit in one launch can hide an excess in
  another; build the view per launch (a traffic of one launch) to check each.
- **The fixture is one card.** The CPU suite runs the view on the H100 NVL capture; the hardware
  suite asserts the known answers on each card it runs on, and skips its measured half when NVML
  lists another compute process on the device (it reads that list every 0.2 s, which does not see
  a short-lived process or other engines' work).
