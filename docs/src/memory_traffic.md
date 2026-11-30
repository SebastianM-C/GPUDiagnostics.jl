# Memory traffic by cause

Local memory (NVIDIA) and scratch (AMD) are thread-private, but they are stored in device memory
and cached like global data, so every access costs what a global access costs. A kernel gets
there for one of three reasons, and each needs a different fix:

| cause | what the compiler did | typical fix |
|---|---|---|
| register spills | more values live at once than registers; the allocator stores some and reloads them | fewer live values: split the work into passes, recompute instead of keeping, a lighter element type |
| private arrays | a tuple, `MArray` or struct indexed at run time needs an address, and registers have none | make the index a compile-time constant: `ntuple(f, Val(N))`, `Base.Cartesian.@nexprs`, `@inline` small helpers, separate scalars for accumulators |
| call-ABI stack | a device function that was not inlined takes or returns an aggregate through the stack | `@inline`, or `CUDABackend(always_inline = true)` |

The kernel-level figures (`local_mem_bytes`, `scratch_bytes`, ptxas's `stack_frame_bytes` vs
`spill_store_bytes` in [`kernel_resources`](@ref)) say how big each part is. ptxas reports them
per function: `kernel_resources` gives the entry function's, and next to them the spill bytes of
the device functions that were not inlined (`callee_spill_*_bytes`) and of the exception path
(`exception_helper_spill_*_bytes`). The static views on this page say which instructions, which
source lines and which arrays, in every function of the kernel's code, without a profiler and
for any target the kernel can be cross-compiled to.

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
```

## The memory instructions of the machine code

[`instruction_mix`](@ref) gives every memory instruction an address space ([`MEMORY_SPACES`](@ref):
global, generic/flat, local/scratch, shared/LDS), a direction, a per-lane width and a spill flag,
and sums them per kernel and per loop over [`MEMORY_CLASSES`](@ref). Both vendors' listings mark
the spills the register allocator inserts:

| | local access | spill tag | source line |
|---|---|---|---|
| NVIDIA SASS (`nvdisasm`) | `LDL` / `STL` | `(*"SpillRefill"*)` after the operands | `--print-line-info-inline`: one `//## File "…", line N inlined at "…", line M` line per inlined frame before the instructions |
| AMD ISA (LLVM asm printer) | `scratch_*`; `buffer_* … s[0:3], s33` on targets without architected flat scratch (gfx90a, gfx10) | `; 8-byte Folded Spill` / `; 4-byte Folded Reload` comment | the comment of each `.loc`: `kernel.jl:25 @[ ntuple.jl:68 @[ … ] ]` |

So `local_load - spill_load` is the part the allocator did not tag: private arrays and the
call-ABI stack. The tags are the allocator's own account. On NVIDIA the tagged bytes of a listing
equal what `ptxas --verbose` prints for the entry function plus its out-of-line callees (checked
on a few kernels on sm_89 and sm_90), and the executed count on tagged instructions equals Nsight Compute's
`sass__inst_executed_register_spilling` (see [Measured counterpart](@ref)). The AMD tags have not
been checked against a counter.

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
escapes to, and the source stack of every access. `reasons` names the cause:

- `:dynamic_index` — some access uses a run-time offset; the array must stay addressable;
- `:escapes` — its address is passed to a call (a device function that was not inlined, `vprintf`
  for an exception message) or stored;
- `:memcpy` — it is copied as a block.

The IR list is the candidate set, not the result: the backend can still promote an alloca the IR
keeps. AMDGPU's PromoteAlloca turns small arrays into vector registers or LDS (a 16-element `Float32`
tuple read at a run-time index stays out of scratch on gfx942, a 64-element one does not; an LDS
promotion shows up as `shared_mem_bytes` without `@localmem`), and ptxas may keep a small local
array in registers. Compare an alloca's `bytes` with the local sites of the machine code and with
`kernel_resources`' `stack_frame_bytes` (NVIDIA) or `scratch_bytes` (AMD) to see which remain.

## Limits

- **Static counts are code, not execution.** The hot loop's breakdown is one pass through the loop
  (nested loops counted once); the whole-kernel counts include cold paths. A share of static
  instructions is not the share of executed ones: cold exception code dilutes it and loops
  concentrate it (`functions = !is_exception_helper` removes the exception functions, not the
  cold branches inside the kernel). Use the static view to classify and locate, and counters
  for how much (below).
- **A generic access can be local traffic.** A device function that receives a private aggregate
  by address reads it through generic instructions (SASS `LD`/`ST`): the instruction does not
  name the space, and the access goes to local memory when it runs. The static `local_*` counts
  leave these out. An [`IRAlloca`](@ref) whose `escapes` names a device function is the sign;
  `memory_sites(m; spaces = (:local, :generic))` then lists both.
- **In a very large function, untagged local accesses are not all arrays or call stack.** For a
  generated straight-line function of 64 unknowns ptxas used 32 to 40 registers and a 25 to 30 kB
  stack frame, and about half of the executed local accesses carried no spill tag although the
  function has no array and makes no call. Nsight Compute's spill counter does not count them
  either.
- **A spill's line is where the allocator put it.** A refill sits next to the use of the spilled
  value, which is near, not at, the cause; spill code the allocator places at block boundaries
  often carries line 0 and is listed as `(no line info)`.
- **Line tables name the instruction's line, not the array's.** ptxas files a local load under the
  operation that consumes it (`float.jl` for a `+`); `user_frame` usually lands on the right user
  line anyway. Pass `frame = first` to see the innermost frame, `frame = last` for the kernel's line.
- **Generic is what the ISA says.** SASS `LD`/`ST`/`ATOM`/`RED` are generic-address operations per the
  SASS documentation, AMD `flat_*` likewise; ptxas's predicated-off padding (`@!PT LDS RZ, [RZ]`) is
  not counted as an access.

## Measured counterpart

The static breakdown says what each access is and where it comes from. How often it runs is a
counter question. Nsight Compute answers it per kernel and per instruction, collected with
`hw_counter_command(...; metrics = [...])` (see [Hardware counters](hw_counters.md)):

| metric | counts |
|---|---|
| `sass__inst_executed_register_spilling` | executed spill stores and refills |
| `sass__inst_executed_local_loads` / `_local_stores`, `smsp__sass_inst_executed_op_local_ld` / `_st` | executed local loads and stores by the address space the access had when it ran: `LDL` / `STL` plus the generic `LD` / `ST` that went to local memory. The two families read the same in every kernel checked; the `_global_` ones count the generic accesses that went to global memory |
| `inst_executed`, `memory_type`, `memory_l2_theoretical_sectors_global` and `_ideal`, `memory_l2_theoretical_sectors_local` | the same per instruction address (`ncu --query-metrics-collection source` lists them): executed count per warp, run-time address space, sectors requested against the ideal number |

The per-instruction metrics collect for KernelAbstractions kernels, and Nsight Compute exports
them from the report with `ncu --import <name>.ncu-rep --page source --print-source sass --csv`.
An instruction's address minus the address of the kernel's first instruction is
`MemoryAccess.offset`, and listings recorded in a separate process had the same opcode at every
offset. GPUDiagnostics does not read that export yet.

Measured on an H100 NVL (sm_90, Nsight Compute 2026.1.0) for two kernels of the public
[ParticleMesh.jl](https://github.com/SebastianM-C/ParticleMesh.jl) counter study (commit
`a0911a7b`), as shares of instructions:

| kernel (`Dual{Float32,4}`) | static `LDL`/`STL` | executed `LDL`/`STL` | executed generic | executed local, as Nsight Compute counts it | executed tagged spills |
|---|---|---|---|---|---|
| 2D flux patch | 41.4 % | 63.1 % | 7.0 % | 70.1 % | 2.4 % |
| 3D push | 20.9 % | 11.2 % | 21.0 % | 32.0 % | 5.7 % |

In the first the difference between the static and the measured share is mostly execution
weighting, in the second it is the generic accesses of device functions that were not inlined.
In both, the executed count on the tagged instructions equalled the spill counter exactly.

rocprofv3's counter definitions (ROCm 7.x) list no scratch or spill counter for CDNA3, CDNA4 or
RDNA3 (read from the definitions, not checked on hardware), so on AMD the static view is so far
the only split between spills and private arrays.
