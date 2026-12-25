# ── Memory traffic by cause: the memory instructions of the machine code, and the IR's allocas ──
#
# Kernel-level counters say how much local memory a kernel touches; they do not say why. The
# compilers say it in the code they emit, and that is what this file reads:
#
# - every memory instruction of the disassembly gets an address space (global, generic/flat,
#   local/scratch, shared/LDS), a direction, a per-lane width, and whether the register
#   allocator emitted it as a SPILL. Both vendors tag spills in their listings: nvdisasm appends
#   `(*"SpillRefill"*)` to a spill LDL/STL, LLVM's AMDGPU asm printer comments
#   `; 8-byte Folded Spill` / `; 4-byte Folded Reload` on the scratch access. A local access
#   without the tag is a private array, a call-ABI stack slot or a copy of a kernel parameter
#   indexed at run time;
# - the source line of each one, from the line tables the default debug level already emits:
#   `nvdisasm --print-line-info-inline` prints the inlining chain before each instruction
#   (`//## File "./tuple.jl", line 34 inlined at "kernel.jl", line 25`), the AMDGPU asm printer
#   comments it after each `.loc` (`; tuple.jl:34 @[ kernel.jl:25 ]`);
# - in the optimized LLVM IR, every `alloca` that survived SROA: a thread-private array or
#   struct the middle end could not turn into registers, with the reason visible in its uses
#   (an access through a run-time index, an address passed to a call) and their source lines.
#   The backend may still promote one (AMDGPU's PromoteAlloca turns small arrays into vector
#   registers or LDS; ptxas can keep a local depot in registers), so the IR list is the
#   candidate set and the machine code's local accesses are what remains.

"""
    MEMORY_SPACES

Address spaces of the memory breakdown of [`instruction_mix`](@ref) (`:global`, `:generic`,
`:local`, `:shared`):

- `global` — device memory through a global-space instruction (SASS `LDG`/`STG`/`ATOMG`/`REDG`,
  `LDGSTS`, texture and surface ops; AMD `global_*`, `image_*`, `tbuffer_*`, and `buffer_*` that
  is not scratch);
- `generic` — a generic (flat) address resolved at run time (SASS `LD`/`ST`/`ATOM`/`RED`/`CAS`,
  which the SASS documentation describes as generic-memory operations; AMD `flat_*`);
- `local` — thread-private memory: NVIDIA local memory (`LDL`/`STL`), AMD scratch (`scratch_*`,
  and `buffer_*` through the scratch descriptor on targets without architected flat scratch,
  such as gfx90a). A `buffer_*` access is taken for scratch by its registers (the private segment
  descriptor `s[0:3]`, or the frame or stack pointer as offset): right for kernels compiled from
  Julia, which use no raw buffer intrinsics, and wrong for a hand-written buffer load through
  `s[0:3]`. Local memory is stored in device memory and goes through the same caches as global data;
- `shared` — shared memory / LDS (SASS `LDS`/`STS`/`ATOMS`/`LDSM`/`STSM`; AMD `ds_*` except the
  cross-lane `ds_swizzle`/`ds_permute`/`ds_bpermute`, which move no LDS data).
"""
const MEMORY_SPACES = (:global, :generic, :local, :shared)

"""
    MEMORY_CLASSES

Keys of a memory breakdown (`InstructionMix.memory`, `MixLoop.memory`): static instruction counts
`<space>_load`, `<space>_store`, `<space>_atomic` per [`MEMORY_SPACES`](@ref) (no `local_atomic`:
an atomic on private memory counts as `local_store`), `spill_load` / `spill_store` — the subset
of `local_load` / `local_store` the register allocator tagged as spills — and the per-lane bytes
of each load and store class (`<class>_bytes`: access width × instructions, a static size of the
code: how much one thread moves depends on which instructions run and how often).

`local_load` includes `spill_load`, so `local_load - spill_load` is the part the allocator did
not tag. It is private arrays and the call-ABI stack in ordinary kernels, with these limits:

- `spill_*` is zero when the listing carries no tag, which a kernel without spills and a
  disassembler that prints no annotations have in common. On NVIDIA, compare with the spill
  bytes of `ptxas --verbose` in [`kernel_resources`](@ref);
- only local spills are counted here. A kernel built with shared-memory spilling has tagged
  `LDS` / `STS`: those accesses have `spill = true` and stay in `shared_*`;
- the `generic_*` accesses of a device function that received a private aggregate by address
  are left out: the instruction does not name the space, and the access is local when it runs;
- in a very large function the allocator can keep values in stack slots without tagging the
  accesses, so the untagged part is then not only arrays and call stack.

Counts are static: code, not execution. A share of static instructions is not a share of
executed ones (cold exception paths dilute it, loops concentrate it): read the hot loop's
breakdown for the per-iteration figure, and counters for the measured one.
"""
const MEMORY_CLASSES = (:global_load, :global_store, :global_atomic, :generic_load, :generic_store, :generic_atomic,
    :local_load, :local_store, :spill_load, :spill_store, :shared_load, :shared_store, :shared_atomic,
    :global_load_bytes, :global_store_bytes, :generic_load_bytes, :generic_store_bytes,
    :local_load_bytes, :local_store_bytes, :spill_load_bytes, :spill_store_bytes,
    :shared_load_bytes, :shared_store_bytes)
const MemoryCounts = NamedTuple{MEMORY_CLASSES, NTuple{length(MEMORY_CLASSES), Int}}

"""    SourceFrame

One frame of a source stack: `(; file::String, line::Int)`. Stacks are innermost first: the
first frame is the function the instruction came from, the last the kernel itself."""
const SourceFrame = NamedTuple{(:file, :line), Tuple{String, Int}}

"""
    MemoryAccess

One memory instruction of a kernel's machine code, as listed in `InstructionMix.accesses`:
`opcode`, `space` (one of [`MEMORY_SPACES`](@ref)), `op` (`:load`, `:store`, `:atomic`),
`bytes` (access width per lane, from the mnemonic: nominal for AMD `image_*` and `tbuffer_*`,
whose width depends on the mask and the resource format), `spill` (the register allocator
emitted it as a spill or refill), `block` (label of its basic block), `hot_loop` (whether it lies in the mix's hot loop),
`stack` (its source stack, innermost first; empty when the listing carries no line
information for it), and where it sits in the listing:

- `offset` — the instruction's byte offset from the start of the kernel's code, as nvdisasm
  prints it (`/*0790*/`). A kernel and the device functions assembled out of line with it share
  one code section, so within a kernel the offset identifies the instruction (the listing of
  a module with several kernels would restart it per kernel; the package compiles one kernel
  per module). It is the address a profiler reports for the instruction minus the address of
  the kernel's first one. `missing` for AMD, whose listing is assembly text without addresses,
  and for an access outside the kernel's own code section when a listing gives the callees
  sections of their own (the printed offsets restart there);
- `function_name` — the function of the listing the instruction belongs to: the kernel's entry
  function, or a device function that was not inlined (`gpu_report_exception`, a `julia_…`
  callee), named as `ptxas --verbose` and the LLVM IR name it. Julia numbers a callee per
  compilation (`julia_f_2703`, `julia_f_3991`), so compare such names without the suffix.

Instructions in AMD atomic-expansion fallback blocks are not listed (see `atomic_fallback` in
[`MIX_CLASSES`](@ref)): that assumes the atomic's pointer is device memory, as it is for a
kernel's arrays. An atomic on a pointer that is private or LDS at run time executes them.
"""
struct MemoryAccess
    opcode::String
    space::Symbol
    op::Symbol
    bytes::Int
    spill::Bool
    block::String
    hot_loop::Bool
    stack::Vector{SourceFrame}
    offset::Union{Int, Missing}
    function_name::String
end

# What the parsers record per memory instruction, before the loop nest is known.
const _RawAccess = NamedTuple{(:opcode, :space, :op, :bytes, :spill, :stack, :offset),
    Tuple{String, Symbol, Symbol, Int, Bool, Vector{SourceFrame}, Union{Int, Missing}}}

# A label that starts a function of the listing, not a basic block: the entry (`_Z…:` and
# nvdisasm's `.text._Z…:` after it), a callee (`$<kernel>$<name>:` in SASS, `julia_…:` in AMD
# assembly). Block labels are `.L…` on both vendors.
_is_function_label(label::AbstractString) = !startswith(label, ".L") && !startswith(label, "%")
function _function_name(label::AbstractString)
    m = match(r"^\$.*\$([^$]+)$", label)          # `$<kernel>$<callee>`
    m === nothing || return String(m[1])
    return String(startswith(label, ".text.") ? chopprefix(label, ".text.") : label)
end

_zero_memory() = MemoryCounts(ntuple(_ -> 0, length(MEMORY_CLASSES)))
_add_memory(a::MemoryCounts, b::MemoryCounts) = MemoryCounts(ntuple(i -> a[i] + b[i], length(MEMORY_CLASSES)))

function _memory_counts(accesses)
    acc = Dict{Symbol, Int}()
    bump!(k, n) = (acc[k] = get(acc, k, 0) + n)
    for a in accesses
        op = a.space === :local && a.op === :atomic ? :store : a.op
        cls = Symbol(a.space, :_, op)
        bump!(cls, 1)
        op === :atomic || bump!(Symbol(cls, :_bytes), a.bytes)
        if a.spill && a.space === :local
            s = Symbol(:spill_, op)
            bump!(s, 1)
            bump!(Symbol(s, :_bytes), a.bytes)
        end
    end
    return MemoryCounts(ntuple(i -> get(acc, MEMORY_CLASSES[i], 0), length(MEMORY_CLASSES)))
end

# ── SASS ────────────────────────────────────────────────────────────────────────────────────

const _SASS_SPACE = Dict(
    "LDL" => (:local, :load), "STL" => (:local, :store),
    "LDG" => (:global, :load), "STG" => (:global, :store), "ATOMG" => (:global, :atomic), "REDG" => (:global, :atomic),
    "LDGSTS" => (:global, :load),   # global → shared asynchronous copy: the device-memory side
    "TEX" => (:global, :load), "TLD" => (:global, :load), "TLD4" => (:global, :load), "TXD" => (:global, :load),
    "SULD" => (:global, :load), "SUST" => (:global, :store), "SUATOM" => (:global, :atomic), "SURED" => (:global, :atomic),
    "LD" => (:generic, :load), "LDU" => (:generic, :load), "ST" => (:generic, :store),
    "ATOM" => (:generic, :atomic), "RED" => (:generic, :atomic), "CAS" => (:generic, :atomic),
    "LDS" => (:shared, :load), "LDSM" => (:shared, :load), "STS" => (:shared, :store), "STSM" => (:shared, :store),
    "ATOMS" => (:shared, :atomic),
)

# Per-lane width of a SASS memory opcode from its modifiers: `.64`, `.128`, `.U8`/`.S8`,
# `.U16`/`.S16`, a 64-bit atomic type; 32 bits otherwise.
function _sass_width(op::AbstractString)
    toks = split(op, '.')
    if toks[1] in ("LDSM", "STSM")   # ldmatrix / stmatrix: one 32-bit register per thread and matrix, `.M88.4` = 4 matrices
        n = tryparse(Int, toks[end])
        return 4 * (n in (2, 4) ? n : 1)
    end
    for t in Iterators.drop(toks, 1)
        t == "256" && return 32
        t == "128" && return 16
        t in ("64", "F64", "U64", "S64") && return 8
        t in ("U16", "S16") && return 2
        t in ("U8", "S8") && return 1
    end
    return 4
end

function _sass_access(op::AbstractString, operands::AbstractString, stack, offset)
    sp = get(_SASS_SPACE, split(op, '.'; limit = 2)[1], nothing)
    sp === nothing && return nothing
    return _RawAccess((String(op), sp[1], sp[2], _sass_width(op), occursin("SpillRefill", operands), stack, offset))
end

# `//## File "./tuple.jl", line 34 inlined at "/k.jl", line 25` → the frame before "inlined at"
const _SASS_LINE = r"^\s*//##\s*File\s+\"([^\"]*)\",\s*line\s+(\d+)"

# ── AMD ─────────────────────────────────────────────────────────────────────────────────────

const _AMD_SPILL_TAG = r";\s*\d+-byte (?:Folded )?(?:Spill|Reload)"
# `buffer_* … s[0:3], s33`: the private segment buffer descriptor (s[0:3] in the kernel ABI, or
# a copy) with the frame (s33) or stack (s32) pointer as offset — how targets without
# architected flat scratch (gfx90a, gfx10) address scratch
const _AMD_SCRATCH_BUFFER = r"s\[\d+:\d+\],\s*s3[23]\b|s\[0:3\]"
const _AMD_WIDTHS = Dict("dwordx4" => 16, "b128" => 16, "dwordx3" => 12, "b96" => 12, "dwordx2" => 8, "b64" => 8,
    "x2" => 8, "f64" => 8, "u64" => 8, "i64" => 8, "dword" => 4, "b32" => 4, "f32" => 4, "u32" => 4, "i32" => 4,
    "ushort" => 2, "sshort" => 2, "short" => 2, "u16" => 2, "i16" => 2, "b16" => 2, "f16" => 2,   # not `d16`: that names the destination half
    "ubyte" => 1, "sbyte" => 1, "byte" => 1, "u8" => 1, "i8" => 1, "b8" => 1)

function _amd_width(op::AbstractString)
    toks = split(op, '_')
    w = 4
    for t in Iterators.reverse(toks)   # the type suffix comes last: global_load_dwordx2, ds_read2_b64
        haskey(_AMD_WIDTHS, t) && (w = _AMD_WIDTHS[t]; break)
    end
    any(t -> startswith(t, "read2") || startswith(t, "write2") || t == "2addr", toks) && (w *= 2)   # ds_read2_b64, ds_load_2addr_b32
    return w
end

function _amd_access(op::AbstractString, rest::AbstractString, stack; buffer_scratch::Bool = true)
    spill = occursin(_AMD_SPILL_TAG, rest)
    operands = split(rest, ';'; limit = 2)[1]
    space = if startswith(op, "scratch_")
        :local
    elseif startswith(op, "buffer_")
        # a target with architected flat scratch never addresses scratch through a buffer
        spill || (buffer_scratch && occursin(_AMD_SCRATCH_BUFFER, operands)) ? :local : :global
    elseif startswith(op, "global_") || startswith(op, "image_") || startswith(op, "tbuffer_")
        :global
    elseif startswith(op, "flat_")
        :generic
    elseif startswith(op, "ds_")
        occursin(r"^ds_(swizzle|permute|bpermute|nop|gws|append|consume|ordered)", op) && return nothing
        :shared
    else
        return nothing
    end
    kind = if occursin("atomic", op)
        :atomic
    elseif occursin(r"_(load|read|sample|gather)", op)
        :load
    elseif occursin(r"_(store|write)", op)
        :store
    elseif space === :shared
        :atomic   # ds_add_u32, ds_cmpst_b64, ds_max_f64, … operate in place
    else
        return nothing   # cache maintenance: buffer_wbl2, buffer_inv, global_wb, …
    end
    return _RawAccess((String(op), space, kind, _amd_width(op), spill && space === :local, stack, missing))
end

# `.loc 14 7 0 is_stmt 1 ; /k.jl:25 @[ ntuple.jl:68 @[ … ] ]` — the comment is the inlining
# chain, innermost first. Line 0 is compiler-generated code: no source line.
const _AMD_LOC = r"^\s*\.loc\s+(\d+)\s+(\d+)\s+\d+[^;]*(?:;\s*(.*))?$"
# `.file 3 "/dir" "k.jl"` / `.file 3 "/src/k.jl"`: the file table a `.loc` without a comment refers to
const _AMD_FILE = r"^\s*\.file\s+(\d+)\s+(?:\"([^\"]*)\"\s+)?\"([^\"]*)\""
function _amd_loc_stack(line_no::Int, comment, file = nothing)
    line_no == 0 && return SourceFrame[]
    # without the printer's comment only the instruction's own file and line are known
    comment === nothing && return file === nothing ? SourceFrame[] : [SourceFrame((String(file), line_no))]
    frames = SourceFrame[]
    for part in split(comment, "@[")
        s = strip(replace(part, r"[\s\]]+$" => ""))        # the closing brackets of the chain, not brackets in a path
        m = match(r"^(.*?):(\d+)(?::\d+)?$", s)
        m === nothing && continue
        push!(frames, SourceFrame((String(m[1]), parse(Int, m[2]))))
    end
    (isempty(frames) || frames[1].line == 0) && return SourceFrame[]
    return frames
end

# ── Source sites ────────────────────────────────────────────────────────────────────────────

# Julia's own sources appear without a directory (`float.jl` in LLVM and AMD listings,
# `./float.jl` in nvdisasm's) or, on newer versions, under the installation's `…/share/julia/base/`;
# `none`/`julia` for generated code; stdlib and registered packages live under `…/stdlib/…` and `…/packages/…`.
_library_file(f::AbstractString) = dirname(f) in ("", ".") || f in ("none", "julia") ||
    occursin(r"[/\\](packages|stdlib)[/\\]|(^|[/\\])share[/\\]julia[/\\](base|Compiler|JuliaSyntax)[/\\]", f)

"""
    user_frame(stack) -> Union{SourceFrame, Nothing}

The default source site of [`memory_sites`](@ref) and [`IRAlloca`](@ref) reports: the innermost
frame of `stack` that is not in Julia's own sources, its standard library or a package
installed under a depot's `packages/` directory (a `dev`ed package counts as user code; the test
is the path alone, so any `…/packages/…` or `…/stdlib/…` directory counts as installed), so a
tuple read inlined from `Base.getindex` is attributed to the line that indexes the tuple, and
a `ForwardDiff` multiply to the line that multiplies. Falls back to the outermost frame (the
kernel itself) and returns `nothing` for an empty stack. Pass `first` (innermost frame) or `last`
(the kernel's own line) instead where that heuristic does not fit.
"""
function user_frame(stack::AbstractVector)
    isempty(stack) && return nothing
    i = findfirst(f -> !_library_file(f.file), stack)
    return i === nothing ? last(stack) : stack[i]
end

# The exception methods of GPUCompiler's runtime interface, by the LLVM names it gives them
# (`gpu_<name>`, the same for every backend).
const _RUNTIME_EXCEPTION_HELPERS = ("gpu_signal_exception", "gpu_report_exception", "gpu_report_exception_name",
    "gpu_report_exception_frame", "gpu_report_oom")

"""
    is_exception_helper(function_name) -> Bool

Whether a function of a kernel's code is on its exception path, judged by its name: one of the
runtime's exception methods (`gpu_report_exception`, `gpu_signal_exception`,
`gpu_report_exception_name`, `gpu_report_exception_frame`, `gpu_report_oom`, which never run in
a correct kernel) or a Julia function compiled out of line whose name starts with `throw_`
(`julia_throw_boundserror_1537`). The second part is a naming convention, not a guarantee: a
function of yours called `throw_…` matches too. Use it on [`MemoryAccess`](@ref)`.function_name`, or negated
as the `functions` filter of [`memory_sites`](@ref).
"""
is_exception_helper(name::AbstractString) = name in _RUNTIME_EXCEPTION_HELPERS || occursin(r"^julia_+throw_", name)

_site_string(f::Nothing) = "(no line info)"
_site_string(f) = string(f.file, ":", f.line)

# One row of the static site table. A fixed type, so a table without rows has the columns of one with rows.
const _StaticSiteRow = @NamedTuple{site::String, file::Union{Missing, String}, line::Union{Missing, Int}, accesses::Int,
    loads::Int, stores::Int, atomics::Int, spills::Int, bytes::Int, hot_loop::Int, spaces::Vector{Symbol},
    opcodes::Vector{String}, stack::Vector{SourceFrame}}

"""
    memory_sites(mix; spaces = (:local,), frame = user_frame, hot_loop = false, functions = Returns(true)) -> Vector{<:NamedTuple}

The memory instructions of a static instruction mix ([`instruction_mix`](@ref) /
[`kernel_instruction_mix`](@ref)) in `spaces` (any of [`MEMORY_SPACES`](@ref)), grouped by
source site: `frame(access.stack)` (default [`user_frame`](@ref)). One row per site, as a
vector of named tuples (a Tables.jl table), ordered by hot-loop accesses, then by accesses. The
rows have one type whatever they hold, so a table without rows has the same columns:

- `site` (`"file:line"`, `"(no line info)"` for instructions without a line), `file`, `line`;
- `accesses`, `loads`, `stores`, `atomics`, `spills` (the accesses the register allocator
  tagged), `bytes` (access width × instructions of the loads and stores), `hot_loop` (accesses
  inside the hot loop) — static instruction counts;
- `spaces` and `opcodes` of the site's instructions, and `stack`, the full source stack of its
  first instruction.

`hot_loop = true` keeps only the instructions inside the hot loop. With the default spaces this
answers "which lines put data in local memory, and is it spills or a private array": a site
whose accesses are all spills is where the register allocator ran out (the line names the use
of a spilled value, which is near, not at, the cause); a site without spills is a private
array or stack slot, and [`IRAlloca`](@ref) in `kernel_ir_mix(…).allocas` lists the candidates
and why each stayed in memory. Only the source line connects an alloca to a machine access:
two arrays used on one line are not told apart.
When an alloca `escapes` to a device function, that function reads it through generic accesses,
which are local traffic too. `spaces = (:local, :generic)` lists the generic accesses next to
the local ones; it does not tell which of them go to the escaped array.

`frame` is called on the stacks that have frames; an access without line information is always
the `(no line info)` row.

`functions` is a predicate on the name of the function an instruction is in
(`MemoryAccess.function_name`); the default keeps every function, so the rows add up to the
mix's `memory` counts. `functions = !is_exception_helper` drops the code of the exception path
(see [`is_exception_helper`](@ref)), which never runs in a correct kernel.
"""
function memory_sites(mix; spaces = (:local,), frame = user_frame, hot_loop::Bool = false, functions = Returns(true))
    spaces = spaces isa Union{Symbol, AbstractString} ? (Symbol(spaces),) : Tuple(Symbol.(spaces))
    all(s -> s in MEMORY_SPACES, spaces) || throw(ArgumentError("spaces must be among $(MEMORY_SPACES), got $spaces"))
    groups = Dict{String, Vector{MemoryAccess}}()
    order = String[]
    frames = Dict{String, Any}()
    for a in mix.accesses
        a.space in spaces || continue
        hot_loop && !a.hot_loop && continue
        functions(a.function_name) || continue
        f = isempty(a.stack) ? nothing : frame(a.stack)
        k = _site_string(f)
        haskey(groups, k) || (push!(order, k); groups[k] = MemoryAccess[]; frames[k] = f)
        push!(groups[k], a)
    end
    rows = convert(Vector{_StaticSiteRow}, map(order) do k
        as = groups[k]
        f = frames[k]
        (; site = k, file = f === nothing ? missing : String(f.file), line = f === nothing ? missing : Int(f.line),
            accesses = length(as), loads = count(a -> a.op === :load, as), stores = count(a -> a.op === :store, as),
            atomics = count(a -> a.op === :atomic, as), spills = count(a -> a.spill, as),
            bytes = sum(a -> a.op === :atomic ? 0 : a.bytes, as), hot_loop = count(a -> a.hot_loop, as),
            spaces = unique!([a.space for a in as]), opcodes = unique!([a.opcode for a in as]), stack = copy(first(as).stack))
    end)
    sort!(rows; by = r -> (-r.hot_loop, -r.accesses))
    return rows
end

# ── LLVM IR: allocas that survived the middle end ──────────────────────────────────────────

"""
    IRAlloca

A thread-private allocation left in the optimized LLVM IR (listed in `IRMix.allocas`, see
[`kernel_ir_mix`](@ref)): memory the middle end could not turn into registers. Fields:

- `function_name`, `name` (the IR value name — Julia names a tuple or struct temporary after its
  type, `new::Tuple`, `new::NamedTuple`), `type` (the allocated LLVM type, e.g. `[16 x float]`),
  `bytes` (its allocation size; `missing` for a run-time element count), `addrspace`;
- `loads`, `stores`, `atomics`, `memcpys` (memcpy/memmove/memset on it) — static counts of the
  accesses reached through its address (GEPs, casts, phis and selects followed);
- `dynamic_loads`, `dynamic_stores` — the subset through an address the walk cannot reduce to a
  constant offset (a GEP with a run-time index, a phi or select between different pointers);
- `escapes` — where the address is handed on: called functions (`vprintf` for an exception
  message, a device function that was not inlined; whether the callee keeps the address is not
  examined), `"store"` / `"atomicrmw"` / `"cmpxchg"` (the address itself is written to memory),
  `"ptrtoint"`;
- `reasons` — why it is in memory, from the above: `:dynamic_index` (some access uses a run-time
  index: registers have no addresses, so the array must live in addressable memory),
  `:escapes` (its address is passed on), `:memcpy` (copied as a block); empty when every access
  has a constant offset (an aggregate too large for SROA, or type-punned);
- `sites` — every access as `(; op, dynamic, stack)` with its source stack, innermost first;
  `op` is `:load`, `:store`, `:atomic`, `:memcpy` or `:call` (the address passed to a function).

The backend can still promote an alloca the IR keeps (AMDGPU's PromoteAlloca turns small
arrays into vector registers or LDS — see `shared_mem_bytes` in [`KernelResources`](@ref);
ptxas can keep a small local array in registers): compare `bytes` with the machine code's
`local_load`/`local_store` sites and `kernel_resources` (`stack_frame_bytes` on NVIDIA,
`scratch_bytes` on AMD) to see which ones remain.
"""
struct IRAlloca
    function_name::String
    name::String
    type::String
    bytes::Union{Missing, Int}
    addrspace::Int
    loads::Int
    stores::Int
    atomics::Int
    memcpys::Int
    dynamic_loads::Int
    dynamic_stores::Int
    escapes::Vector{String}
    reasons::Vector{Symbol}
    sites::Vector{NamedTuple{(:op, :dynamic, :stack), Tuple{Symbol, Bool, Vector{SourceFrame}}}}
end

Base.show(io::IO, a::IRAlloca) = print(io, "IRAlloca(", isempty(a.name) ? "(unnamed)" : a.name, " :: ", a.type, ", ", _fmt_bytes(a.bytes), ", ",
    isempty(a.reasons) ? "constant offsets only" : join(a.reasons, ", "), ")")
_fmt_bytes(b) = ismissing(b) ? "? B" : string(b, " B")

# The source stack of an instruction's debug location, innermost first (empty without one or for
# line 0). Plain LLVM-C calls, available across the LLVM.jl versions the extensions load.
function _ir_stack(L::Module, inst)
    API = L.API
    loc = API.LLVMInstructionGetDebugLoc(inst)
    frames = SourceFrame[]
    while loc != C_NULL
        line = Int(API.LLVMDILocationGetLine(loc))
        scope = API.LLVMDILocationGetScope(loc)
        file = scope == C_NULL ? C_NULL : API.LLVMDIScopeGetFile(scope)
        name = "?"
        if file != C_NULL
            len = Ref{Cuint}(0)
            p = API.LLVMDIFileGetFilename(file, len)
            p == C_NULL || (name = unsafe_string(convert(Ptr{UInt8}, p), len[]))
            # a relative file name with a real directory: Julia's own files have "." and stay bare
            p = API.LLVMDIFileGetDirectory(file, len)
            dir = p == C_NULL ? "" : unsafe_string(convert(Ptr{UInt8}, p), len[])
            isabspath(name) || dir in ("", ".") || (name = joinpath(dir, name))
        end
        push!(frames, SourceFrame((name, line)))
        loc = API.LLVMDILocationGetInlinedAt(loc)
    end
    (isempty(frames) || frames[1].line == 0) && return SourceFrame[]
    return frames
end

_ref(v) = getfield(v, :ref)
# A named struct prints as its definition (`%printf_args = type { ptr, i32 }`): name it instead.
function _type_string(L::Module, ty)
    if ty isa L.StructType
        n = try L.name(ty) catch; nothing end    # `nothing` for a literal (anonymous) struct
        n === nothing || isempty(n) || return "%" * n
    end
    return string(ty)
end

# Walk an LLVM module (`L` = the LLVM.jl module binding) → the allocas of its defined functions.
function _ir_allocas(L::Module, mod)
    API = L.API
    dl = L.datalayout(mod)
    out = IRAlloca[]
    memops = ("llvm.memcpy", "llvm.memmove", "llvm.memset")
    for f in L.functions(mod)
        L.isdeclaration(f) && continue
        for bb in L.blocks(f), inst in L.instructions(bb)
            L.opcode(inst) == API.LLVMAlloca || continue
            ty = isdefined(L, :allocated_type) ? L.allocated_type(inst) : L.LLVMType(API.LLVMGetAllocatedType(inst))
            n = first(L.operands(inst))
            bytes = if n isa L.ConstantInt      # the element count is unsigned; a product that overflows is unknown
                count = API.LLVMConstIntGetZExtValue(n)
                size, overflow = Base.Checked.mul_with_overflow(UInt64(API.LLVMABISizeOfType(dl, ty)), UInt64(count))
                overflow || size > typemax(Int) ? missing : Int(size)
            else
                missing
            end
            loads = stores = atomics = memcpys = dyn_loads = dyn_stores = 0
            escapes = String[]
            sites = NamedTuple{(:op, :dynamic, :stack), Tuple{Symbol, Bool, Vector{SourceFrame}}}[]
            seen = Set{UInt}()                       # pointers derived from the alloca
            visited = Set{Tuple{UInt, UInt}}()       # (user, pointer): a user is examined once per pointer, whatever its operand count
            # block operations and calls: one site per instruction, through a run-time offset if any of
            # the pointers that reach it is (source and destination may both derive from the alloca)
            pending = Dict{UInt, Tuple{Symbol, Bool, Any}}()
            pend!(u, op, dynamic) = (k = UInt(_ref(u)); pending[k] = (op, dynamic || get(pending, k, (op, false, u))[2], u))
            site(op, dynamic, u) = push!(sites, (; op, dynamic, stack = _ir_stack(L, u)))
            work = Tuple{Any, Bool}[(inst, false)]
            while !isempty(work)
                v, dynamic = pop!(work)
                key = UInt(_ref(v))
                key in seen && continue
                push!(seen, key)
                for use in L.uses(v)
                    u = L.user(use)
                    u isa L.Instruction || continue
                    ukey = UInt(_ref(u))
                    (ukey, key) in visited && continue
                    push!(visited, (ukey, key))
                    op = L.opcode(u)
                    ops = L.operands(u)
                    is(i) = _ref(ops[i]) == _ref(v)
                    if op == API.LLVMGetElementPtr
                        constant = all(x -> x isa L.ConstantInt, Iterators.drop(ops, 1))
                        push!(work, (u, dynamic || !constant))
                    elseif op in (API.LLVMBitCast, API.LLVMAddrSpaceCast)
                        push!(work, (u, dynamic))
                    elseif op == API.LLVMPHI                     # every incoming value this pointer: still a known offset
                        push!(work, (u, dynamic || !all(is, eachindex(ops))))
                    elseif op == API.LLVMSelect                  # select <cond>, <a>, <b>
                        push!(work, (u, dynamic || !(is(2) && is(3))))
                    elseif op == API.LLVMLoad
                        loads += 1; dyn_loads += dynamic
                        site(:load, dynamic, u)
                    elseif op == API.LLVMStore                   # store <value>, ptr <address>
                        if is(2)
                            stores += 1; dyn_stores += dynamic
                            site(:store, dynamic, u)
                        end
                        is(1) && push!(escapes, "store")         # the address itself is stored
                    elseif op == API.LLVMAtomicRMW || op == API.LLVMAtomicCmpXchg   # the address is the first operand
                        if is(1)
                            atomics += 1
                            site(:atomic, dynamic, u)
                        end
                        any(is, 2:length(ops)) && push!(escapes, op == API.LLVMAtomicRMW ? "atomicrmw" : "cmpxchg")
                    elseif op == API.LLVMCall
                        callee = L.called_operand(u)
                        name = callee isa L.Function ? L.name(callee) : "(indirect call)"
                        if startswith(name, "llvm.lifetime.") || startswith(name, "llvm.assume") ||
                                startswith(name, "llvm.dbg.") || startswith(name, "llvm.invariant.")
                            continue
                        elseif any(p -> startswith(name, p), memops)
                            pend!(u, :memcpy, dynamic)
                        else
                            push!(escapes, name)
                            pend!(u, :call, dynamic)
                        end
                    elseif op == API.LLVMPtrToInt
                        push!(escapes, "ptrtoint")
                    elseif op == API.LLVMICmp
                        continue
                    else
                        push!(escapes, lowercase(string(op)))
                    end
                end
            end
            for (op, dynamic, u) in sort!(collect(values(pending)); by = x -> UInt(_ref(x[3])))
                op === :memcpy && (memcpys += 1)
                site(op, dynamic, u)
            end
            unique!(escapes)
            reasons = Symbol[]
            (dyn_loads + dyn_stores > 0 || any(s -> s.dynamic, sites)) && push!(reasons, :dynamic_index)
            isempty(escapes) || push!(reasons, :escapes)
            memcpys > 0 && push!(reasons, :memcpy)
            push!(out, IRAlloca(L.name(f), L.name(inst), _type_string(L, ty), bytes, L.addrspace(L.value_type(inst)),
                loads, stores, atomics, memcpys, dyn_loads, dyn_stores, escapes, reasons, sites))
        end
    end
    return out
end
