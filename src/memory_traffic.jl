# ── Measured memory traffic: the static breakdown joined with per-instruction counters ───────
#
# `instruction_mix` says what every memory instruction of a kernel is (address space, spill tag,
# source stack, function); `hw_counter_instructions` says how often every instruction ran and
# what it asked of the memory system. Both describe the same code, so they join on the
# instruction's offset. The join refuses a profile of other code: the listing comes from a
# compilation in this process, the profile from the process that ran under the profiler.

"""
    TRAFFIC_CLASSES

Keys of `MemoryTraffic.memory`: executed (warp-level) memory instructions by the address space
the access had when it ran. An instruction counts at every execution of a warp, except one whose
predicate was never true in any thread: it accessed nothing, and the hardware counters
(`smsp__sass_inst_executed_op_local_st` and its siblings) do not count it either.

- `global_load`, `global_store`, `global_atomic`, `shared_load`, `shared_store`, `shared_atomic`;
- `local_load`, `local_store` — every access that went to local memory, and three subsets of it:
  `spill_load` / `spill_store` (the instructions the register allocator tagged; the tool's
  `sass__inst_executed_register_spilling` also counts a tagged instruction whose predicate was
  never true, and spills to shared memory) and
  `local_generic_load` / `local_generic_store` (generic instructions that went to local memory:
  a device function reading an aggregate it was handed by address);
- `generic_load`, `generic_store`, `generic_atomic` — generic accesses the profile does not
  resolve to a space: instructions that never ran, or every generic access of a collection
  without `memory_type` whose sectors do not settle it.
"""
const TRAFFIC_CLASSES = (:global_load, :global_store, :global_atomic, :local_load, :local_store, :spill_load, :spill_store,
    :local_generic_load, :local_generic_store, :shared_load, :shared_store, :shared_atomic,
    :generic_load, :generic_store, :generic_atomic)
const TrafficCounts = NamedTuple{TRAFFIC_CLASSES, NTuple{length(TRAFFIC_CLASSES), Int}}

"""
    MeasuredAccess

One memory instruction of a kernel with what the profiler measured at it:

- `access` — the static [`MemoryAccess`](@ref) (opcode, static space, spill tag, source stack,
  function, offset);
- `executed` — warp-level executions, whatever the predicate; `thread_executed` — executions by
  threads whose predicate was true (`missing` when `thread_inst_executed_true` was not
  collected). `executed > 0` with `thread_executed == 0` is an instruction that was reached and
  accessed nothing;
- `space` — the address space the access had when it ran, which resolves a generic access; the
  static space when the instruction never ran or the profiler named none;
- `bytes` — `thread_executed` × the access width (the profiler's `memory_access_size_type`, or
  the width of the opcode); `missing` without `thread_executed`;
- `sectors`, `sectors_ideal` — the 32-byte sectors the instruction's global accesses asked for
  and the number they would have asked for with the participating threads in consecutive memory
  (`memory_l2_theoretical_sectors_global` and `_ideal`: 4 per full warp for aligned 32-bit data);
  `local_sectors` — the same for local accesses. These are the tool's theoretical counts: what
  the accesses address, not what reached the L2 cache or DRAM;
- `samples` — periodic samples of the program counter taken at the instruction
  (`smsp__pcsamp_sample_count`), in any state of the warp.

A measured field is `missing` when its metric was not collected, and the sector fields also
where they do not apply (the global sectors of a local access).
"""
struct MeasuredAccess
    access::MemoryAccess
    executed::Int
    thread_executed::Union{Missing, Int}
    space::Symbol
    bytes::Union{Missing, Int}
    sectors::Union{Missing, Int}
    sectors_ideal::Union{Missing, Int}
    local_sectors::Union{Missing, Int}
    samples::Union{Missing, Int}
end

# Executions in which the instruction accessed memory, as far as the profile says: none when
# no thread's predicate was ever true. (An instruction whose predicate was true in some
# executions and false for every thread in others counts all of them: the profile has no
# warp-level predicated count per instruction.)
_accesses_made(m::MeasuredAccess) = isequal(m.thread_executed, 0) ? 0 : m.executed

"""
    MemoryTraffic

Result of [`memory_traffic`](@ref): the memory instructions of a kernel with their measured
weights. `kernel` (the profiler's name for it), `launches` (profiled launches summed),
`executed` (warp-level executions of ALL instructions of the kernel: the denominator of a
share), `samples` (all samples of the kernel, memory instruction or not; `missing` when none
were collected), `accesses` (a [`MeasuredAccess`](@ref) per memory instruction, in listing
order), `memory` (executed counts over [`TRAFFIC_CLASSES`](@ref)), `unclassified` (executions
of instructions the profiler labels as memory accesses and the listing's classifier does not
know: 0 unless the kernel has an instruction outside the classifier's table) and `line_info`.
[`memory_sites`](@ref) groups it by source line.
"""
struct MemoryTraffic
    kernel::String
    launches::Int
    executed::Int
    samples::Union{Missing, Int}
    accesses::Vector{MeasuredAccess}
    memory::TrafficCounts
    unclassified::Int
    line_info::Bool
end

Base.show(io::IO, t::MemoryTraffic) = print(io, "MemoryTraffic(", first(split(t.kernel, '(')), ": ", t.executed,
    " executed, local ", t.memory.local_load + t.memory.local_store, " (spills ", t.memory.spill_load + t.memory.spill_store,
    ", through generic ", t.memory.local_generic_load + t.memory.local_generic_store, "), global ",
    t.memory.global_load + t.memory.global_store + t.memory.global_atomic,
    t.unclassified == 0 ? "" : string(", unclassified ", t.unclassified), ")")

_is_sass_memory(op::AbstractString) = haskey(_SASS_SPACE, split(op, '.'; limit = 2)[1])

# Why `ic` is not a profile of the code `mix` lists, or `nothing` when it is: the same number of
# instructions, the same predicate and opcode at every offset, and the same operands on every
# memory instruction. Operands of other instructions are not compared: the disassembler and the
# profiler print branch targets and annotations differently (`_sass_operand_key` removes what
# was seen to differ, on memory instructions that is the spill tag and `.reuse`).
function _traffic_mismatch(mix, ic::InstructionCounters)
    mix.vendor === :nvidia || return "per-instruction counters are Nsight Compute's: the mix is a $(mix.vendor) listing"
    mix.total == length(ic) || return "the listing has $(mix.total) instructions, the profile $(length(ic))"
    any(a -> ismissing(a.offset), mix.accesses) && return "the listing's accesses carry no offsets (more than one code section)"
    listing = split(mix.code, '\n')
    profile = _profile_code(ic.offsets, ic.instructions)
    length(listing) == length(profile) || return "the listing has $(length(listing)) instructions, the profile $(length(profile))"
    for (l, p) in zip(listing, profile)
        l == p && continue
        lo, lpred, lop, lrest = split(l, '\t'; limit = 4)
        po, ppred, pop, prest = split(p, '\t'; limit = 4)
        (lo, lpred, lop) == (po, ppred, pop) && !_is_sass_memory(lop) && continue
        text(o, pred, op, rest) = string("`", isempty(pred) ? "" : pred * " ", op, isempty(rest) ? "" : " " * rest, "` at 0x", o)
        return "the listing has $(text(lo, lpred, lop, lrest)) where the profile has $(text(po, ppred, pop, prest))"
    end
    return nothing
end

_count(x) = ismissing(x) ? missing : Int(x)
# The address space of an access when it ran: the profiler's label; without one, the static
# space, and for a generic instruction the space of the only sector column that counted.
function _measured_space(label::AbstractString, static::Symbol, sectors, local_sectors)
    l = lowercase(label)
    l == "global" && return :global
    l == "local" && return :local
    l == "shared" && return :shared
    static === :generic || return static
    g, loc = coalesce(sectors, 0) > 0, coalesce(local_sectors, 0) > 0
    return loc && !g ? :local : g && !loc ? :global : :generic
end

"""
    memory_traffic(mix, ic::InstructionCounters) -> MemoryTraffic
    memory_traffic(mix, ics::AbstractVector{InstructionCounters}) -> MemoryTraffic

Join the static memory breakdown of a kernel ([`instruction_mix`](@ref) /
[`kernel_instruction_mix`](@ref)) with the per-instruction counters of a collection
([`hw_counter_instructions`](@ref)) on the instruction offset: every [`MemoryAccess`](@ref)
gets its executed count, the address space it had when it ran, its sectors and its samples.
NVIDIA only.

The two inputs come from different processes, so the join first holds one against the other:
the same number of instructions, the same predicate and opcode at every offset, the same
operands on every memory instruction. It throws an `ArgumentError` otherwise (another
specialization of the kernel, another target, another package version). That is a check of
the code's shape, not of every byte: operands of other instructions are not compared, so two
builds that differ only in a constant or a branch target pass, with every access at the same
place. Given the whole collection, it picks the one kernel that passes, which spares matching
names: the profiler prints a demangled signature, the recorded kernel a Julia name. More than
one passing entry (two launches kept apart by [`hw_counter_instructions`](@ref) because an
access went to different address spaces) is an error that names them: join each.

The collection needs `inst_executed` with a value on every memory instruction.
`thread_inst_executed_true` lets the class totals leave out an instruction whose predicate
was never true, as the hardware counters do; `memory_type` resolves generic accesses.

```julia
m = kernel_instruction_mix(backend, ck)                       # this process
ics = hw_counter_instructions("prof/step_source.csv")         # the profiled run
t = memory_traffic(m, ics)
t.memory.local_load / t.executed                              # executed share, not a static one
memory_sites(t; spaces = (:local, :global))                   # per source line, with measured weights
```
"""
function memory_traffic(mix, ic::InstructionCounters)
    why = _traffic_mismatch(mix, ic)
    why === nothing || throw(ArgumentError("memory_traffic: the profile of $(first(split(ic.kernel, '('))) is not of this code: $why"))
    col(name) = name in ic.counters ? ic[name] : nothing
    label(name) = get(ic.labels, name, nothing)
    get_(c, i) = c === nothing ? missing : _count(c[i])
    executed, threads = col("inst_executed"), col("thread_inst_executed_true")
    (executed === nothing || all(ismissing, executed)) && throw(ArgumentError("memory_traffic: the collection has no executed " *
        "counts (`inst_executed`): collect the :traffic preset"))
    types, kinds, widths = label("memory_type"), label("memory_access_type"), label("memory_access_size_type")
    sectors, ideal = col("memory_l2_theoretical_sectors_global"), col("memory_l2_theoretical_sectors_global_ideal")
    locals, samples = col("memory_l2_theoretical_sectors_local"), col("smsp__pcsamp_sample_count")
    at = Dict(o => i for (i, o) in enumerate(ic.offsets))
    acc = Dict{Symbol, Int}()
    bump!(k, n) = (acc[k] = get(acc, k, 0) + n)
    accesses = MeasuredAccess[]
    classified = falses(length(ic))
    for a in mix.accesses
        i = at[a.offset]
        classified[i] = true
        ismissing(executed[i]) && throw(ArgumentError("memory_traffic: the profile has no executed count for $(a.opcode) at " *
            "0x$(string(a.offset; base = 16))"))
        n = Int(executed[i])
        nt = get_(threads, i)
        g, loc = get_(sectors, i), get_(locals, i)
        space = _measured_space(types === nothing ? "" : types[i], a.space, g, loc)
        bits = widths === nothing ? nothing : tryparse(Int, widths[i])
        m = MeasuredAccess(a, n, nt, space, nt * (bits === nothing ? a.bytes : bits ÷ 8),
            space in (:global, :generic) ? g : missing, space in (:global, :generic) ? get_(ideal, i) : missing,
            space in (:local, :generic) ? loc : missing, get_(samples, i))
        push!(accesses, m)
        made = _accesses_made(m)
        op = space === :local && a.op === :atomic ? :store : a.op
        bump!(Symbol(space, :_, op), made)
        if space === :local
            a.spill && bump!(Symbol(:spill_, op), made)
            a.space === :generic && bump!(Symbol(:local_generic_, op), made)
        end
    end
    # what the profiler calls a memory access and the listing's classifier does not know
    labelled(i) = (types !== nothing && !isempty(types[i])) || (kinds !== nothing && !isempty(kinds[i]))
    unclassified = sum(i -> classified[i] || !labelled(i) ? 0 : coalesce(_count(executed[i]), 0), 1:length(ic); init = 0)
    memory = TrafficCounts(ntuple(k -> get(acc, TRAFFIC_CLASSES[k], 0), length(TRAFFIC_CLASSES)))
    total = Int(sum(skipmissing(executed); init = 0.0))
    all_samples = samples === nothing || all(ismissing, samples) ? missing : Int(sum(skipmissing(samples)))
    return MemoryTraffic(ic.kernel, ic.launches, total, all_samples, accesses, memory, unclassified,
        any(m -> !isempty(m.access.stack), accesses))
end

function memory_traffic(mix, ics::AbstractVector{InstructionCounters})
    why = [_traffic_mismatch(mix, ic) for ic in ics]
    hits = findall(isnothing, why)
    length(hits) == 1 && return memory_traffic(mix, ics[only(hits)])
    isempty(hits) || throw(ArgumentError("memory_traffic: $(length(hits)) kernels of the collection have this code " *
        "($(join((first(split(ics[i].kernel, '(')) for i in hits), ", "))): pass the one you mean. Launches of one kernel " *
        "stay apart when an access went to different address spaces in them"))
    throw(ArgumentError("memory_traffic: no kernel of the collection has this code. " *
        join(("$(first(split(ic.kernel, '('))): $w" for (ic, w) in zip(ics, why)), "; ")))
end

"""
    TRAFFIC_ORDERS

The named orders of the measured site table, the `by` keyword of
[`memory_sites`](@ref)`(::MemoryTraffic)`: `:sectors` (sectors requested, global and local),
`:excess` (sectors beyond the ideal number), `:executed`, `:bytes` and `:samples`. Rows are
ranked largest first; a row without the chosen metric weighs nothing there, and the executed
count breaks ties.
"""
const TRAFFIC_ORDERS = (:sectors, :excess, :executed, :bytes, :samples)
function _traffic_weight(by::Symbol)
    by === :sectors && return r -> coalesce(r.sectors, 0) + coalesce(r.local_sectors, 0)
    by === :excess && return r -> coalesce(r.excess, 0)
    by === :executed && return r -> r.executed
    by === :bytes && return r -> coalesce(r.bytes, 0)
    by === :samples && return r -> coalesce(r.samples, 0)
    throw(ArgumentError("memory_sites: `by` is one of $(TRAFFIC_ORDERS) or a function of a row, got :$by"))
end
_traffic_weight(by) = by

"""
    memory_sites(traffic::MemoryTraffic; spaces = (:local,), by = :sectors, frame = user_frame,
                 hot_loop = false, functions = Returns(true)) -> Vector{NamedTuple}

The memory instructions of a measured kernel ([`memory_traffic`](@ref)) grouped by source site,
with their measured weights. `spaces` selects by the address space the accesses had when they
ran (a generic access is in the space it went to); `frame`, `hot_loop` and `functions` are those
of the static method. One row per site, a Tables.jl table:

- `site`, `file`, `line`, `stack`, `spaces`, `opcodes` as in the static table, and
  `instructions`, the static count of the site's memory instructions;
- `executed` — warp-level executions of those instructions, without the instructions whose
  predicate was never true ([`TRAFFIC_CLASSES`](@ref)); `loads`, `stores` and `atomics` split
  it, `spills` is the part on tagged spill instructions in local memory, and `share` is
  `executed` over the executions of all instructions of the kernel;
- `bytes` — what the threads moved: executions by predicated-on threads × access width
  (`missing` without `thread_inst_executed_true`);
- `sectors`, `sectors_ideal` and `excess` (global accesses: requested, ideal, and the sum of
  `sectors - sectors_ideal` over the instructions that have both), `local_sectors`, `samples` —
  sums over the instructions of the site that have a value, `missing` when none has.

`by` orders the rows, largest first:

- `:sectors` (the default) — sectors requested, global and local together: the volume the
  site's accesses address, the tool's theoretical count. A gather and a private-array read at a
  per-thread index rank above a coalesced access that runs as often. It is a ranking of
  demand, not a measurement of what limits the kernel: an access served from cache weighs the
  same as one that goes to DRAM, so hold the top rows against the kernel's cache hit rates and
  throughputs (`:limiter`);
- `:excess` — sectors beyond the ideal number on the global accesses: the part a layout with a
  warp's threads in consecutive memory would not ask for;
- `:executed` — executed memory instructions, the measured counterpart of the static table;
- `:bytes` — bytes the threads moved; `:samples` — samples of the program counter on the site's
  memory instructions (a warp that waits for a load is sampled at the instruction that needs
  the value, so read samples per function or loop, and the kernel's total in `traffic.samples`);
- a function of a row that returns something sortable, for any other weight.

A row without the chosen metric weighs nothing under a named order; the executed count breaks
ties, so a collection without sector metrics comes out in executed order by default.
"""
function memory_sites(t::MemoryTraffic; spaces = (:local,), by = :sectors, frame = user_frame, hot_loop::Bool = false,
        functions = Returns(true))
    spaces = spaces isa Union{Symbol, AbstractString} ? (Symbol(spaces),) : Tuple(Symbol.(spaces))
    all(s -> s in MEMORY_SPACES, spaces) || throw(ArgumentError("spaces must be among $(MEMORY_SPACES), got $spaces"))
    weight = _traffic_weight(by)
    groups = Dict{String, Vector{MeasuredAccess}}()
    order = String[]
    frames = Dict{String, Any}()
    for m in t.accesses
        a = m.access
        m.space in spaces || continue
        hot_loop && !a.hot_loop && continue
        functions(a.function_name) || continue
        f = isempty(a.stack) ? nothing : frame(a.stack)
        k = _site_string(f)
        haskey(groups, k) || (push!(order, k); groups[k] = MeasuredAccess[]; frames[k] = f)
        push!(groups[k], m)
    end
    total(f, ms) = (vs = collect(skipmissing(f(m) for m in ms)); isempty(vs) ? missing : sum(vs))
    made(op) = m -> m.access.op === op ? _accesses_made(m) : 0
    rows = map(order) do k
        ms = groups[k]
        f = frames[k]
        executed = sum(_accesses_made, ms)
        (; site = k, file = f === nothing ? missing : String(f.file), line = f === nothing ? missing : Int(f.line),
            executed, loads = sum(made(:load), ms), stores = sum(made(:store), ms), atomics = sum(made(:atomic), ms),
            spills = sum(m -> m.access.spill && m.space === :local ? _accesses_made(m) : 0, ms),
            share = t.executed == 0 ? 0.0 : executed / t.executed,
            bytes = total(m -> m.bytes, ms),
            sectors = total(m -> m.sectors, ms), sectors_ideal = total(m -> m.sectors_ideal, ms),
            excess = total(m -> m.sectors - m.sectors_ideal, ms),
            local_sectors = total(m -> m.local_sectors, ms), samples = total(m -> m.samples, ms),
            instructions = length(ms), spaces = unique!([m.space for m in ms]),
            opcodes = unique!([m.access.opcode for m in ms]), stack = copy(first(ms).access.stack))
    end
    isempty(rows) && return NamedTuple[]      # still a (rowless) Tables.jl table
    sort!(rows; by = r -> (weight(r), r.executed), rev = true)
    return rows
end
