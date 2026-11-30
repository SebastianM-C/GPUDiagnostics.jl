# ── Measured memory traffic: the static breakdown joined with per-instruction counters ───────
#
# `instruction_mix` says what every memory instruction of a kernel is (address space, spill tag,
# source stack, function); `hw_counter_instructions` says how often every instruction ran and
# what it asked of the memory system. Both describe the same code, so they join on the
# instruction's offset. The join refuses a profile of other code: the listing comes from a
# compilation in this process, the profile from the process that ran under the profiler.
#
# A launch is joined on its own and launches are summed afterwards: what an instruction did (did
# any thread take its predicate, where did a generic access go) is a fact of one launch.

"""
    TRAFFIC_CLASSES

Keys of `MemoryTraffic.memory`: executed (warp-level) memory instructions by the address space
the access had when it ran, counted as `MeasuredAccess.accessed`: an instruction counts at an
execution of a warp, but in a launch no more often than threads took its predicate. Where no
thread took it the instruction accessed nothing, and the hardware counters
(`smsp__sass_inst_executed_op_local_st` and its siblings) do not count it either.

- `global_load`, `global_store`, `global_atomic`, `shared_load`, `shared_store`, `shared_atomic`;
- `local_load`, `local_store` — every access that went to local memory (PTX has no atomic on a
  local address), and two subsets: `spill_load` / `spill_store` (the instructions the register
  allocator tagged; the tool's `sass__inst_executed_register_spilling` also counts a tagged
  instruction whose predicate was never true, and spills to shared memory) and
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
- `executed` — warp-level executions, whatever the predicate; `thread_executed` — executions
  by threads whose predicate was true (`missing` when not collected); `accessed` — the
  executions that count as memory accesses, per launch `min(executed, thread_executed)`: none
  where no thread took the predicate, every execution where every thread of every execution
  did, and in between an upper bound (a warp execution with an access has at least one such
  thread; two full warps of which one took the predicate give 2, where 1 accessed). All of
  `executed` without `thread_inst_executed_true`;
- `space` — the address space the access had when it ran, which resolves a generic access; the
  static space when the instruction never ran or the profiler named none. One space and one
  direction per instruction and launch: an instruction that copies between two spaces
  (`LDGSTS`) is its global side, as in the static breakdown, and one that reached two spaces in
  one launch is under the profiler's label with the sectors of both;
- `bytes` — `thread_executed` × the access width (the profiler's `memory_access_size_type`, or
  the width of the opcode); for an atomic, its operand once. `missing` without
  `thread_executed`;
- `sectors`, `sectors_ideal` — the 32-byte sectors the instruction's global accesses addressed
  and the tool's ideal number for the threads that took part
  (`memory_l2_theoretical_sectors_global` and `_ideal`: 4 per full warp for aligned 32-bit
  data); `local_sectors` — the same for local accesses. These are the tool's theoretical
  counts: what the accesses address, not what reached the L2 cache or DRAM;
- `samples` — periodic samples of the program counter taken at the instruction
  (`smsp__pcsamp_sample_count`), in any state of the warp.

A measured field is `missing` when its metric was not collected, and the sector fields also
where they do not apply (the global sectors of a local access). Summed over launches
([`memory_traffic`](@ref) of a collection), a field is the sum over the launches in which the
instruction ran, and `missing` if one of those lacks it; an instruction whose access went to
different spaces in different launches has one `MeasuredAccess` per space.
"""
struct MeasuredAccess
    access::MemoryAccess
    executed::Int
    accessed::Int
    thread_executed::Union{Missing, Int}
    space::Symbol
    bytes::Union{Missing, Int}
    sectors::Union{Missing, Int}
    sectors_ideal::Union{Missing, Int}
    local_sectors::Union{Missing, Int}
    samples::Union{Missing, Int}
end

"""
    MemoryTraffic

Result of [`memory_traffic`](@ref): the memory instructions of a kernel with their measured
weights. `kernel` (the profiler's name for it), `launches` (profiled launches summed),
`executed` (warp-level executions of ALL instructions of the kernel: the denominator of a
share), `samples` (all samples of the kernel, memory instruction or not; `missing` when a
launch has none collected), `accesses` (the memory instructions as [`MeasuredAccess`](@ref)es
in listing order: one per instruction, or one per address space for an instruction that went
to several, so do not zip it with the listing's accesses), `memory` (counts over
[`TRAFFIC_CLASSES`](@ref)), `unclassified` (executions of instructions the profiler labels as
memory accesses and the classes have no place for, such as an opcode outside the classifier's
table: 0 when there is none, `missing` when the collection has neither `memory_type` nor
`memory_access_type` to tell), `line_info`, and `ordinals`: which launches of the kernel were
joined, as positions among the source page's launches of that kernel name
([`InstructionCounters`](@ref)`.ordinals`), in increasing order, one per launch and each once
(the constructor checks); empty when an input did not record them (an `InstructionCounters`
built with 0.8.0's constructor, or a `MemoryTraffic` built with its eight-argument one), and
then also for a sum of launches of which only some record them. [`memory_sites`](@ref) groups
it by source line. The layout changed after 0.8.0 (the `ordinals` field): a `MemoryTraffic`
serialized by 0.8.0 cannot be read back by this version.
"""
struct MemoryTraffic
    kernel::String
    launches::Int
    executed::Int
    samples::Union{Missing, Int}
    accesses::Vector{MeasuredAccess}
    memory::TrafficCounts
    unclassified::Union{Missing, Int}
    line_info::Bool
    ordinals::Vector{Int}
    MemoryTraffic(kernel, launches, executed, samples, accesses, memory, unclassified, line_info, ordinals) =
        new(kernel, launches, executed, samples, accesses, memory, unclassified, line_info, _check_ordinals(ordinals, launches, "MemoryTraffic"))
end
# 0.8.0's constructor: which launches were joined is not known
MemoryTraffic(kernel, launches, executed, samples, accesses, memory, unclassified, line_info) =
    MemoryTraffic(kernel, launches, executed, samples, accesses, memory, unclassified, line_info, Int[])

Base.show(io::IO, t::MemoryTraffic) = print(io, "MemoryTraffic(", first(split(t.kernel, '(')), ": ", t.executed,
    " executed, local ", t.memory.local_load + t.memory.local_store, " (spills ",
    t.memory.spill_load + t.memory.spill_store, ", through generic ", t.memory.local_generic_load + t.memory.local_generic_store,
    "), global ", t.memory.global_load + t.memory.global_store + t.memory.global_atomic,
    isequal(t.unclassified, 0) ? "" : string(", unclassified ", t.unclassified), ")")

# Instructions whose operands the same-code check compares: the classified memory instructions,
# and by name the loads, stores and atomics outside the classifier's table (LDGMC, UTMALDG) and
# the constant loads.
_compares_operands(op::AbstractString) = (b = split(op, '.'; limit = 2)[1]; haskey(_SASS_SPACE, b) || occursin(r"^U?(LD|ST|ATOM|RED|CAS|TMA)", b))

# Why `ic` is not a profile of the code `mix` lists, or `nothing` when it is: the same number of
# instructions, the same predicate and opcode at every offset, and the same operands on every
# memory instruction. Operands of other instructions are not compared: the disassembler and the
# profiler print branch targets and annotations differently (`_sass_operand_key` removes what
# was seen to differ, on memory instructions that is the spill tag and `.reuse`).
function _traffic_mismatch(mix, ic::InstructionCounters; strict::Bool = false)
    mix.vendor === :nvidia || return "per-instruction counters are Nsight Compute's: the mix is a $(mix.vendor) listing"
    mix.total == length(ic) || return "the listing has $(mix.total) instructions, the profile $(length(ic))"
    listing = split(mix.code, '\n')
    any(l -> startswith(l, "?\t"), listing) && return "the listing has more than one code section, so its offsets are not those of " *
        "the loaded code: such a kernel cannot be joined"
    any(a -> ismissing(a.offset), mix.accesses) && return "the listing's accesses carry no offsets"
    profile = _profile_code(ic.offsets, ic.instructions)
    length(listing) == length(profile) || return "the listing has $(length(listing)) instructions, the profile $(length(profile))"
    for (l, p) in zip(listing, profile)
        l == p && continue
        lo, lpred, lop, lrest = split(l, '\t'; limit = 4)
        po, ppred, pop, prest = split(p, '\t'; limit = 4)
        !strict && (lo, lpred, lop) == (po, ppred, pop) && !_compares_operands(lop) && continue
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
    memory_traffic(mix, ics::AbstractVector{InstructionCounters}; kernel = nothing) -> MemoryTraffic
    memory_traffic(mix, ic::InstructionCounters) -> MemoryTraffic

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
place. A listing with more than one code section cannot be joined.

Given the collection, the join takes every launch whose code passes, which spares matching
names (the profiler prints a demangled signature, the recorded kernel a Julia name), joins
each launch on its own and sums them. Two specializations of a kernel can pass under two
names: when they differ in a constant, the one whose every operand matches is taken; when
their code is the same instruction for instruction, the join cannot choose and the error
shows where the names differ. `kernel` (a substring or a `Regex` of the profiler's name)
selects the launches to consider. Given one `InstructionCounters`, it joins that launch. The
result records which launches it joined (`ordinals`, see [`MemoryTraffic`](@ref)).

A launch needs `inst_executed` with a value on every instruction. With
`thread_inst_executed_true`, an instruction whose predicate no thread took in a launch counts
no access there, as in the hardware counters; `memory_type` resolves generic accesses.

```julia
m = kernel_instruction_mix(backend, ck)                       # this process
ics = hw_counter_instructions("prof/step_source.csv")         # the profiled run, one entry per launch
t = memory_traffic(m, ics)                                    # all launches of this kernel
t.memory.local_load / t.executed                              # executed share, not a static one
memory_sites(t; spaces = (:local, :global))                   # per source line, with measured weights
```
"""
function memory_traffic(mix, ic::InstructionCounters)
    ic.launches == 1 || throw(ArgumentError("memory_traffic: this entry is the sum of $(ic.launches) launches " *
        "(from `hw_counter_instructions(...; combine = true)`), in which what an instruction did in each launch is lost: join the entries of the default reader"))
    why = _traffic_mismatch(mix, ic)
    why === nothing || throw(ArgumentError("memory_traffic: the profile of $(first(split(ic.kernel, '('))) is not of this code: $why"))
    col(name) = name in ic.counters ? ic[name] : nothing
    label(name) = get(ic.labels, name, nothing)
    get_(c, i) = c === nothing ? missing : _count(c[i])
    executed, threads = col("inst_executed"), col("thread_inst_executed_true")
    (executed === nothing || all(ismissing, executed)) && throw(ArgumentError("memory_traffic: the collection has no executed " *
        "counts (`inst_executed`): collect the :traffic preset"))
    gap = findfirst(ismissing, executed)
    gap === nothing || throw(ArgumentError("memory_traffic: the profile has no executed count for `$(ic.instructions[gap])` at " *
        "0x$(string(ic.offsets[gap]; base = 16)) ($(count(ismissing, executed)) of $(length(ic)) instructions): the totals would be partial"))
    types, kinds, widths = label("memory_type"), label("memory_access_type"), label("memory_access_size_type")
    sectors, ideal = col("memory_l2_theoretical_sectors_global"), col("memory_l2_theoretical_sectors_global_ideal")
    locals, samples = col("memory_l2_theoretical_sectors_local"), col("smsp__pcsamp_sample_count")
    at = Dict(o => i for (i, o) in enumerate(ic.offsets))
    acc = Dict{Symbol, Int}()
    bump!(k, n) = (acc[k] = get(acc, k, 0) + n)
    accesses = MeasuredAccess[]
    classified = falses(length(ic))
    made_at(i) = (n = Int(executed[i]); nt = get_(threads, i); ismissing(nt) ? n : min(n, nt))   # see `MeasuredAccess.accessed`
    unplaced = 0        # accesses the classes have no key for (an atomic the profiler calls local)
    for a in mix.accesses
        i = at[a.offset]
        classified[i] = true
        n = Int(executed[i])
        nt = get_(threads, i)
        made = made_at(i)                          # a warp execution with an access has a thread that took the predicate
        g, loc = get_(sectors, i), get_(locals, i)
        space = _measured_space(types === nothing ? "" : types[i], a.space, g, loc)
        bits = widths === nothing ? nothing : tryparse(Int, widths[i])
        # the sectors of the access's space, and those of the other space when it counted some too
        has_global, has_local = space in (:global, :generic) || coalesce(g, 0) > 0, space in (:local, :generic) || coalesce(loc, 0) > 0
        push!(accesses, MeasuredAccess(a, n, made, nt, space, nt * (bits === nothing ? a.bytes : bits ÷ 8),
            has_global ? g : missing, has_global ? get_(ideal, i) : missing, has_local ? loc : missing, get_(samples, i)))
        key = Symbol(space, :_, a.op)
        key in TRAFFIC_CLASSES ? bump!(key, made) : (unplaced += made)
        if space === :local && a.op !== :atomic
            a.spill && bump!(Symbol(:spill_, a.op), made)
            a.space === :generic && bump!(Symbol(:local_generic_, a.op), made)
        end
    end
    # what the profiler calls a memory access and the listing's classifier does not know
    labelled(i) = (types !== nothing && !isempty(types[i])) || (kinds !== nothing && !isempty(kinds[i]))
    unclassified = types === nothing && kinds === nothing ? missing :
        unplaced + sum(i -> classified[i] || !labelled(i) ? 0 : made_at(i), 1:length(ic); init = 0)
    memory = TrafficCounts(ntuple(k -> get(acc, TRAFFIC_CLASSES[k], 0), length(TRAFFIC_CLASSES)))
    all_samples = samples === nothing || any(ismissing, samples) ? missing : Int(sum(samples))
    return MemoryTraffic(ic.kernel, ic.launches, Int(sum(executed)), all_samples, accesses, memory, unclassified,
        any(m -> !isempty(m.access.stack), accesses), sort(ic.ordinals))
end

function memory_traffic(mix, ics::AbstractVector{InstructionCounters}; kernel = nothing)
    kernel isa AbstractString && (kernel = _ncu_plain_name(kernel))     # either page's spelling selects
    kernel === nothing || (ics = filter(ic -> _kernel_matches(kernel, ic.kernel), ics))
    isempty(ics) && throw(ArgumentError("memory_traffic: no launch of the collection" * (kernel === nothing ? "" : " has a name that matches $(repr(kernel))")))
    why = [_traffic_mismatch(mix, ic) for ic in ics]
    hits = findall(isnothing, why)
    isempty(hits) && throw(ArgumentError("memory_traffic: no kernel of the collection has this code. " *
        join(unique!(["$(first(split(ic.kernel, '('))): $w" for (ic, w) in zip(ics, why)]), "; ")))
    # Builds of one shape (specializations, or one name compiled twice with another constant): the launches that
    # also have every operand of the listing, when there are any.
    exact = filter(i -> _traffic_mismatch(mix, ics[i]; strict = true) === nothing, hits)
    if isempty(exact)
        # No launch has every operand of the listing. One build under the profiler's own spelling of an operand is
        # taken; several builds are not summed into a listing that is none of them.
        builds = unique!([_profile_code(ics[i].offsets, ics[i].instructions) for i in hits])
        length(builds) == 1 || throw(ArgumentError("memory_traffic: $(length(hits)) launches of the collection have the shape of this code " *
            "(the same instructions, and the same operands on the memory instructions), but none has all its operands and they are " *
            "$(length(builds)) different builds: join the listing of the build that ran, or select its launches with `kernel`"))
    else
        hits = exact
    end
    names = unique!([ics[i].kernel for i in hits])
    length(names) == 1 || throw(ArgumentError("memory_traffic: $(length(names)) kernels of the collection have this code and it does " *
        "not tell them apart: $(join(_where_names_differ(names), ", ")). Select one with `kernel` (a substring or a Regex of its name)"))
    given = reduce(vcat, (ics[i].ordinals for i in hits))
    allunique(given) || throw(ArgumentError("memory_traffic: launch $(first(filter(x -> count(==(x), given) > 1, given))) of " *
        "$(first(split(only(names), '('))) is given more than once"))
    return _sum_traffic([memory_traffic(mix, ics[i]) for i in hits])
end

# Long demangled names, each from where it leaves the name it shares most with, with a little before: `…Val<___4__5…`
function _where_names_differ(names)
    cs = map(collect, names)
    common(a, b) = something(findfirst(j -> j > length(a) || j > length(b) || a[j] != b[j], 1:max(length(a), length(b)) + 1), 1) - 1
    snippets = map(eachindex(cs)) do i
        c = cs[i]
        d = maximum(common(c, cs[j]) for j in eachindex(cs) if j != i; init = 0) + 1
        from = max(1, d - 24)
        string("`", from > 1 ? "…" : "", String(c[from:min(end, d + 56)]), length(c) > d + 56 ? "…" : "", "`")
    end
    # two names can leave their closest sibling at the same text: then only the whole names tell them apart
    return allunique(snippets) ? snippets : ["`$n`" for n in names]
end

# Launches of one kernel, each joined on its own, as one result. An instruction is one entry per
# address space it accessed. A field is summed over the launches in which the instruction accessed
# memory and is `missing` if one of those lacks it (a partial sum is not reported as a total); a
# launch that reached the instruction without an access adds its executions and nothing else, and
# samples are summed over every launch (a sample needs no execution of the instruction). The
# sectors of the space an entry is not in (a launch that reached two spaces) are the sum over the
# launches that have some: a launch joined alone keeps none where that space counted nothing.
# An instruction with entries in several spaces has them ordered by accesses, then by
# `MEMORY_SPACES`, whatever the order of the launches, and the first takes the launches without an access.
function _sum_traffic(ts::Vector{MemoryTraffic})
    length(ts) == 1 && return only(ts)
    total(f, ms) = (vs = map(f, ms); any(ismissing, vs) ? missing : sum(vs; init = 0))
    present(f, ms) = (vs = collect(skipmissing(map(f, ms))); isempty(vs) ? missing : sum(vs))
    accesses = MeasuredAccess[]
    for i in eachindex(first(ts).accesses)      # one listing: the same accesses in the same order
        ms = [t.accesses[i] for t in ts]
        active = filter(m -> m.accessed > 0, ms)
        spaces = isempty(active) ? [first(ms).space] : unique!([m.space for m in active])
        sort!(spaces; by = sp -> (-sum(m -> m.space === sp ? m.accessed : 0, active; init = 0), something(findfirst(==(sp), MEMORY_SPACES), 0)))
        for (k, space) in enumerate(spaces)
            g = filter(m -> m.space === space, active)
            rest = k == 1 ? filter(m -> m.accessed == 0, ms) : MeasuredAccess[]     # reached without an access: with the first entry
            src = isempty(g) ? rest : g
            push!(accesses, MeasuredAccess(first(ms).access, sum(m -> m.executed, g; init = 0) + sum(m -> m.executed, rest; init = 0),
                sum(m -> m.accessed, g; init = 0), total(m -> m.thread_executed, [g; rest]), space, total(m -> m.bytes, src),
                (space in (:global, :generic) ? total : present)(m -> m.sectors, src),
                (space in (:global, :generic) ? total : present)(m -> m.sectors_ideal, src),
                (space in (:local, :generic) ? total : present)(m -> m.local_sectors, src),
                total(m -> m.samples, [g; rest])))
        end
    end
    memory = TrafficCounts(ntuple(k -> sum(t -> t.memory[k], ts), length(TRAFFIC_CLASSES)))
    samples = any(t -> ismissing(t.samples), ts) ? missing : sum(t -> t.samples, ts)
    unclassified = any(t -> ismissing(t.unclassified), ts) ? missing : sum(t -> t.unclassified, ts)
    # the launches joined: known only when every part knows its own
    ordinals = any(t -> isempty(t.ordinals), ts) ? Int[] : sort!(reduce(vcat, (t.ordinals for t in ts)))
    return MemoryTraffic(first(ts).kernel, sum(t -> t.launches, ts), sum(t -> t.executed, ts), samples, accesses, memory,
        unclassified, first(ts).line_info, ordinals)
end

"""
    TRAFFIC_ORDERS

The named orders of the measured site table, the `by` keyword of
[`memory_sites`](@ref)`(::MemoryTraffic)`: `:sectors` (sectors addressed, global and local),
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

# One row of the measured site table: a fixed type, as the static table's.
const _MeasuredSiteRow = @NamedTuple{site::String, file::Union{Missing, String}, line::Union{Missing, Int}, executed::Int,
    loads::Int, stores::Int, atomics::Int, spills::Int, share::Float64, bytes::Union{Missing, Int},
    sectors::Union{Missing, Int}, sectors_ideal::Union{Missing, Int}, excess::Union{Missing, Int},
    local_sectors::Union{Missing, Int}, samples::Union{Missing, Int}, instructions::Int, spaces::Vector{Symbol},
    opcodes::Vector{String}, stack::Vector{SourceFrame}}

"""
    memory_sites(traffic::MemoryTraffic; spaces = (:local,), by = :sectors, frame = user_frame,
                 hot_loop = false, functions = Returns(true)) -> Vector{<:NamedTuple}

The memory instructions of a measured kernel ([`memory_traffic`](@ref)) grouped by source site,
with their measured weights. `spaces` selects by the address space the accesses had when they
ran (a generic access is in the space it went to); `frame`, `hot_loop` and `functions` are those
of the static method. One row per site, a Tables.jl table whose columns do not depend on its rows
(a field that can lack its metric is `Union{Missing, Int}`):

- `site`, `file`, `line`, `stack`, `spaces`, `opcodes` as in the static table, and
  `instructions`, the static count of the site's memory instructions (those that never
  accessed anything included);
- `executed` — the warp-level executions of those instructions that count as accesses
  (`MeasuredAccess.accessed`: not those of a launch in which no thread took the instruction's
  predicate); `loads`, `stores` and `atomics` split it, `spills` is the part on tagged spill
  instructions in local memory, and `share` is `executed` over the executions of all
  instructions of the kernel;
- `bytes` — what the threads moved: executions by predicated-on threads × access width
  (`missing` without `thread_inst_executed_true`);
- `sectors`, `sectors_ideal` and `excess` (global accesses: addressed, the tool's ideal, and
  the sum of `sectors - sectors_ideal` over the instructions that have both), `local_sectors`,
  `samples` (every sample on the site's memory instructions) — sums over the instructions of
  the site that have a value, `missing` when none has.

`by` orders the rows, largest first:

- `:sectors` (the default) — sectors addressed, global and local together: the volume the
  site's accesses address, the tool's theoretical count. A gather and a private-array read at a
  per-thread index rank above a coalesced access that runs as often. It is a ranking of
  demand, not a measurement of what limits the kernel: an access served from cache weighs the
  same as one that goes to DRAM. The kernel's throughputs (`:limiter`) say whether memory
  limits the kernel, not which line does; the `:l2` preset's hit rate counts write lookups as
  hits and is not the share of reads L2 served;
- `:excess` — sectors beyond the tool's ideal number on the global accesses. The ideal is for
  the threads that took part, so the excess depends on how many did as well as on the layout;
- `:executed` — executed memory instructions, the measured counterpart of the static table;
- `:bytes` — bytes the threads moved; `:samples` — samples of the program counter on the site's
  memory instructions (the kernel's total, on any instruction, is `traffic.samples`);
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
    made(op) = m -> m.access.op === op ? m.accessed : 0
    rows = convert(Vector{_MeasuredSiteRow}, map(order) do k
        ms = groups[k]
        f = frames[k]
        executed = sum(m -> m.accessed, ms)
        (; site = k, file = f === nothing ? missing : String(f.file), line = f === nothing ? missing : Int(f.line),
            executed, loads = sum(made(:load), ms), stores = sum(made(:store), ms), atomics = sum(made(:atomic), ms),
            spills = sum(m -> m.access.spill && m.space === :local ? m.accessed : 0, ms),
            share = t.executed == 0 ? 0.0 : executed / t.executed,
            bytes = total(m -> m.bytes, ms),
            sectors = total(m -> m.sectors, ms), sectors_ideal = total(m -> m.sectors_ideal, ms),
            excess = total(m -> m.sectors - m.sectors_ideal, ms),
            local_sectors = total(m -> m.local_sectors, ms), samples = total(m -> m.samples, ms),
            instructions = length(unique!([m.access.offset for m in ms])), spaces = unique!([m.space for m in ms]),
            opcodes = unique!([m.access.opcode for m in ms]), stack = copy(first(ms).access.stack))
    end)
    sort!(rows; by = r -> (weight(r), r.executed), rev = true)
    return rows
end
