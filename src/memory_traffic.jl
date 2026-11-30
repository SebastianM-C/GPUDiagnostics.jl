# ── Measured memory traffic: the static breakdown joined with per-instruction counters ───────
#
# `instruction_mix` says what every memory instruction of a kernel is (address space, spill tag,
# source stack, function); `hw_counter_instructions` says how often every instruction ran and
# what it asked of the memory system. Both describe the same code, so they join on the
# instruction's offset. The join refuses a profile of other code: the listing comes from a
# compilation in this process, the profile from the process that ran under the profiler.

"""
    TRAFFIC_CLASSES

Keys of `MemoryTraffic.memory`: executed (warp-level) instruction counts by the address space an
access had when it ran.

- `global_load`, `global_store`, `global_atomic`, `shared_load`, `shared_store`, `shared_atomic`;
- `local_load`, `local_store` — every access that went to local memory, and three subsets of it:
  `spill_load` / `spill_store` (the instructions the register allocator tagged) and
  `local_generic_load` / `local_generic_store` (generic instructions that went to local memory:
  a device function reading an aggregate it was handed by address);
- `generic_load`, `generic_store`, `generic_atomic` — generic accesses the profiler did not
  resolve to a space (none when `memory_type` was collected).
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
- `executed` — warp-level executions; `thread_executed` — executions by threads whose predicate
  was true (`missing` when `thread_inst_executed_true` was not collected);
- `space` — the address space the access had when it ran, which resolves a generic access; the
  static space when the instruction never ran or the profiler named none;
- `sectors`, `sectors_ideal` — the sectors a global access requested and the number it would have
  requested with every thread of a warp in consecutive memory (4 per warp for 32-bit data);
  `local_sectors` — the sectors a local access requested; `samples` — warp samples taken at the
  instruction (a sample lands on the instruction that waits, which is the consumer of a load).
  Each is `missing` when its metric was not collected.
"""
struct MeasuredAccess
    access::MemoryAccess
    executed::Int
    thread_executed::Union{Missing, Int}
    space::Symbol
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
share), `samples` (all warp samples, or `missing`), `accesses` (a [`MeasuredAccess`](@ref) per
memory instruction, in listing order), `memory` (executed counts over
[`TRAFFIC_CLASSES`](@ref)) and `line_info`. [`memory_sites`](@ref) groups it by source line.
"""
struct MemoryTraffic
    kernel::String
    launches::Int
    executed::Int
    samples::Union{Missing, Int}
    accesses::Vector{MeasuredAccess}
    memory::TrafficCounts
    line_info::Bool
end

Base.show(io::IO, t::MemoryTraffic) = print(io, "MemoryTraffic(", first(split(t.kernel, '(')), ": ", t.executed,
    " executed, local ", t.memory.local_load + t.memory.local_store, " (spills ", t.memory.spill_load + t.memory.spill_store,
    ", through generic ", t.memory.local_generic_load + t.memory.local_generic_store, "), global ",
    t.memory.global_load + t.memory.global_store + t.memory.global_atomic, ")")

# The memory instructions of a profile, classified from the text the profiler prints: the same
# rules as the listing parser, so both sides name the same set.
function _profile_memory_instructions(ic::InstructionCounters)
    out = Tuple{Int, String}[]
    for (i, text) in enumerate(ic.instructions)
        pred, op, operands = _sass_text_parts(text)
        pred in ("@!PT", "@!UPT") && continue
        _sass_access(op, operands, SourceFrame[], ic.offsets[i]) === nothing || push!(out, (ic.offsets[i], op))
    end
    return out
end

# Why `ic` is not a profile of the code `mix` lists, or `nothing` when it is. The same number of
# instructions, and the same memory instruction (opcode) at the same offsets on both sides.
function _traffic_mismatch(mix, ic::InstructionCounters)
    mix.vendor === :nvidia || return "per-instruction counters are Nsight Compute's: the mix is a $(mix.vendor) listing"
    mix.total == length(ic) || return "the listing has $(mix.total) instructions, the profile $(length(ic))"
    any(a -> ismissing(a.offset), mix.accesses) && return "the listing's accesses carry no offsets"
    static = sort!([(a.offset, a.opcode) for a in mix.accesses])
    profiled = sort!(_profile_memory_instructions(ic))
    static == profiled && return nothing
    i = findfirst(k -> k > length(static) || k > length(profiled) || static[k] != profiled[k], 1:max(length(static), length(profiled)))
    at(v) = i <= length(v) ? string("0x", string(v[i][1]; base = 16), " ", v[i][2]) : "nothing"
    return "the memory instructions differ: the listing has $(at(static)) where the profile has $(at(profiled))"
end

_count(x) = ismissing(x) ? missing : Int(x)
function _measured_space(label::AbstractString, static::Symbol)
    l = lowercase(label)
    return l == "global" ? :global : l == "local" ? :local : l == "shared" ? :shared : static
end

"""
    memory_traffic(mix, ic::InstructionCounters) -> MemoryTraffic
    memory_traffic(mix, ics::AbstractVector{InstructionCounters}) -> MemoryTraffic

Join the static memory breakdown of a kernel ([`instruction_mix`](@ref) /
[`kernel_instruction_mix`](@ref)) with the per-instruction counters of a collection
([`hw_counter_instructions`](@ref)) on the instruction offset: every [`MemoryAccess`](@ref)
gets its executed count, the address space it had when it ran, its sectors and its samples.
NVIDIA only.

The two inputs come from different processes, so the join first checks that they describe the
same code: the same number of instructions, and the same memory opcode at the same offsets. It
throws an `ArgumentError` otherwise (another specialization of the kernel, another target,
another package version). Given the whole collection, it picks the one kernel whose code
matches, which spares matching names: the profiler prints a demangled signature, the recorded
kernel a Julia name.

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
    col(name) = haskey(ic, name) ? ic[name] : nothing
    get_(c, i) = c === nothing ? missing : _count(c[i])
    executed, threads = col("inst_executed"), col("thread_inst_executed_true")
    executed === nothing && throw(ArgumentError("memory_traffic: the collection has no `inst_executed` (collect the :traffic preset)"))
    types = haskey(ic, "memory_type") ? ic["memory_type"] : nothing
    sectors, ideal = col("memory_l2_theoretical_sectors_global"), col("memory_l2_theoretical_sectors_global_ideal")
    locals, samples = col("memory_l2_theoretical_sectors_local"), col("smsp__pcsamp_sample_count")
    at = Dict(o => i for (i, o) in enumerate(ic.offsets))
    acc = Dict{Symbol, Int}()
    bump!(k, n) = (acc[k] = get(acc, k, 0) + n)
    accesses = MeasuredAccess[]
    for a in mix.accesses
        i = at[a.offset]
        n = coalesce(_count(executed[i]), 0)
        space = types === nothing ? a.space : _measured_space(types[i], a.space)
        is_global, is_local = space === :global, space === :local
        push!(accesses, MeasuredAccess(a, n, get_(threads, i), space,
            is_global ? get_(sectors, i) : missing, is_global ? get_(ideal, i) : missing,
            is_local ? get_(locals, i) : missing, get_(samples, i)))
        op = is_local && a.op === :atomic ? :store : a.op
        bump!(Symbol(space, :_, op), n)
        if is_local
            a.spill && bump!(Symbol(:spill_, op), n)
            a.space === :generic && bump!(Symbol(:local_generic_, op), n)
        end
    end
    memory = TrafficCounts(ntuple(k -> get(acc, TRAFFIC_CLASSES[k], 0), length(TRAFFIC_CLASSES)))
    total = Int(sum(skipmissing(executed); init = 0.0))
    return MemoryTraffic(ic.kernel, ic.launches, total, samples === nothing ? missing : Int(sum(skipmissing(samples); init = 0.0)),
        accesses, memory, any(m -> !isempty(m.access.stack), accesses))
end

function memory_traffic(mix, ics::AbstractVector{InstructionCounters})
    why = [_traffic_mismatch(mix, ic) for ic in ics]
    hits = findall(isnothing, why)
    length(hits) == 1 && return memory_traffic(mix, ics[only(hits)])
    isempty(hits) || throw(ArgumentError("memory_traffic: $(length(hits)) kernels of the collection have this code " *
        "($(join((first(split(ics[i].kernel, '(')) for i in hits), ", "))): pass the one you mean"))
    throw(ArgumentError("memory_traffic: no kernel of the collection has this code. " *
        join(("$(first(split(ic.kernel, '('))): $w" for (ic, w) in zip(ics, why)), "; ")))
end

"""
    TRAFFIC_ORDERS

The named orders of the measured site table, the `by` keyword of
[`memory_sites`](@ref)`(::MemoryTraffic)`: `:sectors` (sectors requested, global and local),
`:excess` (sectors beyond the ideal number), `:executed`, `:bytes` and `:samples`. Rows are
ranked largest first; a metric that was not collected weighs nothing, so its rows fall back
to the executed count, which also breaks ties.
"""
const TRAFFIC_ORDERS = (:sectors, :excess, :executed, :bytes, :samples)
function _traffic_weight(by::Symbol)
    by === :sectors && return r -> coalesce(r.sectors, 0) + coalesce(r.local_sectors, 0)
    by === :excess && return r -> coalesce(r.sectors - r.sectors_ideal, 0)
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
- `executed` — warp-level executions of those instructions, `loads` / `stores` / `atomics` /
  `spills` its parts, and `share`, `executed` over the executions of all instructions of the
  kernel;
- `bytes` — what the threads moved: executions by predicated-on threads × access width
  (`missing` without `thread_inst_executed_true`);
- `sectors`, `sectors_ideal` (global accesses), `local_sectors`, `samples` — sums over the site,
  `missing` when the metric was not collected for any of its instructions.

`by` orders the rows, largest first:

- `:sectors` (the default) — sectors requested, global and local together: the volume the site
  asks of the memory system, which is what a memory-bound kernel is limited by. A gather and an
  uncoalesced private-array read rank above a coalesced access that runs as often;
- `:excess` — `sectors - sectors_ideal` of the global accesses: what a layout that keeps a warp's
  threads in consecutive memory would save;
- `:executed` — executed memory instructions, the measured counterpart of the static table;
- `:bytes` — bytes the threads moved; `:samples` — warp samples (they land on the instruction
  that waits, so read them per function or loop, not per line);
- a function of a row, for any other weight.

A site without the chosen metric weighs nothing and is ordered by its executed count, which also
breaks ties: a collection without sector metrics is ordered by `executed` under every choice.
"""
function memory_sites(t::MemoryTraffic; spaces = (:local,), by = :sectors, frame = user_frame, hot_loop::Bool = false,
        functions = Returns(true))
    spaces = Tuple(Symbol.(spaces))
    all(s -> s in MEMORY_SPACES, spaces) || throw(ArgumentError("spaces must be among $(MEMORY_SPACES), got $spaces"))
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
    rows = map(order) do k
        ms = groups[k]
        f = frames[k]
        executed = sum(m -> m.executed, ms)
        (; site = k, file = f === nothing ? missing : String(f.file), line = f === nothing ? missing : Int(f.line),
            executed, loads = sum(m -> m.access.op === :load ? m.executed : 0, ms),
            stores = sum(m -> m.access.op === :store ? m.executed : 0, ms),
            atomics = sum(m -> m.access.op === :atomic ? m.executed : 0, ms),
            spills = sum(m -> m.access.spill ? m.executed : 0, ms),
            share = t.executed == 0 ? 0.0 : executed / t.executed,
            bytes = total(m -> m.access.op === :atomic ? 0 : m.thread_executed * m.access.bytes, ms),
            sectors = total(m -> m.sectors, ms), sectors_ideal = total(m -> m.sectors_ideal, ms),
            local_sectors = total(m -> m.local_sectors, ms), samples = total(m -> m.samples, ms),
            instructions = length(ms), spaces = unique!([m.space for m in ms]),
            opcodes = unique!([m.access.opcode for m in ms]), stack = first(ms).access.stack)
    end
    weight = _traffic_weight(by)
    sort!(rows; by = r -> (-weight(r), -r.executed))
    return rows
end
