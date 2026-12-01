# ── What the caches did with a kernel's memory traffic ───────────────────────────────────────
#
# The per-instruction page says which lines request which sectors (`memory_traffic`); the kernel-level
# counters of the `:caches` preset say what L1, L2 and DRAM did with all of it. Nothing here is shared
# out to lines: the view is per kernel, per class at L1 and per direction at L2 and DRAM, because that
# is how the counters are split. When both pages describe the same launches, the requested sectors and
# the cache counters can be held against each other: those are the checks.

"""
    CACHE_CLASSES

The rows of [`CacheTraffic`](@ref)`.classes`: `:global_load`, `:local_load`, `:global_store`,
`:local_store` and `:global_atomic` (atomics and reductions). They are the classes of
[`TRAFFIC_CLASSES`](@ref) whose sectors go through L1 to L2: a generic access is in the class of
the space it went to, and shared memory is not in the view.
"""
const CACHE_CLASSES = (:global_load, :local_load, :global_store, :local_store, :global_atomic)
const _CacheClassRow = @NamedTuple{class::Symbol, requested::Union{Missing, Int}, l1_hits::Union{Missing, Int}}
const _CacheChecks = @NamedTuple{loads::Union{Missing, Int}, stores::Union{Missing, Int}, atomics::Union{Missing, Int}}

# Loads the static classifier files under global loads that the L1 hit counters (LSU loads) do not count:
# texture and surface loads, and the global side of LDGSTS.
const _CACHE_NOT_LSU_LOADS = ("TEX", "TLD", "TLD4", "TXD", "SULD", "LDGSTS")

"""
    CacheTraffic

Result of [`cache_traffic`](@ref): what the caches did with one kernel's memory traffic over
the launches it sums, from Nsight Compute's kernel-level counters (the `:caches` preset of
[`COUNTER_SETS`](@ref)). Fields:

- `kernel` — the profiler's name of the kernel; `launches` — the launches summed;
  `dispatch_ids` — their IDs on the raw page;
- `classes` — one row per class of [`CACHE_CLASSES`](@ref), always all five and in that order,
  a `Vector` of one `NamedTuple` type with `class`, `requested` (the 32-byte sectors the
  class's accesses addressed, summed from the per-instruction page) and `l1_hits` (sectors of
  LSU loads found in L1; `missing` for stores and atomics, where L1 passes every sector on to
  L2);
- `l2_read_sectors`, `l2_write_sectors`, `l2_atomic_sectors` — the sectors L2 received from
  the L1TEX unit for reads, writes, and atomics and reductions as one field
  (`lts__t_sectors_srcunit_tex_op_{read,write,atom,red}`);
- `dram_read_bytes`, `dram_write_bytes` — what DRAM read and wrote while the launches ran
  (`dram__bytes_read`, `dram__bytes_write`; `dram__bytes_op_read`, `dram__bytes_op_write` on the
  chips that name them so, the RTX 50 series among them);
- `checks` — the two pages held against each other, `(; loads, stores, atomics)`: `loads` is
  L2 reads minus (requested loads − L1 hits), `stores` is L2 writes minus requested stores,
  `atomics` is L2 atomics minus requested atomics. See [`cache_traffic`](@ref) for what each
  is expected to be and what a value outside it means;
- `cache_control`, `replay_mode`, `passes` — the collection's settings and replay passes per
  launch, from the provenance the caller gave the reader (`passes` also from the raw page's
  pass count); `missing` when not given;
- `tie` — how the launches were matched to the traffic's: `:none` (no traffic given),
  `:executed` (by name and launch order, and the executed-instruction totals of the two pages
  agree within the tolerance) or `:order` (by name and launch order only: the raw page has no
  executed-instruction count to compare);
- `notes` — `Dict{Symbol, String}`: why a value is `missing` (keyed by the class, or by
  `:loads`, `:stores`, `:atomics` for a check, or `:l2_atomic_sectors`) and how the launches
  were tied (`:tie`).

A value the collection lacks is `missing`, never 0. Counts are exact below 2^53, as the
readers parse them as `Float64`.
"""
struct CacheTraffic
    kernel::String
    launches::Int
    dispatch_ids::Vector{Int}
    classes::Vector{_CacheClassRow}
    l2_read_sectors::Union{Missing, Int}
    l2_write_sectors::Union{Missing, Int}
    l2_atomic_sectors::Union{Missing, Int}
    dram_read_bytes::Union{Missing, Int}
    dram_write_bytes::Union{Missing, Int}
    checks::_CacheChecks
    cache_control::Union{Missing, String}
    replay_mode::Union{Missing, String}
    passes::Union{Missing, Int}
    tie::Symbol
    notes::Dict{Symbol, String}
end

# A kernel-level counter summed over the launches `rows` of `h`: `missing` when it was not collected or one
# launch lacks it. The unit must be the expected base unit wherever the export gives units (a blank there is not
# taken for the base unit); every value must be a whole number, which a Float64 holds exactly below 2^53.
# The name `h` has a metric under: the preset's, or another name of it (`_NCU_SPELLINGS`); the preset's when it has none.
function _spelled(h::HWCounters, name::String)
    names = [name; get(_NCU_SPELLINGS, name, String[])]
    i = findfirst(n -> haskey(h, n), names)
    return i === nothing ? name : names[i]
end
function _cache_counter(h::HWCounters, rows, name::String, unit::String)
    haskey(h, name) || return missing
    u = get(h.units, name, missing)
    gives_units = any(!ismissing, values(h.units))
    if ismissing(u)
        gives_units && throw(ArgumentError("cache_traffic: $name has no unit in an export that gives units: expected $unit"))
    elseif u != unit
        throw(ArgumentError("cache_traffic: $name is in $u, expected $unit: export the raw page with `--print-units base`, " *
            "as hw_counter_command and hw_counter_export_command do"))
    end
    vs = h[name][rows]
    any(ismissing, vs) && return missing
    for v in vs
        isfinite(v) && isinteger(v) || throw(ArgumentError("cache_traffic: $name is $v on a launch of $(first(split(h.kernel, '('))): " *
            "a count must be a whole number"))
    end
    return sum(v -> Int(v), vs; init = 0)
end

# The sectors each class requested, from the joined per-instruction counters, and why a class is `missing`. Each
# sector column goes to its own class: an instruction whose access reached two spaces in one launch has both.
function _cache_requested(t::MemoryTraffic)
    req = Dict{Symbol, Union{Missing, Int}}(c => 0 for c in CACHE_CLASSES)
    notes = Dict{Symbol, String}()
    if !isequal(t.unclassified, 0)
        why = ismissing(t.unclassified) ? "the per-instruction page has neither memory_type nor memory_access_type, so its accesses cannot be placed" :
            "the per-instruction page labels $(t.unclassified) executions as memory accesses that the classes have no place for"
        for c in CACHE_CLASSES
            req[c] = missing
            notes[c] = why
        end
        return req, notes
    end
    function add!(c, v, metric)
        if ismissing(v)
            req[c] = missing
            notes[c] = "an access of this class that ran has no $metric value (the metric was not collected)"
        elseif !ismissing(req[c])
            req[c] += v
        end
    end
    for m in t.accesses
        m.accessed > 0 || continue
        op = m.access.op
        op in (:load, :store, :atomic) || continue
        # global sectors: of an access in global (or unresolved) space, or one that reported some
        (m.space in (:global, :generic) || !ismissing(m.sectors)) &&
            add!(op === :load ? :global_load : op === :store ? :global_store : :global_atomic, m.sectors, "memory_l2_theoretical_sectors_global")
        # local sectors; PTX has no atomic on a local address: one the profile files there is a store, as in the static breakdown
        (m.space in (:local, :generic) || !ismissing(m.local_sectors)) &&
            add!(op === :load ? :local_load : :local_store, m.local_sectors, "memory_l2_theoretical_sectors_local")
    end
    return req, notes
end

"""
    cache_traffic(h::HWCounters; traffic = nothing, executed_tolerance = 0.01) -> CacheTraffic

What the caches did with the memory traffic of the launches of one kernel, from a collection
with the `:caches` preset ([`COUNTER_SETS`](@ref)): `h` is one kernel's entry of
[`hw_counter_kernels`](@ref) (or a [`hw_counters`](@ref) result). NVIDIA only. Each launch is
read on its own and the launches are summed.

Without `traffic` every launch of `h` is summed and the classes have no requested sectors.
With `traffic`, a [`MemoryTraffic`](@ref) of the same collection ([`memory_traffic`](@ref) of
its source page: collect `set = (:traffic, :caches)`), the view takes the launches the join
took. The source page has no launch ID, so `traffic.ordinals` (the position of each launch
among the source page's blocks of the kernel's name) select the raw page's launches of that
name in ID order. That assumes the source page lists a name's launches in the raw page's ID
order. Nsight Compute does not document this; it held in four collections of one step of a
particle-in-cell code (347 launches each, two on an H100 NVL with Nsight Compute 2026.1.0 and two
on an A100 PCIe with 2026.3.1; their output is not in the repository), where every launch's
executed-instruction count on one page matched the other's within 0.45 %.

Name and order cannot establish that the two pages are of one collection. The function refuses
what it can detect, with an `ArgumentError`: different kernel names, a traffic that does not
record its launches, more launches joined than the raw page has of the name, launches of more
than one process or device for the name (the order is per process), and, when the raw page has
`smsp__inst_executed.sum` (the `:traffic` preset collects it), executed-instruction totals of
the selected launches that differ from `traffic.executed` by more than `executed_tolerance`
(relative; default 1 %, about twice the largest difference measured between the pages of one
collection, 0.45 %, in a launch of 1,767 instructions whose work depends on timing; a smaller
launch can differ by more and need a larger tolerance). Without that counter the tie is by name
and order only, and the result says so (`tie = :order`). Two collections of the same work have
the same executed counts, so a pair of pages from two such runs is not detected.

The checks hold the two pages against each other, per direction because L2 has no address
space. Measured with `(:traffic, :caches)` in one collection on Nsight Compute 2026.1.0 (H100
NVL, sm_90) and 2026.3.1 (H100 PCIe, sm_90, and A100 PCIe, sm_80):

- `checks.loads ≤ 0`: L2 reads at most requested loads minus L1 hits. Equal on the A100 in
  every launch measured; on both H100 cards lower where many SMs read the same sectors at once,
  which fits the L2 Request Coalescer: the deficit was close to its counter of merged read
  sectors, collected in other passes, which does not establish the cause. A private-array
  kernel was a few sectors lower there too (1 and 3), which is not explained. `missing` when the kernel executed texture, surface or `LDGSTS` loads:
  the L1 hit counters count LSU loads, the L2 count everything from the L1TEX unit, and the
  static classifier files those loads under global loads;
- `checks.stores ≤ 0`: L2 writes at most requested stores; lower where two requests wrote
  parts of one sector in the kernels measured;
- `checks.atomics == 0`: L2 atomic and reduction sectors equal to the requested atomic sectors.

A value outside these is inconsistent with that model of the counters. It is printed and
warned about, not hidden, but it does not say why: other launches or passes than the join's,
and other traffic on the device during the collection (Nsight Compute's Profiling Guide says
that other engines can use L2 and DRAM while a kernel is profiled) are among the causes. A
collection with more metrics than these two presets can spread the counters of one check over
several passes.

`cache_control`, `replay_mode` and `passes` come from `h.provenance`: the caller's statement of
how the collection was made, passed to the reader, and the raw page's pass count. The view
names the cache state the passes started from: with `cache_control = :all` the caches were
flushed before every pass (the kernel alone, from empty caches); with application replay and
`:none` each pass was a run of the application, and the launch found the caches as that run's
earlier work left them; with kernel replay and `:none`, one pass saves and restores nothing (the
Profiling Guide: "If NVIDIA Nsight Compute determines that only a single replay pass is
necessary to collect the requested metrics, no save-and-restore is performed at all"), while
with several passes the tool saves and restores the launch's memory between them and the
passes can have started from different cache states; building such a view warns. Without that
provenance the view says the setting is unknown.

DRAM bytes are what DRAM did while the launches ran: reads can exceed the sectors L2 was asked
for, and writes are not the launch's own stores (dirty sectors leave L2 when they are evicted,
during this launch or a later one). L2 hit and miss counters, the L2 counters of all sources,
an L2 hit rate and L1 store or atomic hits are not in the view; the memory-traffic page of the
docs says why.

```julia
opts = (; set = (:traffic, :caches), profile_from_start = false)
cmd = hw_counter_command(NsightCompute(), `julia --project run.jl`; dir = "prof", name = "step", opts...)
run(cmd); run(hw_counter_source_command("prof"; name = "step", output = "prof/step_source.csv"))
hs = hw_counter_kernels("prof"; name = "step", provenance = hw_counter_provenance(NsightCompute(); opts...))
t = memory_traffic(mix, hw_counter_instructions("prof/step_source.csv"))
c = cache_traffic(only(filter(h -> h.kernel == t.kernel, hs)); traffic = t)
c.classes, c.checks, c.notes
```
"""
function cache_traffic(h::HWCounters; traffic::Union{Nothing, MemoryTraffic} = nothing, executed_tolerance::Real = 0.01)
    short = first(split(h.kernel, '('))
    h.vendor === :nvidia || throw(ArgumentError("cache_traffic: the cache counters are Nsight Compute's (the :caches preset); " *
        "this collection is $(h.vendor)'s"))
    any(c -> haskey(h, c), _NCU_CACHES) || throw(ArgumentError("cache_traffic: the collection of $short has none of the :caches " *
        "counters: collect `set = (:traffic, :caches)`"))
    0 <= executed_tolerance < 1 || throw(ArgumentError("cache_traffic: executed_tolerance is a fraction in [0, 1), got $executed_tolerance"))
    # the launch order is per process and device: a name launched from several cannot be tied by order
    for (what, f) in (("processes", d -> d.process_id), ("devices", d -> d.device_id))
        n = length(unique(skipmissing(f(d) for d in h.dispatches)))
        n > 1 && throw(ArgumentError("cache_traffic: the raw page has launches of $short from $n $what: a collection of several " *
            "processes or devices is not supported, as the order that ties the two pages is not known across them"))
    end
    ids = [d.id for d in h.dispatches]
    allunique(ids) || throw(ArgumentError("cache_traffic: launches of $short share an ID: which ones a join took cannot be told"))
    order = sortperm(ids)
    notes = Dict{Symbol, String}()
    tie = :none
    rows = if traffic === nothing
        order
    else
        # whole names: two specializations of one kernel differ after the `(`
        traffic.kernel == h.kernel || throw(ArgumentError("cache_traffic: the traffic is of $(traffic.kernel), the counters of $(h.kernel)"))
        o = traffic.ordinals
        isempty(o) && throw(ArgumentError("cache_traffic: the traffic does not record which launches it joined (it was built " *
            "with a constructor of 0.8.0, or from entries that do not know their launch): join it with memory_traffic of " *
            "hw_counter_instructions"))
        maximum(o) <= length(order) || throw(ArgumentError("cache_traffic: the traffic joined launch $(maximum(o)) of $short and the " *
            "raw page has $(length(order)) launches of it: the two pages are not of one collection"))
        order[o]
    end
    if traffic !== nothing
        executed = _cache_counter(h, rows, "smsp__inst_executed.sum", "inst")
        if ismissing(executed)
            tie = :order
            notes[:tie] = "by name and launch order only: the raw page has no smsp__inst_executed.sum to hold against the traffic's executed count"
        else
            dev = abs(traffic.executed - executed) / max(executed, 1)
            dev > executed_tolerance && throw(ArgumentError("cache_traffic: the selected launches of $short executed $executed " *
                "instructions on the raw page and $(traffic.executed) on the per-instruction page, $(round(100dev; digits = 3)) % apart, " *
                "more than executed_tolerance = $(100executed_tolerance) %: they are not the same launches, or not of one collection"))
            tie = :executed
            notes[:tie] = "by name and launch order; executed instructions $(_grouped(traffic.executed)) on the per-instruction page, " *
                "$(_grouped(executed)) on the raw page"
        end
    end
    sectors(name) = _cache_counter(h, rows, name, "sector")
    hits = Dict(:global_load => sectors(_NCU_CACHES[1]), :local_load => sectors(_NCU_CACHES[2]))
    if traffic === nothing
        req = Dict{Symbol, Union{Missing, Int}}(c => missing for c in CACHE_CLASSES)
        foreach(c -> notes[c] = "no per-instruction counters were given (`traffic`)", CACHE_CLASSES)
    else
        req, why = _cache_requested(traffic)
        merge!(notes, why)
    end
    classes = [(; class = c, requested = req[c], l1_hits = get(hits, c, missing)) for c in CACHE_CLASSES]
    l2r, l2w = sectors(_NCU_CACHES[3]), sectors(_NCU_CACHES[4])
    atom, red = sectors(_NCU_CACHES[5]), sectors(_NCU_CACHES[6])
    l2a = atom + red
    if ismissing(l2a) && !(ismissing(atom) && ismissing(red))      # one field for both: say which half there is
        have, v = ismissing(atom) ? (_NCU_CACHES[6], red) : (_NCU_CACHES[5], atom)
        notes[:l2_atomic_sectors] = "atomics and reductions are one field and only $have was collected ($(_grouped(v)) sectors)"
    end
    not_lsu = traffic === nothing ? 0 : count(m -> m.accessed > 0 && first(split(m.access.opcode, '.')) in _CACHE_NOT_LSU_LOADS, traffic.accesses)
    loads = not_lsu > 0 ? missing : l2r - ((req[:global_load] + req[:local_load]) - (hits[:global_load] + hits[:local_load]))
    checks = (; loads, stores = l2w - (req[:global_store] + req[:local_store]), atomics = l2a - req[:global_atomic])
    if traffic !== nothing
        not_lsu > 0 && (notes[:loads] = "the kernel executed $not_lsu texture, surface or LDGSTS loads: the L1 hit counters count LSU " *
            "loads only and the L2 read count everything from the L1TEX unit, so the two do not cover the same loads")
        missing_inputs = Dict(
            :loads => [("requested loads", req[:global_load] + req[:local_load]), ("L1 hits", hits[:global_load] + hits[:local_load]),
                       ("L2 reads from L1", l2r)],
            :stores => [("requested stores", req[:global_store] + req[:local_store]), ("L2 writes from L1", l2w)],
            :atomics => [("requested atomics", req[:global_atomic]), ("L2 atomics from L1", l2a)])
        for (k, ins) in missing_inputs
            ismissing(checks[k]) && !haskey(notes, k) &&
                (notes[k] = "not known: " * join((n for (n, v) in ins if ismissing(v)), ", ") * " missing")
        end
    end
    setting(k) = (v = get(h.provenance, k, missing); ismissing(v) ? missing : String(string(v)))
    passes = (p = get(h.provenance, "passes", missing); p isa Integer ? Int(p) : missing)
    c = CacheTraffic(h.kernel, length(rows), ids[rows], classes, l2r, l2w, l2a,
        _cache_counter(h, rows, _spelled(h, "dram__bytes_read.sum"), "byte"), _cache_counter(h, rows, _spelled(h, "dram__bytes_write.sum"), "byte"),
        checks, setting("cache_control"), setting("replay_mode"), passes, tie, notes)
    text, consistent = _cache_case(c)
    consistent || @warn "cache_traffic: $short: $text"
    for note in _cache_check_notes(c)
        @warn "cache_traffic: $short: $note"
    end
    return c
end

const _CACHE_MODEL = "inconsistent with the model of the checks. Causes include other launches or passes than the join's and " *
    "other traffic on the device (other engines can use L2 and DRAM while a kernel is profiled); this does not tell which"

# The checks outside what the model expects, as sentences.
function _cache_check_notes(c::CacheTraffic)
    notes = String[]
    d = c.checks
    coalesce(d.loads, 0) > 0 && push!(notes, "L2 received $(_grouped(d.loads)) more read sectors than the requested loads minus the L1 hits: $_CACHE_MODEL")
    coalesce(d.stores, 0) > 0 && push!(notes, "L2 received $(_grouped(d.stores)) more write sectors than the stores requested: $_CACHE_MODEL")
    coalesce(d.atomics, 0) != 0 && push!(notes, "L2 received $(_grouped(abs(d.atomics))) $(d.atomics > 0 ? "more" : "fewer") atomic and " *
        "reduction sectors than the atomics requested: $_CACHE_MODEL")
    return notes
end

# 12345678 → "12,345,678"
function _grouped(n::Integer)
    s = string(abs(n))
    parts = [s[max(1, i - 2):i] for i in length(s):-3:1]
    return (n < 0 ? "-" : "") * join(reverse(parts), ",")
end
_grouped(::Missing) = "—"
# bytes in the largest binary unit that keeps them at 1 or more: B, KiB or MiB
_mib(b) = ismissing(b) ? "—" : abs(b) < 1024 ? string(b, " B") : abs(b) < 2^20 ? string(round(b / 1024; digits = 1), " KiB") :
    string(round(b / 2^20; digits = 1), " MiB")

# Which cache state the passes started from, in words; `false` when the passes can have seen different states.
function _cache_case(c::CacheTraffic)
    r, k, p = c.replay_mode, c.cache_control, c.passes
    np = ismissing(p) ? "pass count unknown" : p == 1 ? "1 pass" : "$p passes"
    (ismissing(r) || ismissing(k)) && return ("cache control or replay mode unknown (not in the provenance given to the reader): " *
        "which cache state the passes started from is not known", true)
    k == "all" && return ("the kernel alone, from empty caches: the caches were flushed before every pass " *
        "($r replay, cache_control = :all, $np)", true)
    if k == "none" && r == "application"
        return ("the kernel inside its step: each pass was a run of the application, and the launch found the caches as that run's " *
            "earlier work left them (application replay, cache_control = :none, $np)", true)
    elseif k == "none" && r == "kernel"
        isequal(p, 1) && return ("the caches as the work before the launch left them: one pass of kernel replay saves and restores " *
            "nothing (cache_control = :none, 1 pass)", true)
        return ("the passes can have started from different cache states: kernel replay with more than one pass saves and restores " *
            "the launch's memory between passes, and cache_control = :none does not flush the caches ($np)", false)
    end
    return ("$r replay, cache_control = :$k, $np", true)
end

Base.show(io::IO, c::CacheTraffic) = print(io, "CacheTraffic(", first(split(c.kernel, '(')), ": ", c.launches,
    c.launches == 1 ? " launch" : " launches", ", L2 from L1 ", _grouped(c.l2_read_sectors), " read / ", _grouped(c.l2_write_sectors),
    " write / ", _grouped(c.l2_atomic_sectors), " atomic sectors, DRAM ", _mib(c.dram_read_bytes), " read / ", _mib(c.dram_write_bytes),
    " written", ismissing(c.replay_mode) || ismissing(c.cache_control) ? ", cache settings unknown" : ", $(c.replay_mode) replay, :$(c.cache_control)", ")")

function Base.show(io::IO, ::MIME"text/plain", c::CacheTraffic)
    println(io, "CacheTraffic: ", first(split(c.kernel, '(')), " (", c.launches, c.launches == 1 ? " launch)" : " launches)")
    println(io, "  ", first(_cache_case(c)))
    haskey(c.notes, :tie) && println(io, "  launches tied ", c.notes[:tie])
    # a class known to be zero is left out; one whose requested sectors are unknown is shown as unknown
    shown = filter(r -> ismissing(r.requested) || r.requested != 0 || coalesce(r.l1_hits, 0) != 0, c.classes)
    if isempty(shown)
        println(io, "  no global or local memory traffic")
    else
        req(r) = ismissing(r.requested) ? "unknown" : _grouped(r.requested)
        w = maximum(r -> max(length(req(r)), length(_grouped(r.l1_hits))), shown)
        println(io, "  ", rpad("", 14), lpad("requested", w + 2), lpad("L1 hits", w + 2))
        for r in shown
            share = ismissing(r.requested) || ismissing(r.l1_hits) || r.requested == 0 ? "" :
                string("  (", round(100 * r.l1_hits / r.requested; digits = 1), " %)")
            println(io, "  ", rpad(replace(String(r.class), "_" => " "), 14), lpad(req(r), w + 2), lpad(_grouped(r.l1_hits), w + 2), share)
        end
        # why the unknown ones are unknown, once per reason
        unknown = [r.class for r in shown if ismissing(r.requested)]
        for why in unique([get(c.notes, k, "not known") for k in unknown])
            println(io, "  unknown (", join((replace(String(k), "_" => " ") for k in unknown if get(c.notes, k, "not known") == why), ", "), "): ", why)
        end
    end
    sec(n) = ismissing(n) ? "—" : n == 0 ? "0" : string(_grouped(n), " (", _mib(32n), ")")
    println(io, "  L2, sectors from L1: read ", sec(c.l2_read_sectors), ", write ", sec(c.l2_write_sectors), ", atomic ", sec(c.l2_atomic_sectors))
    haskey(c.notes, :l2_atomic_sectors) && println(io, "  atomic: ", c.notes[:l2_atomic_sectors])
    println(io, "  DRAM: read ", _mib(c.dram_read_bytes), ", written ", _mib(c.dram_write_bytes), " (while the launches ran, not only theirs)")
    if c.tie === :none
        print(io, "  checks: need the per-instruction counters of the same launches (`traffic`)")
        return
    end
    d = c.checks
    known(cls...) = reduce(_cache_add, (only(r.requested for r in c.classes if r.class === k) for k in cls))
    loads_ref = known(:global_load, :local_load) - reduce(_cache_add, (r.l1_hits for r in c.classes if r.class in (:global_load, :local_load)))
    function line(k, what, ref, bound)
        x = d[k]
        ismissing(x) && return "unknown: " * get(c.notes, k, "an input is missing")
        x == 0 && return "$what equal to $bound ($(_grouped(ref)))"
        x < 0 && k !== :atomics && return "$what $(_grouped(-x)) below $bound ($(_grouped(ref)))"
        return "$what $(_grouped(abs(x))) $(x > 0 ? "ABOVE" : "below") $bound ($(_grouped(ref))): $_CACHE_MODEL"
    end
    println(io, "  loads:   ", line(:loads, "L2 reads", loads_ref, "requested − L1 hits"))
    println(io, "  stores:  ", line(:stores, "L2 writes", known(:global_store, :local_store), "requested"))
    print(io, "  atomics: ", line(:atomics, "L2 atomics", known(:global_atomic), "requested"))
end
_cache_add(a, b) = a + b    # `missing` stays `missing`
