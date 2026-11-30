# ── What the caches did with a kernel's memory traffic ───────────────────────────────────────
#
# The per-instruction page says which lines request which sectors (`memory_traffic`); the kernel-level
# counters of the `:caches` preset say what L1, L2 and DRAM did with all of it. Nothing here is shared
# out to lines: the view is per kernel, per class at L1 and per direction at L2 and DRAM, because that
# is how the counters are split. The two pages are of one collection, so the requested sectors and the
# cache counters can be held against each other: those are the checks.

"""
    CACHE_CLASSES

The rows of [`CacheTraffic`](@ref)`.classes`: `:global_load`, `:local_load`, `:global_store`,
`:local_store` and `:global_atomic` (atomics and reductions). They are the classes of
[`TRAFFIC_CLASSES`](@ref) that go through L1's tag stage and on to L2: a generic access is in
the class of the space it went to, and shared memory is not in the view.
"""
const CACHE_CLASSES = (:global_load, :local_load, :global_store, :local_store, :global_atomic)
const _CacheClassRow = @NamedTuple{class::Symbol, requested::Union{Missing, Int}, l1_hits::Union{Missing, Int}}
const _CacheChecks = @NamedTuple{loads::Union{Missing, Int}, stores::Union{Missing, Int}, atomics::Union{Missing, Int}}

"""
    CacheTraffic

Result of [`cache_traffic`](@ref): what the caches did with one kernel's memory traffic over
the launches it sums, from Nsight Compute's kernel-level counters (the `:caches` preset of
[`COUNTER_SETS`](@ref)). Fields:

- `kernel` — the profiler's name of the kernel; `launches` — the launches summed;
  `dispatch_ids` — their IDs on the raw page;
- `classes` — one row per class of [`CACHE_CLASSES`](@ref), always all five and in that order,
  a `Vector` of one `NamedTuple` type with `class`, `requested` (the 32-byte sectors the
  class's accesses addressed, summed from the per-instruction page: `missing` without a
  [`MemoryTraffic`](@ref) of the same launches) and `l1_hits` (sectors of the loads found in
  L1: `missing` for stores and atomics, where L1 passes every sector on to L2, and when the
  counter was not collected);
- `l2_read_sectors`, `l2_write_sectors`, `l2_atomic_sectors` — the sectors L2 received from L1
  for reads, writes, and atomics and reductions together
  (`lts__t_sectors_srcunit_tex_op_{read,write,atom,red}`);
- `dram_read_bytes`, `dram_write_bytes` — what DRAM read and wrote while the launches ran
  (`dram__bytes_read`, `dram__bytes_write`);
- `checks` — the two pages held against each other, `(; loads, stores, atomics)`, each the
  L2 count minus what the requested sectors allow, `missing` without the traffic or a counter:
  `loads` is L2 reads minus (requested loads − L1 hits), `stores` is L2 writes minus requested
  stores, `atomics` is L2 atomics minus requested atomics. See [`cache_traffic`](@ref) for what
  each should be;
- `cache_control`, `replay_mode` — the collection's settings, from its provenance (`missing`
  when the provenance does not say: the view then does not know which cache state the passes
  started from).

A value the collection lacks is `missing`, never 0.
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
end

# A kernel-level counter summed over the launches `rows` of `h`, in base units: `missing` when it was
# not collected or one launch lacks it.
function _cache_counter(h::HWCounters, rows, name::String, unit::String)
    haskey(h, name) || return missing
    u = get(h.units, name, missing)
    ismissing(u) || u == unit || throw(ArgumentError("cache_traffic: $name is in $u, expected $unit: export the raw page with " *
        "`--print-units base`, as hw_counter_command and hw_counter_export_command do"))
    vs = h[name][rows]
    any(ismissing, vs) && return missing
    return round(Int, sum(vs; init = 0.0))
end
_cache_add(a, b) = a + b    # `missing` stays `missing`

# The sectors each class requested, from the joined per-instruction counters. A class is `missing` when one of its
# accesses that ran has no sector count, or when the profile labels accesses the classes have no place for.
function _cache_requested(t::MemoryTraffic)
    req = Dict{Symbol, Union{Missing, Int}}(c => 0 for c in CACHE_CLASSES)
    isequal(t.unclassified, 0) || return Dict{Symbol, Union{Missing, Int}}(c => missing for c in CACHE_CLASSES)
    for m in t.accesses
        m.accessed > 0 || continue
        op = m.access.op
        if m.space === :global
            c = op === :load ? :global_load : op === :store ? :global_store : :global_atomic
            req[c] = _cache_add(req[c], m.sectors)
        elseif m.space === :local
            # PTX has no atomic on a local address: one the profile files there is a store, as in the static breakdown
            c = op === :load ? :local_load : :local_store
            req[c] = _cache_add(req[c], m.local_sectors)
        elseif m.space === :generic
            # an access that ran in a space the profile does not name: its sectors cannot be placed
            for c in (op === :load ? (:global_load, :local_load) : op === :store ? (:global_store, :local_store) : (:global_atomic,))
                req[c] = missing
            end
        end                                     # shared memory: not in this view
    end
    return req
end

"""
    cache_traffic(h::HWCounters; traffic = nothing) -> CacheTraffic

What the caches did with the memory traffic of the launches of one kernel, from a collection
with the `:caches` preset ([`COUNTER_SETS`](@ref)): `h` is one kernel's entry of
[`hw_counter_kernels`](@ref) (or a [`hw_counters`](@ref) result). NVIDIA only. Each launch is
read on its own and the launches are summed.

Without `traffic` every launch of `h` is summed and the classes have no requested sectors.
With `traffic`, a [`MemoryTraffic`](@ref) of the same collection ([`memory_traffic`](@ref) of
its source page, so the two pages describe the same launches: collect
`set = (:traffic, :caches)`), the view takes the launches the join took: the source page has
no launch ID, so `traffic.ordinals` (the position of each among the source page's launches of
the kernel's name) select the raw page's launches of that name in ID order. It throws an
`ArgumentError` when the names differ, when the traffic does not record its launches, and
when the raw page has fewer launches of the name than the largest ordinal (the two pages are
not of one collection). Executed counts are not used to tie launches: in kernels whose work
depends on timing (atomics, data-dependent loops) the two pages differed by up to 0.45 % (8 of
1,767 instructions in a small reduction launch, H100 NVL, Nsight Compute 2026.1.0).

The classes come with the sectors they requested, and the checks hold the two pages against
each other, per direction because L2 has no address space. Measured on Nsight Compute
2026.1.0 (H100 NVL, sm_90) and 2026.3.1 (H100 PCIe, sm_90, and A100 PCIe, sm_80) with
`(:traffic, :caches)` in one collection:

- `checks.loads ≤ 0`: L2 reads at most requested loads minus L1 hits. Equal on the A100 in
  every launch measured; on both H100 cards lower where many SMs read the same sectors at
  once, by about what the L2 Request Coalescer reports having merged before the L2 looked
  them up;
- `checks.stores ≤ 0`: L2 writes at most requested stores. Lower where two requests write
  parts of one sector, such as a misaligned or a stencil store (up to 17 % in the kernels of a
  particle-in-cell step);
- `checks.atomics == 0`: L2 atomics equal to the requested atomic sectors.

An excess (a positive `loads` or `stores`, a nonzero `atomics`) means the launches or passes
of the two pages do not tie: other launches than the join's, or counters collected in passes
that saw different work. It is printed and warned about, not hidden. A collection with more
metrics than these two presets can spread the counters of one check over several passes.

`cache_control` and `replay_mode` come from `h.provenance` (pass them to the reader). Kernel
replay with `cache_control = :all` describes the kernel alone, starting from empty caches.
Application replay with `:none` describes the kernel inside its step, with what the launches
before it left in the caches. Kernel replay with `:none` describes neither: each pass starts
from the cache state the tool's save and restore of memory left, and counters collected in
different passes saw different caches; building such a view warns. Without that provenance
the view says the setting is unknown.

DRAM bytes are what DRAM did while the launches ran: reads can exceed the sectors L2 was asked
for (a miss fetches at the context's L2 fetch granularity, `CU_LIMIT_MAX_L2_FETCH_GRANULARITY`),
and writes are not the launch's own stores (dirty sectors leave L2 when they are evicted,
during this launch or a later one). L2 hit and miss counters, the L2 counters of all sources,
an L2 hit rate and L1 store or atomic hits are not in the view; the memory-traffic page of the
docs says why.

```julia
cmd = hw_counter_command(NsightCompute(), `julia --project run.jl`; set = (:traffic, :caches),
    dir = "prof", name = "step", profile_from_start = false)
run(cmd); run(hw_counter_source_command("prof"; name = "step", output = "prof/step_source.csv"))
prov = Dict("counter_set" => (:traffic, :caches), "cache_control" => "all", "replay_mode" => "kernel")
hs = hw_counter_kernels("prof"; name = "step", provenance = prov)
t = memory_traffic(mix, hw_counter_instructions("prof/step_source.csv"))
c = cache_traffic(only(filter(h -> h.kernel == t.kernel, hs)); traffic = t)
c.classes, c.checks
```
"""
function cache_traffic(h::HWCounters; traffic::Union{Nothing, MemoryTraffic} = nothing)
    short = first(split(h.kernel, '('))
    h.vendor === :nvidia || throw(ArgumentError("cache_traffic: the cache counters are Nsight Compute's (the :caches preset); " *
        "this collection is $(h.vendor)'s"))
    any(c -> haskey(h, c), _NCU_CACHES) || throw(ArgumentError("cache_traffic: the collection of $short has none of the :caches " *
        "counters: collect `set = (:traffic, :caches)`"))
    ids = [d.id for d in h.dispatches]
    allunique(ids) || throw(ArgumentError("cache_traffic: launches of $short share an ID (several processes or devices in one " *
        "collection): which ones a join took cannot be told; read them separately"))
    order = sortperm(ids)
    rows = if traffic === nothing
        order
    else
        # whole names: two specializations of one kernel differ after the `(`
        traffic.kernel == h.kernel || throw(ArgumentError("cache_traffic: the traffic is of $(traffic.kernel), the counters of $(h.kernel)"))
        o = traffic.ordinals
        isempty(o) && throw(ArgumentError("cache_traffic: the traffic does not record which launches it joined (it was built " *
            "with a constructor of 0.8.0, or from entries that do not know their launch): join it with memory_traffic of " *
            "hw_counter_instructions"))
        allunique(o) || throw(ArgumentError("cache_traffic: the traffic joined launch $(first(filter(x -> count(==(x), o) > 1, o))) " *
            "of $short more than once"))
        maximum(o) <= length(order) || throw(ArgumentError("cache_traffic: the traffic joined launch $(maximum(o)) of $short and the " *
            "raw page has $(length(order)) launches of it: the two pages are not of one collection"))
        order[o]
    end
    sectors(name) = _cache_counter(h, rows, name, "sector")
    hits = Dict(:global_load => sectors(_NCU_CACHES[1]), :local_load => sectors(_NCU_CACHES[2]))
    req = traffic === nothing ? Dict{Symbol, Union{Missing, Int}}(c => missing for c in CACHE_CLASSES) : _cache_requested(traffic)
    classes = [(; class = c, requested = req[c], l1_hits = get(hits, c, missing)) for c in CACHE_CLASSES]
    l2r, l2w = sectors(_NCU_CACHES[3]), sectors(_NCU_CACHES[4])
    l2a = _cache_add(sectors(_NCU_CACHES[5]), sectors(_NCU_CACHES[6]))
    loads = l2r - ((req[:global_load] + req[:local_load]) - (hits[:global_load] + hits[:local_load]))
    checks = (; loads, stores = l2w - (req[:global_store] + req[:local_store]), atomics = l2a - req[:global_atomic])
    setting(k) = (v = get(h.provenance, k, missing); ismissing(v) ? missing : String(string(v)))
    c = CacheTraffic(h.kernel, length(rows), ids[rows], classes, l2r, l2w, l2a,
        _cache_counter(h, rows, "dram__bytes_read.sum", "byte"), _cache_counter(h, rows, "dram__bytes_write.sum", "byte"),
        checks, setting("cache_control"), setting("replay_mode"))
    isequal(c.replay_mode, "kernel") && isequal(c.cache_control, "none") && @warn("cache_traffic: $short was collected under kernel " *
        "replay without cache control: each replay pass started from the cache state the tool's save and restore of memory left, " *
        "so counters from different passes saw different caches. Collect with cache_control = :all (the kernel alone) or with " *
        "replay_mode = :application and cache_control = :none (the kernel inside its step)")
    for note in _cache_check_notes(c)
        @warn "cache_traffic: $short: $note"
    end
    return c
end

# The checks that failed, as sentences: an excess means the two pages describe different launches or passes.
function _cache_check_notes(c::CacheTraffic)
    notes = String[]
    tie = "the launches or passes of the two pages do not tie"
    d = c.checks
    coalesce(d.loads, 0) > 0 && push!(notes, "L2 received $(_grouped(d.loads)) more read sectors than the requested loads minus the L1 hits allow: $tie")
    coalesce(d.stores, 0) > 0 && push!(notes, "L2 received $(_grouped(d.stores)) more write sectors than the stores requested: $tie")
    coalesce(d.atomics, 0) > 0 && push!(notes, "L2 received $(_grouped(d.atomics)) more atomic sectors than the atomics requested: $tie")
    coalesce(d.atomics, 0) < 0 && push!(notes, "L2 received $(_grouped(-d.atomics)) fewer atomic sectors than the atomics requested, which no " *
        "kernel with a known answer showed")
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

# Which cache state the passes started from, in words; `false` when the passes saw different states.
function _cache_case(c::CacheTraffic)
    r, k = c.replay_mode, c.cache_control
    (ismissing(r) || ismissing(k)) && return ("cache control or replay mode unknown (not in the collection's provenance): which cache " *
        "state the passes started from is not known", true)
    k == "all" && return ("the kernel alone, from empty caches ($r replay, cache_control = :all)", true)
    r == "application" && k == "none" && return ("the kernel inside its step, with the caches the launches before it left " *
        "(application replay, cache_control = :none)", true)
    r == "kernel" && k == "none" && return ("kernel replay without cache control: the passes started from different cache states, " *
        "so the counters do not describe one consistent run", false)
    return ("$r replay, cache_control = :$k", true)
end

Base.show(io::IO, c::CacheTraffic) = print(io, "CacheTraffic(", first(split(c.kernel, '(')), ": ", c.launches,
    c.launches == 1 ? " launch" : " launches", ", L2 from L1 ", _grouped(c.l2_read_sectors), " read / ", _grouped(c.l2_write_sectors),
    " write / ", _grouped(c.l2_atomic_sectors), " atomic sectors, DRAM ", _mib(c.dram_read_bytes), " read / ", _mib(c.dram_write_bytes),
    " written", ismissing(c.replay_mode) || ismissing(c.cache_control) ? "" : ", $(c.replay_mode) replay, :$(c.cache_control)", ")")

function Base.show(io::IO, ::MIME"text/plain", c::CacheTraffic)
    println(io, "CacheTraffic: ", first(split(c.kernel, '(')), " (", c.launches, c.launches == 1 ? " launch)" : " launches)")
    println(io, "  ", first(_cache_case(c)))
    # without the requested sectors, the rows that have an L1 count (the loads); with them, the classes that moved anything
    known = !all(r -> ismissing(r.requested), c.classes)
    shown = filter(r -> known ? coalesce(r.requested, 0) != 0 || coalesce(r.l1_hits, 0) != 0 : !ismissing(r.l1_hits), c.classes)
    if isempty(shown)
        println(io, known ? "  no global or local memory traffic" : "  no L1 counters collected")
    else
        w = maximum(r -> max(length(_grouped(r.requested)), length(_grouped(r.l1_hits))), shown)
        println(io, "  ", rpad("", 14), lpad("requested", w + 2), lpad("L1 hits", w + 2))
        for r in shown
            share = ismissing(r.requested) || ismissing(r.l1_hits) || r.requested == 0 ? "" :
                string("  (", round(100 * r.l1_hits / r.requested; digits = 1), " %)")
            println(io, "  ", rpad(replace(String(r.class), "_" => " "), 14), lpad(_grouped(r.requested), w + 2), lpad(_grouped(r.l1_hits), w + 2), share)
        end
    end
    sec(n) = ismissing(n) ? "—" : n == 0 ? "0" : string(_grouped(n), " (", _mib(32n), ")")
    println(io, "  L2, sectors from L1: read ", sec(c.l2_read_sectors), ", write ", sec(c.l2_write_sectors), ", atomic ", sec(c.l2_atomic_sectors))
    println(io, "  DRAM: read ", _mib(c.dram_read_bytes), ", written ", _mib(c.dram_write_bytes), " (while the launches ran, not only theirs)")
    if all(r -> ismissing(r.requested), c.classes)
        print(io, "  checks: need the per-instruction counters of the same launches (`traffic`)")
        return
    end
    d = c.checks
    req(cls...) = reduce(_cache_add, (only(r.requested for r in c.classes if r.class === k) for k in cls))
    loads = req(:global_load, :local_load) - reduce(_cache_add, (r.l1_hits for r in c.classes if r.class in (:global_load, :local_load)))
    line(what, x, ref, bound) = ismissing(x) ? "—" : x == 0 ? "$what equal to $bound ($(_grouped(ref)))" :
        x < 0 ? "$what $(_grouped(-x)) below $bound ($(_grouped(ref)))" : "$what $(_grouped(x)) ABOVE $bound ($(_grouped(ref))): the launches or passes of the two pages do not tie"
    println(io, "  loads:   ", line("L2 reads", d.loads, loads, "requested − L1 hits"))
    println(io, "  stores:  ", line("L2 writes", d.stores, req(:global_store, :local_store), "requested"))
    print(io, "  atomics: ", ismissing(d.atomics) || d.atomics >= 0 ? line("L2 atomics", d.atomics, req(:global_atomic), "requested") :
        "L2 atomics $(_grouped(-d.atomics)) below requested ($(_grouped(req(:global_atomic)))), which no kernel with a known answer showed")
end
