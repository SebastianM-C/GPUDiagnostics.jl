# ── Report layer: flat dicts for manifests, readable summaries, Tables.jl ──────────────────
#
# Every consumer of this package has to reduce its results into something storable and
# something readable. `diagnostics_dict` is the storable form: a flat `Dict{String, Any}` of
# TOML-safe scalars (Int / Float64 / Bool / String, or vectors of those) under stable keys — a
# key is only added within a schema version, and a value the backend could not report (`missing`) is
# OMITTED rather than written as a sentinel, so manifests written months apart merge and
# compare by key. `show(io, MIME"text/plain"(), x)` is the readable form of the same content.

"""
    GPUDIAGNOSTICS_SCHEMA

Version of the key layout [`diagnostics_dict`](@ref) writes. Every dict carries it under
`"gpudiagnostics_schema"` (unprefixed, so a manifest merging several dicts holds it once). Keys
are additive within a schema; version 2 introduces the unified hardware-counter layout. One value
changed meaning within version 2: since the `fp32_packed` class, `<prefix>fp32` of an instruction mix
leaves out CDNA packed FP32 (`v_pk_fma/mul/add_f32`), which it held before; a kernel without them
reads the same. One key became opt-in within version 2: `<prefix>hostname` of a [`host_snapshot`](@ref) is
written only with `hostname = true`.
"""
const GPUDIAGNOSTICS_SCHEMA = 2

"""
    diagnostics_dict(x; prefix = "") -> Dict{String, Any}

Flat, TOML-safe dictionary of a result — `KernelResources`, `KernelInstructionMix` /
`InstructionMix`, `IRMix`, `MemoryTraffic`, `CacheTraffic`, `FP64IssueFloor`, `PeakProbe`, `LaunchTimer`, `GPUTelemetry`,
`HWCounters`, `KernelTimes` —
with every key prefixed by `prefix` (the convention used by the first consumer: `kernel_`,
`kernel_mix_`, `kernel_ir_`, `sampler_`, `hw_`), ready to `merge!` into a run manifest.
Values are `Int`, `Float64`, `Bool`, `String` or vectors of those; `Symbol`s become strings;
a `missing` value is omitted (never written as a sentinel), as are `nothing` fields. Every
dict also carries `"gpudiagnostics_schema" => `[`GPUDIAGNOSTICS_SCHEMA`](@ref).

The instruction-mix dict does not include the IR counts: call
`diagnostics_dict(m.ir; prefix = "kernel_ir_")` for those, so the two key families stay
separately prefixed.
"""
function diagnostics_dict end

_dictval(x::Symbol) = String(x)
_dictval(x::Union{Integer, AbstractFloat, Bool, AbstractString}) = x
_dictval(x::AbstractVector) = [_dictval(v) for v in x]
_dictval(x) = string(x)

function _put!(d::Dict{String, Any}, prefix::AbstractString, k, v)
    (v === missing || v === nothing) && return d
    d[prefix * String(k)] = _dictval(v)
    return d
end
_newdict() = Dict{String, Any}("gpudiagnostics_schema" => GPUDIAGNOSTICS_SCHEMA)

# ---- KernelResources
function diagnostics_dict(r::KernelResources; prefix::AbstractString = "")
    d = _newdict()
    for k in (:name, :block_size, :block_size_source, :registers, :local_mem_bytes, :shared_mem_bytes, :const_mem_bytes, :max_threads_per_block)
        _put!(d, prefix, k, getfield(r, k))
    end
    if !isempty(r.launched_block_sizes)   # threads per block and their launch counts, most launches first
        _put!(d, prefix, :launched_block_sizes, first.(r.launched_block_sizes))
        _put!(d, prefix, :launched_block_size_launches, last.(r.launched_block_sizes))
    end
    if !ismissing(r.occupancy)
        o = r.occupancy
        for k in (:active_blocks_per_sm, :active_warps_per_sm, :max_warps_per_sm, :warp_size, :max_threads_per_sm, :shared_mem_per_sm)
            _put!(d, prefix, k, getfield(o, k))
        end
        _put!(d, prefix, :occupancy, o.fraction)
    end
    for (k, v) in r.isa
        _put!(d, prefix, "isa_" * k, v)
    end
    return d
end

# ---- instruction mix
function diagnostics_dict(m::InstructionMix; prefix::AbstractString = "")
    d = _newdict()
    for k in (:vendor, :total, :fp64, :coverage, :unclassified, :blocks, :hot_loop_confidence, :llvm_loops_agree, :line_info)
        _put!(d, prefix, k, getfield(m, k))
    end
    _put!(d, prefix, :loops, length(m.loops))
    for c in MIX_CLASSES
        _put!(d, prefix, c, m.counts[c])
    end
    for c in MEMORY_CLASSES
        _put!(d, prefix, "mem_" * String(c), m.memory[c])
    end
    if m.hot_loop !== nothing
        h = m.hot_loop
        _put!(d, prefix, :hot_loop_total, h.total)
        _put!(d, prefix, :hot_loop_fp64, _fp64_total(h.counts))
        _put!(d, prefix, :hot_loop_depth, h.depth)
        for c in MIX_CLASSES
            _put!(d, prefix, "hot_loop_" * String(c), h.counts[c])
        end
        for c in MEMORY_CLASSES
            _put!(d, prefix, "hot_loop_mem_" * String(c), h.memory[c])
        end
    end
    return d
end
# ---- measured memory traffic
# The measured counterpart of the mix's `mem_*` keys: executions per class, and the sectors the
# accesses addressed per address space. A sector total is written only when it is one: every
# labelled access was classified (`unclassified` is 0, so no sector-carrying instruction is outside
# `accesses`), and every access that went to that space, or to a space the profile does not
# resolve, has the value. A kernel without such an access then has 0.
function diagnostics_dict(t::MemoryTraffic; prefix::AbstractString = "")
    d = _newdict()
    _put!(d, prefix, :traffic_kernel, t.kernel)
    for k in (:launches, :executed, :samples, :unclassified, :line_info)
        _put!(d, prefix, "traffic_" * String(k), getfield(t, k))
    end
    for c in TRAFFIC_CLASSES
        _put!(d, prefix, "traffic_" * String(c), t.memory[c])
    end
    total(f, space) = !isequal(t.unclassified, 0) || any(m -> m.accessed > 0 && m.space in (space, :generic) && ismissing(f(m)), t.accesses) ?
        missing : sum(skipmissing(f(m) for m in t.accesses); init = 0)
    _put!(d, prefix, :traffic_sectors_global, total(m -> m.sectors, :global))
    _put!(d, prefix, :traffic_sectors_global_ideal, total(m -> m.sectors_ideal, :global))
    _put!(d, prefix, :traffic_sectors_local, total(m -> m.local_sectors, :local))
    return d
end

# ---- what the caches did with a kernel's traffic
"""
    diagnostics_dict(c::CacheTraffic; prefix = "") -> Dict{String, Any}

The per-kernel cache view ([`cache_traffic`](@ref)) as flat keys under the stem `caches_`,
each written only when its value is known (a `missing` one is left out, never written as 0):

- `caches_kernel` (the profiler's full name), `caches_launches`, `caches_dispatch_ids` (the
  raw page's IDs of the launches summed, a vector), `caches_cache_control`,
  `caches_replay_mode`, `caches_passes` (replay passes per launch);
- `caches_requested_global_load`, `caches_requested_local_load`, `caches_requested_global_store`,
  `caches_requested_local_store`, `caches_requested_global_atomic` — sectors requested per
  class (only with the per-instruction counters);
- `caches_l1_hits_global_load`, `caches_l1_hits_local_load` — load sectors L1 served;
- `caches_l2_read_sectors`, `caches_l2_write_sectors`, `caches_l2_atomic_sectors` — sectors L2
  received from L1 (atomics and reductions are one key, as in [`CacheTraffic`](@ref): when only
  one of the two was collected the key is left out, and the result's `notes` keep the half
  there is);
- `caches_dram_read_bytes`, `caches_dram_write_bytes`;
- `caches_check_loads`, `caches_check_stores`, `caches_check_atomics` — the checks of
  [`CacheTraffic`](@ref) (`checks`). The model of the counters expects at most 0, at most 0
  and 0; a value outside is inconsistent with it and does not say why (see
  [`cache_traffic`](@ref)).

The reasons a value is unknown (`CacheTraffic.notes`) are not written.

Plus `"gpudiagnostics_schema"`, as every dict.
"""
function diagnostics_dict(c::CacheTraffic; prefix::AbstractString = "")
    d = _newdict()
    _put!(d, prefix, :caches_kernel, c.kernel)
    _put!(d, prefix, :caches_launches, c.launches)
    _put!(d, prefix, :caches_dispatch_ids, c.dispatch_ids)
    _put!(d, prefix, :caches_cache_control, c.cache_control)
    _put!(d, prefix, :caches_replay_mode, c.replay_mode)
    _put!(d, prefix, :caches_passes, c.passes)
    for r in c.classes
        _put!(d, prefix, "caches_requested_" * String(r.class), r.requested)
        r.class in (:global_load, :local_load) && _put!(d, prefix, "caches_l1_hits_" * String(r.class), r.l1_hits)
    end
    for k in (:l2_read_sectors, :l2_write_sectors, :l2_atomic_sectors, :dram_read_bytes, :dram_write_bytes)
        _put!(d, prefix, "caches_" * String(k), getfield(c, k))
    end
    for k in (:loads, :stores, :atomics)
        _put!(d, prefix, "caches_check_" * String(k), c.checks[k])
    end
    return d
end
function diagnostics_dict(m::KernelInstructionMix; prefix::AbstractString = "")
    d = diagnostics_dict(m.mix; prefix)
    for k in (:name, :target, :native, :registers)
        _put!(d, prefix, k, getfield(m, k))
    end
    return d
end
function diagnostics_dict(m::IRMix; prefix::AbstractString = "")
    d = _newdict()
    for k in (:target, :total, :fp64)
        _put!(d, prefix, k, getfield(m, k))
    end
    for c in IR_CLASSES
        _put!(d, prefix, c, m.counts[c])
    end
    if !ismissing(m.allocas)     # a backend that does not report allocas: no keys, not zeros
        _put!(d, prefix, :allocas, length(m.allocas))
        # an alloca of run-time size has no byte count: the sum is then unknown, not smaller
        _put!(d, prefix, :alloca_bytes, any(a -> ismissing(a.bytes), m.allocas) ? missing : sum(a -> a.bytes, m.allocas; init = 0))
        _put!(d, prefix, :allocas_dynamic_index, count(a -> :dynamic_index in a.reasons, m.allocas))
        _put!(d, prefix, :allocas_escaping, count(a -> :escapes in a.reasons, m.allocas))
    end
    return d
end
function diagnostics_dict(f::FP64IssueFloor; prefix::AbstractString = "")
    d = _newdict()
    for k in fieldnames(FP64IssueFloor)
        _put!(d, prefix, k, getfield(f, k))
    end
    return d
end

# ---- LaunchTimer: one vector per statistic, in ascending device order (the layout the first
# consumer's manifests already use).
function diagnostics_dict(p::PeakProbe; prefix::AbstractString = "")
    d = _newdict()
    for k in fieldnames(PeakProbe)
        _put!(d, prefix, k, getfield(p, k))
    end
    return d
end

function diagnostics_dict(t::LaunchTimer; prefix::AbstractString = "")
    d = _newdict()
    lt = launch_times(t)
    devs = sort!(collect(keys(lt)))
    isempty(devs) && return d
    per = [lt[dv] for dv in devs]
    _put!(d, prefix, :devices, devs)
    _put!(d, prefix, :launches, map(length, per))
    _put!(d, prefix, :s, map(sum, per))
    _put!(d, prefix, :first_s, map(first, per))
    _put!(d, prefix, :median_s, map(v -> Float64(Statistics.median(v)), per))
    _put!(d, prefix, :max_s, map(maximum, per))
    return d
end

# ---- KernelTimes: under their own stem `times_` (so that they do not collide with LaunchTimer's
# keys under one prefix): the block's figures, then one vector per scalar row field, in row order.
# The per-row block-size vectors are not written: a dict value is a scalar or a vector of scalars.
const _KERNEL_TIMES_BLOCK_KEYS = (:wall_s, :busy_s, :kernel_s, :overlap_s, :outside_s, :launches, :status, :reason, :detail)
const _KERNEL_TIMES_ROW_KEYS = (:entry, :name, :signature, :device, :matched, :launches, :total_s, :median_s, :min_s, :max_s, :share)
function diagnostics_dict(t::KernelTimes; prefix::AbstractString = "")
    d = _newdict()
    for k in _KERNEL_TIMES_BLOCK_KEYS
        _put!(d, prefix, "times_" * String(k), getfield(t, k))
    end
    for k in _KERNEL_TIMES_ROW_KEYS
        _put!(d, prefix, "times_kernel_" * String(k), [getfield(r, k) for r in t.rows])
    end
    return d
end

# ---- GPUTelemetry: the stats plus the sampling provenance
function diagnostics_dict(t::GPUTelemetry; prefix::AbstractString = "", kwargs...)
    d = _newdict()
    for k in (:ticks, :dt, :window, :first_sample_s, :starved, :counters)
        _put!(d, prefix, k, getfield(t, k))
    end
    for (k, v) in gpu_telemetry_stats(t; kwargs...)
        _put!(d, prefix, k, v)
    end
    return d
end

# ---- HWCounters: the summary, prefixed
function diagnostics_dict(rc::HWCounters; prefix::AbstractString = "")
    d = _newdict()
    for (k, v) in hw_counter_summary(rc)
        _put!(d, prefix, k, v)
    end
    return d
end

# ── Readable summaries ──────────────────────────────────────────────────────────────────────

_fmt3(x) = ismissing(x) ? "—" : string(round(x; digits = 3))

function _show_counts(io, counts, classes; indent = "  ")
    nz = [c for c in classes if counts[c] != 0]
    isempty(nz) && return println(io, indent, "(no instructions)")
    w = maximum(length(String(c)) for c in nz)
    for c in nz
        println(io, indent, rpad(String(c), w + 2), counts[c])
    end
    return nothing
end

Base.show(io::IO, m::InstructionMix) = print(io, "InstructionMix(", m.vendor, ": ", m.total, " instructions, fp64 ", m.fp64,
    ", coverage ", _fmt3(m.coverage), ", ", length(m.loops), " loops",
    m.hot_loop === nothing ? "" : ", hot loop $(m.hot_loop.total) ($(m.hot_loop_confidence))", ")")
function Base.show(io::IO, ::MIME"text/plain", m::InstructionMix)
    println(io, "InstructionMix (", m.vendor, "): ", m.total, " instructions in ", m.blocks, " blocks, coverage ",
        _fmt3(m.coverage), ", ", length(m.loops), " loop", length(m.loops) == 1 ? "" : "s",
        m.hot_loop === nothing ? ", no hot loop" : ", hot loop $(m.hot_loop.header) (confidence $(m.hot_loop_confidence))")
    # class × column table: whole kernel, then the hot loop (all / own blocks), then the other loops
    cols = Pair{String, MixCounts}["total (static)" => m.counts]
    if m.hot_loop !== nothing
        push!(cols, "hot loop" => m.hot_loop.counts, "hot loop excl." => m.hot_loop.exclusive_counts)
    end
    for l in m.loops
        (m.hot_loop !== nothing && l.header == m.hot_loop.header) && continue
        push!(cols, "$(l.header) d$(l.depth)" => l.counts)
    end
    w(nm) = max(16, length(nm) + 2)
    println(io, rpad("class", 14), join(lpad(first(c), w(first(c))) for c in cols))
    for c in MIX_CLASSES
        any(cnt[c] != 0 for (_, cnt) in cols) || continue
        println(io, rpad(String(c), 14), join(lpad(string(cnt[c]), w(nm)) for (nm, cnt) in cols))
    end
    println(io, rpad("fp64 (all)", 14), join(lpad(string(_fp64_total(cnt)), w(nm)) for (nm, cnt) in cols))
    println(io, rpad("TOTAL", 14), join(lpad(string(sum(cnt)), w(nm)) for (nm, cnt) in cols))
    if !isempty(m.loops)
        println(io, "loop nest (largest first; total = one pass, nested loops counted once; excl = own blocks):")
        for l in m.loops
            println(io, "  ", rpad(l.header, 12), " depth ", l.depth, "  blocks ", lpad(l.blocks, 4), "  total ", lpad(l.total, 6),
                "  excl ", lpad(l.exclusive_total, 6), "  fp64 ", lpad(_fp64_total(l.counts), 5), "  waits ", lpad(l.counts.wait, 4),
                "  loads ", lpad(l.counts.mem_load, 4))
        end
    end
    _show_memory(io, m, cols)
    other = sort!([(k, v) for (k, v) in m.opcodes if _classify(k, m.vendor) in (:other, :unclassified)]; by = x -> -x[2])
    isempty(other) || print(io, "'other': ", join(("$k×$v" for (k, v) in other[1:min(end, 10)]), ", "))
    isempty(m.unclassified_opcodes) || print(io, "\nunclassified: ", join(("$k×$v" for (k, v) in sort!(collect(m.unclassified_opcodes); by = x -> -x[2])), ", "))
    return nothing
end
# The memory breakdown for the same columns as the class table (loops have `memory`; the whole
# kernel's is `m.memory`), then the top local-memory sites.
function _show_memory(io, m::InstructionMix, cols)
    mems = map(cols) do (nm, _)
        nm == "total (static)" ? m.memory :
        nm == "hot loop" ? m.hot_loop.memory :
        nm == "hot loop excl." ? nothing :
        (i = findfirst(l -> startswith(nm, l.header * " "), m.loops); i === nothing ? nothing : m.loops[i].memory)
    end
    keep = [i for (i, mm) in enumerate(mems) if mm !== nothing]
    nz = [c for c in MEMORY_CLASSES if !endswith(String(c), "_bytes") && any(mems[i][c] != 0 for i in keep)]
    isempty(nz) && return nothing
    w(nm) = max(16, length(nm) + 2)
    println(io, "memory instructions by space (static; spill ⊆ local):")
    println(io, rpad("", 14), join(lpad(first(cols[i]), w(first(cols[i]))) for i in keep))
    for c in nz
        println(io, rpad(String(c), 14), join(lpad(string(mems[i][c]), w(first(cols[i]))) for i in keep))
    end
    sites = memory_sites(m)
    if !isempty(sites)
        println(io, "local-memory sites", m.line_info ? "" : " (no line information in the listing)", ":")
        for r in sites[1:min(end, 8)]
            println(io, "  ", rpad(r.site, 40), " ", lpad(r.accesses, 4), " accesses (", r.loads, " ld, ", r.stores, " st",
                r.spills > 0 ? ", $(r.spills) spill" : "", ")", r.hot_loop > 0 ? ", $(r.hot_loop) in the hot loop" : "")
        end
        length(sites) > 8 && println(io, "  … ", length(sites) - 8, " more (memory_sites)")
    end
    return nothing
end

Base.show(io::IO, m::KernelInstructionMix) = print(io, "KernelInstructionMix(", m.name, " for ", m.target,
    m.native ? "" : " (cross-compiled)", ": ", m.total, " instructions, fp64 ", m.fp64,
    m.hot_loop === nothing ? "" : ", hot loop $(m.hot_loop.total)", ")")
function Base.show(io::IO, mime::MIME"text/plain", m::KernelInstructionMix)
    println(io, "KernelInstructionMix: ", m.name, " for ", m.target, m.native ? " (this device)" : " (cross-compiled)",
        ", registers ", ismissing(m.registers) ? "— (not in the listing)" : string(m.registers))
    show(io, mime, m.mix)
    if m.ir !== nothing
        println(io)
        show(io, mime, m.ir)
    end
    return nothing
end
Base.show(io::IO, m::IRMix) = print(io, "IRMix(", m.target, ": ", m.total, " IR ops, fp64 ", m.fp64, ", ", length(m.functions), " functions)")
function Base.show(io::IO, ::MIME"text/plain", m::IRMix)
    println(io, "IRMix (optimized LLVM IR for ", m.target, "): ", m.total, " ops in ", length(m.functions), " functions, fp64 ", m.fp64)
    _show_counts(io, m.counts, IR_CLASSES)
    if !ismissing(m.allocas) && !isempty(m.allocas)
        println(io, "allocas left in memory (", length(m.allocas), "):")
        for a in m.allocas[1:min(end, 10)]
            site = _alloca_site(a)
            println(io, "  ", rpad(isempty(a.name) ? "(unnamed)" : a.name, 18), " ", rpad(a.type, 22), " ", lpad(_fmt_bytes(a.bytes), 8), "  ",
                isempty(a.reasons) ? "constant offsets" : join(a.reasons, ", "),
                isempty(a.escapes) ? "" : " → " * join(a.escapes, ", "), site === nothing ? "" : "  at " * _site_string(site),
                "  in ", first(a.function_name, 32), length(a.function_name) > 32 ? "…" : "")
        end
        length(m.allocas) > 10 && println(io, "  … ", length(m.allocas) - 10, " more")
    end
    return nothing
end
# The site to name for an alloca: its first access through a run-time index, else its first
# access, else the first call its address is passed to.
function _alloca_site(a::IRAlloca)
    isempty(a.sites) && return nothing
    i = something(findfirst(s -> s.dynamic && s.op !== :call, a.sites), findfirst(s -> s.op !== :call, a.sites), 1)
    return user_frame(a.sites[i].stack)
end
function Base.show(io::IO, f::FP64IssueFloor)
    print(io, "FP64IssueFloor(", f.scope, ": ", f.fp64_per_slot, " FP64/slot × ", f.n_slots, " slots at ",
        round(f.peak_fp64_flops / 1e12; digits = 2), " TFLOP/s ⇒ ", round(f.floor_s * 1e3; digits = 3), " ms",
        ismissing(f.fp64_issue_fraction) ? "" : " = $(round(100 * f.fp64_issue_fraction; digits = 1)) % of the launch", ")")
end
function Base.show(io::IO, ::MIME"text/plain", f::FP64IssueFloor)
    show(io, f)
    print(io, "\n  confidence ", f.confidence, "\n  assumptions: ", f.assumptions)
    return nothing
end
function Base.show(io::IO, p::PeakProbe)
    print(io, "PeakProbe(", p.eltype, ": ", round(p.flops / 1e12; digits = 3), " TFLOP/s at ", p.chains,
        " chains × ", p.n_threads, " threads, best of ", p.trials, ", ", length(p.sweep_flops), "-point sweep",
        p.under_profiler === nothing ? "" : ", UNDER $(p.under_profiler): not a peak", ")")
end
function Base.show(io::IO, ::MIME"text/plain", p::PeakProbe)
    show(io, p)
    print(io, "\n  workgroup ", p.workgroup, ", ", p.n_iters, " iterations per chain, ",
        round(p.best_s * 1e3; digits = 1), " ms per launch",
        p.capacity === missing ? "" : ", resident capacity $(p.capacity) threads")
    for (c, n, f) in zip(p.sweep_chains, p.sweep_n_threads, p.sweep_flops)
        print(io, "\n  ", lpad(c, 3), " chains × ", lpad(n, 9), " threads: ", round(f / 1e12; digits = 3), " TFLOP/s",
            (c == p.chains && n == p.n_threads) ? "  ←" : "")
    end
    return nothing
end
function Base.show(io::IO, t::LaunchTimer)
    n = sum(length, values(t.lanes); init = 0)
    print(io, "LaunchTimer(", n, " launches on ", length(t.lanes), " device", length(t.lanes) == 1 ? "" : "s", ")")
end
function Base.show(io::IO, ::MIME"text/plain", t::LaunchTimer)
    lt = launch_times(t)
    if isempty(lt)
        print(io, "LaunchTimer: no launches recorded")
        return nothing
    end
    println(io, "LaunchTimer: per-launch device time")
    println(io, "  ", rpad("device", 8), rpad("launches", 10), rpad("first_s", 12), rpad("median_s", 12), rpad("max_s", 12), "total_s")
    for dv in sort!(collect(keys(lt)))
        v = lt[dv]
        println(io, "  ", rpad(dv, 8), rpad(length(v), 10), rpad(round(first(v); sigdigits = 4), 12),
            rpad(round(Statistics.median(v); sigdigits = 4), 12), rpad(round(maximum(v); sigdigits = 4), 12), round(sum(v); sigdigits = 4))
    end
    return nothing
end
function Base.show(io::IO, ::MIME"text/plain", t::GPUTelemetry)
    println(io, "GPUTelemetry: ", t.ticks, " ticks at dt = ", t.dt, " s over ", round(t.window; digits = 2), " s",
        ismissing(t.first_sample_s) ? "" : ", first sample after $(round(t.first_sample_s; digits = 2)) s",
        t.starved ? " — STARVED (stats unreliable)" : "")
    println(io, "  columns: ", join(String.(t.columns), ", "))
    st = gpu_telemetry_stats(t)
    for k in sort!(collect(keys(st)))
        (endswith(k, "_mean") || endswith(k, "_peak")) || continue
        println(io, "  ", rpad(k, 26), round(st[k]; sigdigits = 5))
    end
    return nothing
end

# ── Tables.jl on GPUTelemetry ───────────────────────────────────────────────────────────────
#
# `GPUTelemetry` is already a column table (a `Symbol`-indexed matrix); declaring the interface
# lets DataFrames, CSV.jl, Arrow and every plotting package consume it directly.

Tables.istable(::Type{GPUTelemetry}) = true
Tables.columnaccess(::Type{GPUTelemetry}) = true
Tables.columns(t::GPUTelemetry) = t
Tables.columnnames(t::GPUTelemetry) = t.columns
Tables.getcolumn(t::GPUTelemetry, nm::Symbol) = t[nm]
Tables.getcolumn(t::GPUTelemetry, i::Int) = t.samples[:, i]
Tables.schema(t::GPUTelemetry) = Tables.Schema(t.columns, fill(Float64, length(t.columns)))
