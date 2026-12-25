# ── Per-kernel device time of a recorded block ────────────────────────────────────────────────
#
# The launch records of `compiled_kernels(f, backend; launches = true)` carry each launch's
# device-side duration; `kernel_times` adds them up per kernel. The block's own figures (wall time,
# the time any kernel ran, the plain sum) come from the `LaunchRecording`, which covers every
# launch of the block, whatever entries the caller passes.

# One row of the table: a fixed type, so a table without rows still has its columns.
const _KernelTimeRow = @NamedTuple{entry::Int, name::String, signature::String, device::Int, matched::Bool, launches::Int,
    total_s::Float64, median_s::Float64, min_s::Float64, max_s::Float64, share::Float64,
    block_sizes::Vector{Int}, block_size_launches::Vector{Int}}

"""
    KernelTimes

The per-kernel device time of a recorded block ([`kernel_times`](@ref)). `rows` is a Tables.jl row
table (a `KernelTimes` is one too), largest `total_s` first: one row per entry and device with at
least one launch, then one per name and device of the launches no entry holds:

- `entry` — the index of the entry in the vector of entries the table was made from (for
  `kernel_times(f, backend; pattern)`, the entries `compiled_kernels(f, backend; launches = true,
  pattern)` returns), so that two compilations with one name, signature and device stay apart; 0 for
  launches no entry holds;
- `name`, `signature` — the entry's; for launches of functions no entry holds (vendor library
  kernels, another task's kernel, a kernel object built before the block) the name in their records,
  `signature = ""` and `matched = false`. Those are grouped by name and device, so two such functions
  of one name share a row;
- `matched` — whether a recorded kernel holds the function;
- `device` — 1-based; `launches` — the records of the row;
- `total_s`, `median_s`, `min_s`, `max_s` — of the launches' device-side durations;
- `share` — `total_s / wall_s`;
- `block_sizes`, `block_size_launches` — the threads per block of its launches and how many
  launches had each, most launches first.

The block's figures, those of the process while `f` ran (the recording is process-wide):

- `wall_s` — the host wall time of the block, from the start of the recording to the end of the
  synchronization after `f` (when the recording did not run, the time `f` took);
- `busy_s` — the time at least one kernel ran, on any device (the union of the launches' intervals);
- `kernel_s` — the plain sum of every launch's duration;
- `overlap_s = kernel_s - busy_s` — kernel time beyond the time any kernel ran: k kernels running
  together for a time t add (k − 1) t. Kernels overlap on several streams of a device, where they
  share it, or on several devices, where they do not;
- `outside_s = wall_s - busy_s` — time in no kernel: host work, launch gaps, copies, synchronization;
- `launches` — the launch callbacks counted in the block's window (`LaunchRecording.launches`); the
  rows count records, which also hold kernels launched without a callback (a CUDA graph);
- `status`, `reason`, `detail` — those of the recording. When it is `:not_recorded`, `rows` is
  empty and `busy_s`, `kernel_s`, `overlap_s` and `outside_s` are `missing`.

`diagnostics_dict(t)` writes the block's figures and the status as `times_<field>` and each row
field but the two block-size vectors as a vector `times_kernel_<field>`, in row order (the report
layer docs list them).

Shares can sum to more than 1 when kernels overlap. A kernel's duration is the time from its start
to its end on the device: when kernels of other streams ran on the same device meanwhile, it includes
the time it shared the device, so it is not what the kernel would take alone. Durations are those of
the run, at the clocks the device held then. Stream ids are per context.
"""
struct KernelTimes
    rows::Vector{_KernelTimeRow}
    wall_s::Float64
    busy_s::Union{Missing, Float64}
    kernel_s::Union{Missing, Float64}
    overlap_s::Union{Missing, Float64}
    outside_s::Union{Missing, Float64}
    launches::Int
    status::Symbol
    reason::Union{Nothing, Symbol}
    detail::String
end

Base.length(t::KernelTimes) = length(t.rows)

"""
    kernel_times(f, backend; pattern = nothing) -> KernelTimes
    kernel_times(cks::AbstractVector{<:CompiledKernel}) -> KernelTimes

Per-kernel device time of a block of code: one row per kernel with launches, one per name and device
of the launches no entry holds (vendor library kernels, from `recording.unmatched`), and the block's
wall, busy, summed, overlapping and outside time (see [`KernelTimes`](@ref)).

The `f` form runs `f()` with launch recording on (as [`compiled_kernels`](@ref)`(f, backend;
launches = true)`, which needs the `:launch_records` capability) and returns its table: the way to
time code the caller does not own. It returns a table in every case once `f` has run: when `f`
looked up no kernel, or `pattern` keeps no entry, the unmatched rows and the block's figures remain;
when the launches were not recorded, the table has no rows, `wall_s` is the time `f` took, and
`status`, `reason` and `detail` say why (with a warning). An exception of `f` propagates.

The vector form takes the entries of one `compiled_kernels(…; launches = true)` call, possibly
filtered: the block's figures cover every launch anyway. An entry passed more than once (the same
`kernel` object) counts once, under the index of its first occurrence. It throws an `ArgumentError`
when the launches were not recorded (the caller holds `recording`), when the entries come from
several calls, or when there are none.

The recording holds CUDA.jl's CUPTI lock while `f` runs: a `CUDA.@profile` inside `f` is not supported,
and an `f` that waits for another task that calls `CUDA.@profile` never finishes (that task waits
for the lock). A `CUDA.@profile` on the same task inside `f` takes the recording's buffer, which then
stays allocated (4 MiB each time, with CUDA.jl 6.5); see [`compiled_kernels`](@ref).
"""
function kernel_times(f, backend::KA.Backend; pattern::Union{Regex, AbstractString, Nothing} = nothing)
    _require(backend, :kernel_inventory, :kernel_times)
    _require(backend, :launch_records, :kernel_times)
    ks, rec = _record_launches(f, backend)
    rec.status === :recorded || @warn "kernel_times: launches not recorded ($(rec.reason)): $(rec.detail)"
    pattern === nothing || (ks = filter(k -> occursin(pattern, k.name) || occursin(pattern, k.signature), ks))
    return _kernel_times(ks, rec)
end

function kernel_times(cks::AbstractVector{<:CompiledKernel})
    isempty(cks) && throw(ArgumentError("kernel_times: no kernels; kernel_times(f, backend) gives the table of a block that looked up none"))
    rec = first(cks).recording
    rec === nothing && throw(ArgumentError("kernel_times: launches were not asked for: compiled_kernels(f, backend; launches = true)"))
    all(k -> k.recording === rec, cks) || throw(ArgumentError("kernel_times: the kernels come from several compiled_kernels calls"))
    rec.status === :recorded ||
        throw(ArgumentError("kernel_times: launches were not recorded ($(rec.reason)): $(rec.detail)"))
    return _kernel_times(cks, rec)
end

function _kernel_times(cks, rec::LaunchRecording)
    wall = rec.wall_s
    rec.status === :recorded ||
        return KernelTimes(_KernelTimeRow[], wall, missing, missing, missing, missing, rec.launches, rec.status, rec.reason, rec.detail)
    row(entry, name, signature, device, matched, ls) = begin
        d = [l.duration_s for l in ls]
        sizes = _launched_block_sizes(ls)
        _KernelTimeRow((entry, name, signature, device, matched, length(ls), sum(d), Float64(Statistics.median(d)),
            minimum(d), maximum(d), wall > 0 ? sum(d) / wall : 0.0, first.(sizes), last.(sizes)))
    end
    rows = _KernelTimeRow[]
    counted = Set{Any}()                 # an entry passed twice (the same kernel object) counts once
    for (i, k) in enumerate(cks)
        k.kernel in counted && continue
        push!(counted, k.kernel)
        isempty(k.launches) && continue
        for dev in sort!(unique(l.device for l in k.launches))
            push!(rows, row(i, k.name, k.signature, dev, true, filter(l -> l.device == dev, k.launches)))
        end
    end
    groups = Dict{Tuple{String, Int}, Vector{KernelLaunch}}()
    for (name, l) in rec.unmatched
        push!(get!(() -> KernelLaunch[], groups, (name, l.device)), l)
    end
    for ((name, dev), ls) in sort!(collect(groups); by = first)
        push!(rows, row(0, name, "", dev, false, ls))
    end
    sort!(rows; by = r -> r.total_s, rev = true)
    busy, total = rec.busy_s, rec.kernel_s
    # The join keeps every record inside the block, so busy <= wall and busy <= total up to the
    # rounding of the sums, which the clamps absorb.
    return KernelTimes(rows, wall, busy, total, max(total - busy, 0.0), max(wall - busy, 0.0), rec.launches,
        rec.status, rec.reason, rec.detail)
end

_ms(x) = ismissing(x) ? "—" : string(round(x * 1e3; digits = 3))

function Base.show(io::IO, t::KernelTimes)
    t.status === :recorded || return print(io, "KernelTimes(not recorded: ", t.reason, ", ", round(t.wall_s * 1e3; sigdigits = 4), " ms)")
    print(io, "KernelTimes(", length(t.rows), " kernels, ", t.launches, " launches, ", round(t.busy_s * 1e3; sigdigits = 4),
        " ms busy of ", round(t.wall_s * 1e3; sigdigits = 4), " ms)")
end

function Base.show(io::IO, ::MIME"text/plain", t::KernelTimes)
    if t.status !== :recorded
        print(io, "KernelTimes: launches not recorded (", t.reason, "): ", t.detail, "\n  the block took ", _ms(t.wall_s), " ms")
        return nothing
    end
    us(x) = round(x * 1e6; sigdigits = 4)
    println(io, "KernelTimes: ", t.launches, " launches in ", _ms(t.wall_s), " ms of wall time")
    println(io, "  busy (a kernel ran) ", _ms(t.busy_s), " ms; kernel time summed ", _ms(t.kernel_s), " ms; overlap ",
        _ms(t.overlap_s), " ms; outside any kernel ", _ms(t.outside_s), " ms")
    isempty(t.detail) || println(io, "  ", t.detail)
    println(io, "  ", rpad("share", 8), rpad("total_ms", 11), rpad("launches", 10), rpad("median_us", 11), rpad("block", 16), "kernel")
    for r in t.rows
        blocks = join(("$(b)×$(n)" for (b, n) in zip(r.block_sizes, r.block_size_launches)), ",")
        println(io, "  ", rpad(round(r.share; digits = 3), 8), rpad(_ms(r.total_s), 11), rpad(r.launches, 10),
            rpad(us(r.median_s), 11), rpad(blocks, 16), r.matched ? "" : "(not an entry) ", r.name,
            r.device == 1 ? "" : "  [device $(r.device)]")
    end
    print(io, "  Shares can sum to more than 1 when kernels overlap; a kernel's duration includes the time it shared\n",
        "  its device with other streams' kernels; durations are this run's, at the clocks the device held;\n",
        "  the recording is process-wide: other tasks' launches during the block are in it.")
    return nothing
end

# Tables.jl: a row table over `rows`.
Tables.istable(::Type{KernelTimes}) = true
Tables.rowaccess(::Type{KernelTimes}) = true
Tables.rows(t::KernelTimes) = t.rows
Tables.schema(::KernelTimes) = Tables.Schema(fieldnames(_KernelTimeRow), fieldtypes(_KernelTimeRow))

"""
    kernel_times_by_kernel(t::KernelTimes; group = kernel_group) -> Vector{NamedTuple}

The rows of a [`KernelTimes`](@ref) summed per group, the twin of [`hw_counter_by_kernel`](@ref)
for device time: one row per group, largest `total_s` first, with

- `group` — the group's name;
- `kernels` — the distinct names of the rows it holds; `rows` — their indices in `t.rows`;
- `launches`, `total_s` — summed over its rows, on every device;
- `share` — `total_s / t.wall_s`, as the rows' shares (they can sum to more than 1 when kernels
  overlap);
- `min_s`, `max_s` — the shortest and longest launch of the group. A median of the group's
  launches is not here: the rows keep their own medians, not their launches.

`group` is called as `group(name, signature)`, with the row's `name` and `signature`. The
default [`kernel_group`](@ref) uses the signature to name a reverse or augmented-forward kernel
of KernelAbstractions' Enzyme extension after the kernel it differentiates; every other kernel
gets its stem without the `#` and `!` of a Julia name (`#gpu_push_kernel!` → `push_kernel`),
which merges one Julia kernel's compilations for different argument types. Pass
`group = (name, signature) -> name` to keep every name apart, or `group = kernel_name_stem`
for the profiler-style stem (which keeps the `#` and `!` of a Julia name). Rows of launches no
entry holds have an empty signature and are grouped by what `group` makes of their name. A
table whose launches were not recorded gives no rows.
"""
function kernel_times_by_kernel(t::KernelTimes; group = kernel_group)
    groups = Dict{String, Vector{Int}}()
    order = String[]
    for (i, r) in enumerate(t.rows)
        g = String(group(r.name, r.signature))
        haskey(groups, g) || push!(order, g)
        push!(get!(() -> Int[], groups, g), i)
    end
    NT = @NamedTuple{group::String, kernels::Vector{String}, rows::Vector{Int}, launches::Int, total_s::Float64,
        share::Float64, min_s::Float64, max_s::Float64}
    out = NT[]
    for g in order
        rs = t.rows[groups[g]]
        total = sum(r -> r.total_s, rs)
        push!(out, NT((g, unique!([r.name for r in rs]), groups[g], sum(r -> r.launches, rs), total,
            t.wall_s > 0 ? total / t.wall_s : 0.0, minimum(r -> r.min_s, rs), maximum(r -> r.max_s, rs))))
    end
    sort!(out; by = r -> r.total_s, rev = true)
    return out
end
