# ── Per-kernel device time of a recorded block ────────────────────────────────────────────────
#
# The launch records of `compiled_kernels(f, backend; launches = true)` carry each launch's
# device-side duration; `kernel_times` adds them up per kernel. The block's own figures (wall time,
# the time any kernel ran, the plain sum) come from the `LaunchRecording`, which covers every
# launch of the block, whatever entries the caller passes.

# One row of the table: a fixed type, so a table without rows still has its columns.
const _KernelTimeRow = @NamedTuple{name::String, signature::String, device::Int, matched::Bool, launches::Int,
    total_s::Float64, median_s::Float64, min_s::Float64, max_s::Float64, share::Float64,
    block_sizes::Vector{Int}, block_size_launches::Vector{Int}}

"""
    KernelTimes

The per-kernel device time of a recorded block ([`kernel_times`](@ref)). `rows` is a Tables.jl row
table (a `KernelTimes` is one too), largest `total_s` first: one row per entry and device with at
least one launch, then one per name and device of the launches no entry holds:

- `name`, `signature` — the entry's; for launches of functions no entry holds (vendor library
  kernels, another task's kernel) the name in their records, `signature = ""` and `matched = false`.
  Those are grouped by name and device, so two such functions of one name share a row;
- `matched` — whether a recorded kernel holds the function (every launch in the table was recorded);
- `device` — 1-based; `launches`;
- `total_s`, `median_s`, `min_s`, `max_s` — of the launches' device-side durations;
- `share` — `total_s / wall_s`;
- `block_sizes`, `block_size_launches` — the threads per block of its launches and how many
  launches had each, most launches first.

The block's figures, those of the process while `f` ran (the recording is process-wide):

- `wall_s` — the host wall time of the block, from the start of the recording to the end of the
  synchronization after `f`;
- `busy_s` — the time at least one kernel ran, on any device (the union of the launches' intervals);
- `kernel_s` — the plain sum of every launch's duration;
- `overlap_s = kernel_s - busy_s` — kernel time beyond the time any kernel ran: k kernels running
  together for a time t add (k − 1) t. Kernels overlap on several streams of a device, where they
  share it, or on several devices, where they do not;
- `outside_s = wall_s - busy_s` — time in no kernel: host work, launch gaps, copies, synchronization;
- `launches` — every launch of the block.

`diagnostics_dict(t)` writes the six block figures as `times_<field>` and each row field but the two
block-size vectors as a vector `times_kernel_<field>`, in row order (the report layer docs list them).

Shares can sum to more than 1 when kernels overlap. A kernel's duration is the time from its start
to its end on the device: when kernels of other streams ran on the same device meanwhile, it includes
the time it shared the device, so it is not what the kernel would take alone. Durations are those of
the run, at the clocks the device held then. Stream ids are per context.
"""
struct KernelTimes
    rows::Vector{_KernelTimeRow}
    wall_s::Float64
    busy_s::Float64
    kernel_s::Float64
    overlap_s::Float64
    outside_s::Float64
    launches::Int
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
time code the caller does not own. It gives the table also when `f` looked up no kernel, or
`pattern` keeps no entry (the unmatched rows and the block's figures remain).

The vector form takes the entries of one `compiled_kernels(…; launches = true)` call, possibly
filtered: the block's figures cover every launch anyway. Each entry counts once.

Both throw an `ArgumentError` when the launches were not recorded (the reason is in the message); the
vector form also when the entries come from several calls, or when there are none.
"""
function kernel_times(f, backend::KA.Backend; pattern::Union{Regex, AbstractString, Nothing} = nothing)
    _require(backend, :kernel_inventory, :kernel_times)
    _require(backend, :launch_records, :kernel_times)
    ks, rec = _record_launches(f, backend)
    _check_recorded(rec)
    pattern === nothing || (ks = filter(k -> occursin(pattern, k.name) || occursin(pattern, k.signature), ks))
    return _kernel_times(ks, rec)
end

function kernel_times(cks::AbstractVector{<:CompiledKernel})
    isempty(cks) && throw(ArgumentError("kernel_times: no kernels; kernel_times(f, backend) gives the table of a block that looked up none"))
    rec = first(cks).recording
    rec === nothing && throw(ArgumentError("kernel_times: launches were not asked for: compiled_kernels(f, backend; launches = true)"))
    all(k -> k.recording === rec, cks) || throw(ArgumentError("kernel_times: the kernels come from several compiled_kernels calls"))
    _check_recorded(rec)
    return _kernel_times(unique(k -> k.kernel, cks), rec)
end

_check_recorded(rec::LaunchRecording) = rec.status === :recorded ||
    throw(ArgumentError("kernel_times: launches were not recorded ($(rec.reason)): $(rec.detail)"))

function _kernel_times(cks, rec::LaunchRecording)
    wall = rec.wall_s
    row(name, signature, device, matched, ls) = begin
        d = [l.duration_s for l in ls]
        sizes = _launched_block_sizes(ls)
        _KernelTimeRow((name, signature, device, matched, length(ls), sum(d), Float64(Statistics.median(d)),
            minimum(d), maximum(d), wall > 0 ? sum(d) / wall : 0.0, first.(sizes), last.(sizes)))
    end
    rows = _KernelTimeRow[]
    for k in cks
        isempty(k.launches) && continue
        for dev in sort!(unique(l.device for l in k.launches))
            push!(rows, row(k.name, k.signature, dev, true, filter(l -> l.device == dev, k.launches)))
        end
    end
    groups = Dict{Tuple{String, Int}, Vector{KernelLaunch}}()
    for (name, l) in rec.unmatched
        push!(get!(() -> KernelLaunch[], groups, (name, l.device)), l)
    end
    for ((name, dev), ls) in sort!(collect(groups); by = first)
        push!(rows, row(name, "", dev, false, ls))
    end
    sort!(rows; by = r -> r.total_s, rev = true)
    busy, total = rec.busy_s, rec.kernel_s
    # The join keeps every record inside the block, so busy <= wall and busy <= total up to the
    # rounding of the sums, which the clamps absorb.
    return KernelTimes(rows, wall, busy, total, max(total - busy, 0.0), max(wall - busy, 0.0), rec.launches)
end

function Base.show(io::IO, t::KernelTimes)
    print(io, "KernelTimes(", length(t.rows), " kernels, ", t.launches, " launches, ", round(t.busy_s * 1e3; sigdigits = 4),
        " ms busy of ", round(t.wall_s * 1e3; sigdigits = 4), " ms)")
end

function Base.show(io::IO, ::MIME"text/plain", t::KernelTimes)
    ms(x) = round(x * 1e3; digits = 3)
    us(x) = round(x * 1e6; sigdigits = 4)
    println(io, "KernelTimes: ", t.launches, " launches in ", ms(t.wall_s), " ms of wall time")
    println(io, "  busy (a kernel ran) ", ms(t.busy_s), " ms; kernel time summed ", ms(t.kernel_s), " ms; overlap ",
        ms(t.overlap_s), " ms; outside any kernel ", ms(t.outside_s), " ms")
    println(io, "  ", rpad("share", 8), rpad("total_ms", 11), rpad("launches", 10), rpad("median_us", 11), rpad("block", 16), "kernel")
    for r in t.rows
        blocks = join(("$(b)×$(n)" for (b, n) in zip(r.block_sizes, r.block_size_launches)), ",")
        println(io, "  ", rpad(round(r.share; digits = 3), 8), rpad(ms(r.total_s), 11), rpad(r.launches, 10),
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
