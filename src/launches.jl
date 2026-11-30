# ── Launch records ──────────────────────────────────────────────────────────────────────────
#
# The compile hook behind `compiled_kernels` sees which kernels a block looks up, never how they
# are launched. A backend that declares `:launch_records` can also record the launches, through
# an in-process tracing interface (CUPTI activity records on NVIDIA): `compiled_kernels(f,
# backend; launches = true)`. These are the types of the result; `launch_records.jl` builds them.

"""
    KernelLaunch

One launch recorded by [`compiled_kernels`](@ref)`(f, backend; launches = true)`:

- `block`, `grid` — threads per block and blocks per grid in x, y and z (`prod(l.block)` is the
  block size the occupancy calculator takes);
- `start_s` — seconds from the start of the recording to the start of the kernel on the device;
- `duration_s` — device-side duration: the end of the kernel's execution minus its start. When
  kernels overlap (several streams), it includes the time the kernel shared the device;
- `stream` — the tracing interface's id of the stream the kernel ran on: an id within its
  context, not a stream handle, so two contexts on one device can show the same id;
- `device` — the 1-based device.
"""
struct KernelLaunch
    block::NTuple{3, Int}
    grid::NTuple{3, Int}
    start_s::Float64
    duration_s::Float64
    stream::Int
    device::Int
end

Base.show(io::IO, l::KernelLaunch) = print(io, "KernelLaunch(block ", join(l.block, "×"), ", grid ", join(l.grid, "×"),
    ", ", round(l.duration_s * 1e6; sigdigits = 4), " µs at ", round(l.start_s * 1e3; sigdigits = 4), " ms, device ", l.device, ")")

"""
    LAUNCH_NOT_RECORDED_REASONS

Why a [`LaunchRecording`](@ref) has `status = :not_recorded`, as `reason => meaning`.
"""
const LAUNCH_NOT_RECORDED_REASONS = (
    :profiler_attached => "the process runs under a profiler (profiler_attached()), which holds the tracing interface",
    :cupti_in_use => "another client holds the tracing interface: CUDA.jl's own (CUDA.@profile), or a CUPTI subscriber (an NVIDIA tool, CUDA.code_sass)",
    :cupti_unavailable => "the tracing interface cannot be used here: no CUPTI library, no profiling access, a CUDA.jl internal the recording reads is missing, or starting it threw (the error is in the detail)",
    :nested => "another recording with launches is active in this process",
    :teardown_failed => "stopping the tracing interface or freeing the recording's buffers failed, in this recording or an earlier one of the process: what it allocated is left as it is, and no recording starts again in this process",
    :records_dropped => "the tracing interface dropped records for want of buffer space",
    :records_missing => "launches the launch callback saw have no record: a launch call that failed (and that the block caught), another client that took the records inside the block, or a task the block did not wait for that was still launching",
    :buffers_unreturned => "a buffer the recording handed to the tracing interface did not come back to it, so the records in it, if any, are unknown (one possible cause: another CUPTI client took it, as a CUDA.@profile inside the block does)",
    :records_unattributed => "records of a recorded kernel came without a launch callback (a launch through an API the recording does not follow, such as a CUDA graph), or more launches happened outside the block's window than the recording can tell apart",
    :records_unreadable => "the reader of the tracing interface rejected a record",
    :foreign_buffer => "a buffer the recording did not hand to the tracing interface came back with records during the block. It is not read (buffers another client left with the interface before the recording come back at its start, are not read either, and are not this reason)",
    :too_many_contexts => "the block launched in more contexts than the recording can wait for",
    :join_mismatch => "the join of records to launched functions failed a check: a record's kernel name differs from the name the runtime gives the recorded kernel it was joined to (or the runtime gives none), or a correlation id appears twice",
    :recorder_failed => "the recorder failed after f ran (waiting for the block's contexts, or reading the end of the block); the error is in the detail",
    :timestamps_missing => "records without timestamps: the tracing interface collected none (a kernel had not finished when the records were flushed, or its device buffer for timestamps was full)",
    :timestamps_invalid => "a record's interval is not inside the block: a start before the recording started, an end before its start, or an end after the block ended",
)

"""
    LaunchRecording

How the launches of one [`compiled_kernels`](@ref)`(f, backend; launches = true)` call (or one
[`kernel_times`](@ref)`(f, backend)` call) were recorded; every entry the call returns holds the
same object.

The recording is process-wide: it holds every kernel launched in the process while `f` runs, by
`f`'s tasks and by any other task. A launch of another task is attributed to the recorded kernel it
launched, when `f` looked that kernel up, or else listed in `unmatched`; `wall_s` and `busy_s` are
the process's during `f`. Its window runs from the start of the recording until `f` returns: a
launch while the recording starts, or after `f` returned and before the recording stopped, is
neither counted nor in the result (its record is dropped by its correlation id). A kernel launched
before the block is not in it either, even when it runs into the block.

- `status` — `:recorded`, or `:not_recorded`, and then every entry's `launches` is `nothing`:
  never a partial list;
- `reason` — `nothing` when recorded, else one of [`LAUNCH_NOT_RECORDED_REASONS`](@ref);
- `detail` — the reason in words, with the vendor's error or the counts; when recorded, empty or a
  note: buffers another CUPTI client had left with CUPTI, flushed out unread at the start, and
  contexts the block launched in that CUDA.jl no longer holds, which were not waited for;
- `wall_s` — host wall time of the block: from the start of the recording to the end of the
  synchronization that follows `f` (when the recording did not start, the time `f` took);
- `launches` — the launch callbacks counted in the block's window, recorded kernels or not (0 when
  the recording did not run). Kernels launched without a callback (a CUDA graph) are listed in
  `unmatched` but not counted here: `unmatched` and the entries' `launches` hold records;
- `unmatched` — launches of functions no entry holds (vendor library kernels, a kernel object built
  before the block and not looked up inside it, another task's kernel), as the name in the
  launch's record => launch;
- `busy_s` — the time at least one kernel of the block ran, on any device: the length of the union
  of every launch's interval, recorded kernels and others (`missing` when not recorded);
- `kernel_s` — the plain sum of every launch's duration (`missing` when not recorded). It exceeds
  `busy_s` when kernels overlapped, on several streams or devices.

The two sums cover every launch of the block, so they do not change when `compiled_kernels`
filters its entries with `pattern`; [`kernel_times`](@ref) reads them.
"""
struct LaunchRecording
    status::Symbol
    reason::Union{Nothing, Symbol}
    detail::String
    wall_s::Float64
    launches::Int
    unmatched::Vector{Pair{String, KernelLaunch}}
    busy_s::Union{Missing, Float64}
    kernel_s::Union{Missing, Float64}
end

Base.show(io::IO, r::LaunchRecording) = r.status === :recorded ?
    print(io, "LaunchRecording(recorded: ", r.launches, " launch", r.launches == 1 ? "" : "es",
        isempty(r.unmatched) ? "" : " ($(length(r.unmatched)) of functions no entry holds)", ", ",
        round(r.wall_s * 1e3; sigdigits = 4), " ms)") :
    print(io, "LaunchRecording(not recorded: ", r.reason, ")")
