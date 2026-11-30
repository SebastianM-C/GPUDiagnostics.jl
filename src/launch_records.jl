# ── Recording launches: the backend hook and the join ───────────────────────────────────────
#
# The backend returns plain data (`backend_record_launches`); joining the records to the recorded
# kernels, checking that nothing is missing and building the result are the pure functions below,
# tested without a GPU.

"""
    LAUNCHES_DEFAULT

The default of `compiled_kernels(f, backend; launches)`: `false`. Recording launches turns on a
tracing interface inside the process. Nothing can tell beforehand whether code inside the block
uses that interface itself (`CUDA.code_sass` then throws in the caller's code), or whether another
client of the interface in the process will silently lose its records; a surrounding
`CUDA.@profile` and an attached Nsight Compute are detected, and the recording steps aside.
"""
const LAUNCHES_DEFAULT = false

"""    backend_record_launches(f, backend) -> NamedTuple

Backend hook (`:launch_records`): run `f()` once with launch recording on and return plain data:
`(; value, ran, reason, detail, wall_s, block_ns, records, callbacks, ncallbacks, excluded, dropped, unreturned)`.

- `value` — what `f()` returned; an exception of `f` propagates unchanged, after the recording is
  stopped. [`compiled_kernels`](@ref) calls this inside [`backend_record_kernels`](@ref), so `f` is
  the caller's block alone. A recording that cannot start steps aside before `f`, never throwing:
  `f` runs once either way;
- `ran` — whether `f` ran with the recording on. `reason` is `nothing`, or one of
  [`LAUNCH_NOT_RECORDED_REASONS`](@ref): why it stepped aside (`ran = false`), or what failed in the
  backend after `f` (`ran = true`); `detail` says it in words, or is a note for a recording without a
  reason (or empty);
- `wall_s` — the block's host wall time (see [`LaunchRecording`](@ref)); `block_ns` — the same in
  the records' nanoseconds, from the recording's start: no record of the block may end after it;
- `records` — one named tuple per kernel record, of type `GPUDiagnostics._RecordRow`:
  `(; corr::UInt32, name::String, device::Int, stream::Int, block::NTuple{3, Int},
  grid::NTuple{3, Int}, start_ns::Int64, end_ns::Int64)`, the times relative to the start of the
  recording, both 0 when the interface collected none;
- `callbacks` — `Vector{Tuple{UInt32, UInt64}}`: (correlation id, function handle) of each launch the
  callback stored in the block's window; `ncallbacks` — the launch callbacks counted in the window,
  stored or not (0 when the recording did not run); `excluded` — `Vector{UInt32}`, the correlation
  ids of launches outside the window (while the recording started or stopped), whose records are not
  the block's;
- `dropped` — records the interface dropped; `unreturned` — buffers the recording handed to the
  interface that did not come back to it.

The join and its checks are the package's ([`compiled_kernels`](@ref)).
"""
backend_record_launches(f, b::Backend) = throw(BackendUnsupported(b, :launch_records, :compiled_kernels))

"""    backend_kernel_function(kernel) -> (; handle::UInt64, name::String, name_error::String)

Backend hook (`:launch_records`): the function handle the runtime launches for the vendor `kernel`
object, and the runtime's name of that function, which the join compares with the names in the
records joined to it. When the runtime gives no name, `name` is empty and `name_error` says why; the
hook never throws. [`compiled_kernels`](@ref) asks only when the recording ran and its capture passed
the backend's own checks."""
function backend_kernel_function end

# One kernel record, as the backend reports it.
const _RecordRow = @NamedTuple{corr::UInt32, name::String, device::Int, stream::Int, block::NTuple{3, Int},
    grid::NTuple{3, Int}, start_ns::Int64, end_ns::Int64}

# After a failed stop the tracing interface may still own the recording's buffers, and the launch
# callback may still be subscribed; after a failed free some buffers may be freed and others not.
# Either way what the recording allocated is left as it is, the process's recording slot stays closed,
# and every later recording steps aside with this reason. Pure; the backend applies it.
_teardown_policy(stop_error::Nothing) = (; free_buffers = true, release_slot = true, poison = nothing)
_teardown_policy(stop_error::AbstractString) = (; free_buffers = false, release_slot = false,
    poison = "an earlier recording of this process failed to stop or to free its buffers ($stop_error); what it " *
        "allocated was left as it was, and no recording starts again in this process")

# Record `f`'s launches inside the compile hook, so that the recorded window is `f` alone, and join
# them to the kernels the hook saw.
function _record_launches(f, backend)
    cap = Ref{Any}(nothing)
    ks = backend_record_kernels(() -> (cap[] = backend_record_launches(f, backend); nothing), backend)
    c = cap[]
    # Names only for a capture the join can use: a recording that stepped aside may have done so because
    # the internals the next call reads are missing, and one that failed is not joined.
    usable = c.ran && c.reason === nothing && c.dropped == 0 && c.unreturned == 0
    functions = usable ? [backend_kernel_function(k.kernel) for k in ks] : nothing
    return _assemble_launches(ks, functions, c)
end

# The launch of one record, relative to the recording's start.
_kernel_launch(r) = KernelLaunch(r.block, r.grid, r.start_ns / 1.0e9, (r.end_ns - r.start_ns) / 1.0e9, r.stream, r.device)

_not_recorded(reason::Symbol, detail::AbstractString, wall_s, launches) =
    LaunchRecording(:not_recorded, reason, String(detail), Float64(wall_s), launches, Pair{String, KernelLaunch}[], missing, missing)

# The length of the union of the launches' intervals: the time at least one of them ran.
function _busy_s(launches)
    iv = sort!([(l.start_s, l.start_s + l.duration_s) for l in launches])
    isempty(iv) && return 0.0
    total = 0.0
    lo, hi = first(iv)
    for (a, b) in iv
        if a > hi
            total += hi - lo
            lo, hi = a, b
        else
            hi = max(hi, b)
        end
    end
    return total + (hi - lo)
end

# Join a capture's records to the recorded kernels and decide whether the recording is complete.
# `functions[i]` is `backend_kernel_function` of `kernels[i]` (`nothing` when the capture is not
# joined). Returns the kernels with their launches and the shared `LaunchRecording`. Pure.
function _assemble_launches(kernels, functions, cap)
    joined = _join_launches(something(functions, ()), cap)
    rec = joined.recording
    out = CompiledKernel[]
    for (i, k) in enumerate(kernels)
        ls = rec.status === :recorded ? get(joined.by_handle, functions[i].handle, KernelLaunch[]) : nothing
        push!(out, CompiledKernel(k.name, k.signature, k.workgroup_size, k.kernel, ls, rec))
    end
    return out, rec
end

function _join_launches(functions, cap)
    by_handle = Dict{UInt64, Vector{KernelLaunch}}()
    cap.ran || return (; recording = _not_recorded(something(cap.reason, :cupti_unavailable), cap.detail, cap.wall_s, 0), by_handle)
    ncb = cap.ncallbacks
    note = cap.reason === nothing ? cap.detail : ""          # the backend's note on a capture without a reason
    fail(reason, detail) = (; recording = _not_recorded(reason, isempty(note) ? detail : detail * "; " * note, cap.wall_s, ncb), by_handle)
    cap.reason === nothing || return fail(cap.reason, cap.detail)
    cap.dropped > 0 && return fail(:records_dropped, "$(cap.dropped) records were dropped for want of buffer space")
    n = cap.unreturned
    n > 0 && return fail(:buffers_unreturned, "$n of the buffers the recording handed to the tracing interface " *
        "did not come back to it, so the records in $(n == 1 ? "it" : "them"), if any, are unknown " *
        "(one possible cause: another CUPTI client took $(n == 1 ? "it" : "them"), as a CUDA.@profile inside the block " *
        "does, which is not supported)")
    stored = length(cap.callbacks)
    stored == ncb || return fail(:records_missing, "$(ncb - stored) of $ncb launch callbacks could not be stored")
    handles = Dict{UInt32, UInt64}()
    for (c, h) in cap.callbacks
        haskey(handles, c) && return fail(:join_mismatch, "two launch callbacks carry the correlation id $c")
        handles[c] = h
    end
    # records of launches outside the window (while the recording started or stopped) are not the block's
    excluded = Set{UInt32}(cap.excluded)
    records = isempty(excluded) ? cap.records : filter(r -> !(r.corr in excluded), cap.records)
    untimed = count(r -> r.start_ns == 0 && r.end_ns == 0, records)
    untimed > 0 && return fail(:timestamps_missing, "$untimed of $(length(records)) records have no timestamps")
    inside(r) = 0 <= r.start_ns <= r.end_ns <= cap.block_ns
    outside(r) = fail(:timestamps_invalid, "a record of $(repr(r.name)) spans $(r.start_ns) to $(r.end_ns) ns of a $(cap.block_ns) ns block")
    fns = Dict(fn.handle => fn for fn in functions)                       # the recorded kernels' own functions
    kernel_names = Set(fn.name for fn in functions if !isempty(fn.name))
    seen = Set{UInt32}()
    matched = 0
    unmatched = Pair{String, KernelLaunch}[]
    orphans = 0
    for r in records
        h = get(handles, r.corr, nothing)
        # no launch callback and a start before the block: a kernel launched before it (not in the
        # capture, even when it runs into or past the block)
        h === nothing && r.start_ns < 0 && continue
        r.corr in seen && return fail(:join_mismatch, "two records carry the correlation id $(r.corr)")
        push!(seen, r.corr)
        inside(r) || return outside(r)
        if h === nothing
            # inside the block without a launch callback: launched through an API the callback does not follow
            r.name in kernel_names ? (orphans += 1) : push!(unmatched, r.name => _kernel_launch(r))
            continue
        end
        matched += 1
        fn = get(fns, h, nothing)
        if fn === nothing
            # a function no entry holds (a vendor library's, a kernel object built before the block): its
            # record's name is all there is, whatever it is
            push!(unmatched, r.name => _kernel_launch(r))
        else
            fn.name == r.name || return fail(:join_mismatch, "a record of $(repr(r.name)) was joined to the recorded kernel " *
                (isempty(fn.name) ? "whose name the runtime did not give ($(get(fn, :name_error, "")))" : repr(fn.name)))
            push!(get!(() -> KernelLaunch[], by_handle, h), _kernel_launch(r))
        end
    end
    orphans > 0 && return fail(:records_unattributed, "$orphans records of recorded kernels came without a launch callback")
    matched == ncb || return fail(:records_missing, "$(ncb - matched) of $ncb launches have no record")
    sort!(unmatched; by = p -> p.second.start_s)
    foreach(ls -> sort!(ls; by = l -> l.start_s), values(by_handle))
    every = vcat(KernelLaunch[], values(by_handle)..., last.(unmatched))
    kernel_s = sum(l -> l.duration_s, every; init = 0.0)
    rec = LaunchRecording(:recorded, nothing, note, cap.wall_s, ncb, unmatched, _busy_s(every), kernel_s)
    return (; recording = rec, by_handle)
end
