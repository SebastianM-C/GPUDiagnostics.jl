# ── Compile-time resource report ────────────────────────────────────────────────────────────
#
# What the compiler gave a kernel — registers per thread, spill/stack memory, shared (LDS)
# memory — decides how many waves the hardware can keep resident, i.e. the theoretical
# occupancy, before a single launch runs. Neither KernelAbstractions nor the vendor packages
# surface this for a kernel that has already been launched, and kernels are often closures
# inside driver functions that never hand the kernel object out. The vendor compilers do
# report every kernel lookup to GPUCompiler's compile hook (the one `@device_code_*` uses),
# so the report is built from a RECORDING: `compiled_kernels(f, backend)` runs `f` with a hook
# installed and keeps the compiler jobs it saw, each with the function handle the runtime
# linked for it. No kernel is modified or wrapped; while the hook is active the runtime skips
# its fast lookup cache, so launches in `f` cost a cached-results lookup each, not a recompile.
# (CUDA.jl ≥ 6.5 and AMDGPU.jl ≥ 2.11 keep no process-wide list of kernel objects to read
# instead.) The one vendor addition is the AMD ISA dump (`code_native`, ~0.5 s), which
# carries the SGPR/VGPR/spill/scratch counts the HIP function attributes do not expose.
#
# Identification: on Julia ≥ 1.12 a closure's type name embeds the enclosing function
# (`var"#outer##0#outer##1"`), so the signature string of a `foreachindex`/`@kernel` launch
# names the driver it came from; `compiled_kernels(f, backend; pattern = r"my_driver!")` picks it
# out. On Julia 1.10/1.11 closures are numbered (`var"#12#13"`) and the caller filters on the
# kernel `name` or argument types instead.

"""
    CompiledKernel

One entry of [`compiled_kernels`](@ref): a kernel the recorded block compiled or launched on
the vendor runtime. `name` is the Julia function the kernel was generated from (`gpu__forindices_global!`
for an AcceleratedKernels `foreachindex`, `gpu_<kernel>` for a KernelAbstractions `@kernel`),
`signature` the argument-type tuple as a string (closure types carry the enclosing function's
name on Julia ≥ 1.12), `workgroup_size` the static KernelAbstractions workgroup size read from
the signature (`nothing` when dynamic or not a KA kernel), and `kernel` the extension's record
of it, `RecordedKernel{F, TT}`: the GPUCompiler `job` the runtime compiled and the function
handle `fun` (`CuFunction` / `HIPFunction`) it linked on the device the kernel ran on.

With `compiled_kernels(f, backend; launches = true)` two more fields are set:

- `launches` — the kernel's launches in the block, a `Vector{`[`KernelLaunch`](@ref)`}` in start
  order: empty for a kernel the block compiled and never launched, `nothing` when launches were not
  asked for or not recorded;
- `recording` — the [`LaunchRecording`](@ref) of the call, shared by its entries: whether the
  launches were recorded, and why not (`nothing` when launches were not asked for).

`CompiledKernel(name, signature, workgroup_size, kernel)` and
`CompiledKernel{K}(name, signature, workgroup_size, kernel)` (the constructors of version 0.8) leave
both `nothing`.
"""
struct CompiledKernel{K}
    name::String
    signature::String
    workgroup_size::Union{Int, Nothing}
    kernel::K
    launches::Union{Nothing, Vector{KernelLaunch}}
    recording::Union{Nothing, LaunchRecording}
end
CompiledKernel{K}(name, signature, workgroup_size, kernel) where {K} =
    CompiledKernel{K}(name, signature, workgroup_size, kernel, nothing, nothing)
CompiledKernel(name, signature, workgroup_size, kernel::K) where {K} =
    CompiledKernel{K}(name, signature, workgroup_size, kernel, nothing, nothing)

function Base.show(io::IO, ck::CompiledKernel)
    print(io, "CompiledKernel(", ck.name, ", workgroup_size = ", ck.workgroup_size, ", ", length(ck.signature), "-char signature")
    if ck.launches !== nothing
        print(io, ", ", length(ck.launches), " launch", length(ck.launches) == 1 ? "" : "es")
    elseif ck.recording !== nothing
        print(io, ", launches not recorded: ", ck.recording.reason)
    end
    print(io, ")")
end

"""
    KernelOccupancy

The occupancy block of a [`KernelResources`](@ref): the vendor occupancy calculator's
`active_blocks_per_sm` at the report's block size, converted to `active_warps_per_sm` (waves
on AMD) and divided by the device's `max_warps_per_sm` into `fraction` ∈ (0, 1] — the
theoretical occupancy the launch can reach, accounting for registers, shared memory and
block-size granularity together. `warp_size`, `max_threads_per_sm` and `shared_mem_per_sm` are
the device capacities it is measured against (`shared_mem_per_sm ÷ shared_mem_bytes` blocks is
the shared-memory bound). SM = CU / WGP on AMD.
"""
struct KernelOccupancy
    active_blocks_per_sm::Int
    active_warps_per_sm::Int
    max_warps_per_sm::Int
    warp_size::Int
    max_threads_per_sm::Int
    shared_mem_per_sm::Int
    fraction::Float64
end

"""
    KernelResources

The compile-time resource report of [`kernel_resources`](@ref) for one kernel at one block size:

- `name`, `signature`, `block_size` — identification and the block size the occupancy is for;
- `registers` — architectural registers per thread (NVIDIA registers; AMD VGPRs);
- `local_mem_bytes` — per-thread stack/spill memory (NVIDIA local memory; AMD scratch, the
  private segment). Non-zero means register spills or a stack frame: every access is a
  global-memory round trip;
- `shared_mem_bytes` — static shared memory (LDS) per block the kernel descriptor RESERVES,
  whether or not the source declares any (LLVM's AMDGPU backend promotes private arrays it
  cannot keep in registers to LDS, sized for the kernel's maximum block size);
- `const_mem_bytes`, `max_threads_per_block` — as reported by the runtime;
- `occupancy` — a [`KernelOccupancy`](@ref), or `missing` when the backend has no occupancy
  calculator (`:occupancy` capability) or reports no resident-warp capacity;
- `isa` — a `Dict{String, Any}` of extra figures read from the compiled code where the vendor
  exposes them (see [`kernel_resources`](@ref));
- `block_size_source` — where `block_size` came from, one of [`BLOCK_SIZE_SOURCES`](@ref);
- `launched_block_sizes` — the block sizes of the kernel's recorded launches as threads per block
  => launches, most launches first (ties: the larger size first). Empty both when its launches were
  not recorded and when they were and it was not launched: `ck.recording` (and `ck.launches`, `nothing`
  or empty) tells the two apart.

The occupancy is computed without the dynamic shared memory a launch may request, for every source
of the block size, `:launched` included: a launch that asks for dynamic shared memory can fit fewer
blocks per SM than the report says.

Every count the runtime cannot report is `missing`. `KernelResources` built from the first ten
fields alone (the constructor of version 0.8) has `block_size_source = :given` and no launched
block sizes.
"""
struct KernelResources
    name::String
    signature::String
    block_size::Int
    registers::Union{Missing, Int}
    local_mem_bytes::Union{Missing, Int}
    shared_mem_bytes::Union{Missing, Int}
    const_mem_bytes::Union{Missing, Int}
    max_threads_per_block::Union{Missing, Int}
    occupancy::Union{Missing, KernelOccupancy}
    isa::Dict{String, Any}
    block_size_source::Symbol
    launched_block_sizes::Vector{Pair{Int, Int}}
end
KernelResources(name, signature, block_size, registers, local_mem_bytes, shared_mem_bytes, const_mem_bytes,
        max_threads_per_block, occupancy, isa) =
    KernelResources(name, signature, block_size, registers, local_mem_bytes, shared_mem_bytes, const_mem_bytes,
        max_threads_per_block, occupancy, isa, :given, Pair{Int, Int}[])

_fmt_missing(x) = ismissing(x) ? "— (not reported)" : string(x)

# What the block size of a report is, in words.
const _BLOCK_SIZE_SOURCE_TEXT = Dict(
    :given => "given",
    :static => "the static workgroup size",
    :predicted => "predicted for the given ndrange",
    :launched => "recorded launches",
    :suggested => "the runtime's suggestion for a large one-dimensional range, not a launch",
    :assumed => "assumed: no static, predicted, launched or suggested size",
)
_launched_text(r::KernelResources) = join(("$(t) ×$(n)" for (t, n) in r.launched_block_sizes), ", ")

Base.show(io::IO, r::KernelResources) = print(io, "KernelResources(", r.name, " @ block ", r.block_size,
    " (", r.block_size_source, ")", ": regs ", _fmt_missing(r.registers), ", local ", _fmt_missing(r.local_mem_bytes), " B, shared ",
    _fmt_missing(r.shared_mem_bytes), " B, occupancy ",
    ismissing(r.occupancy) ? "—" : string(round(r.occupancy.fraction; digits = 3)), ")")

function Base.show(io::IO, ::MIME"text/plain", r::KernelResources)
    println(io, "KernelResources: ", r.name, " at block size ", r.block_size, " (",
        get(_BLOCK_SIZE_SOURCE_TEXT, r.block_size_source, String(r.block_size_source)), ")")
    isempty(r.launched_block_sizes) ||
        println(io, "  ", rpad("launched block sizes", 22), _launched_text(r), "  (threads per block ×launches)")
    rows = (
        "registers" => _fmt_missing(r.registers),
        "local_mem_bytes" => _fmt_missing(r.local_mem_bytes),
        "shared_mem_bytes" => _fmt_missing(r.shared_mem_bytes),
        "const_mem_bytes" => _fmt_missing(r.const_mem_bytes),
        "max_threads_per_block" => _fmt_missing(r.max_threads_per_block),
    )
    for (k, v) in rows
        println(io, "  ", rpad(k, 22), v)
    end
    o = r.occupancy
    if ismissing(o)
        println(io, "  ", rpad("occupancy", 22), "— (no occupancy calculator)")
    else
        println(io, "  ", rpad("occupancy", 22), o.active_warps_per_sm, "/", o.max_warps_per_sm, " warps per SM = ",
            round(o.fraction; digits = 3), "  (", o.active_blocks_per_sm, " blocks/SM, warp size ", o.warp_size, ")")
    end
    if !isempty(r.isa)
        ks = sort!(collect(keys(r.isa)))
        print(io, "  ", rpad("isa", 22), join((k * " = " * repr(r.isa[k]) for k in ks), ", "))
    end
    return nothing
end

"""
    compiled_kernels(f, backend; pattern = nothing, launches = false) -> Vector{CompiledKernel}

Run `f()` and return the kernels the vendor runtime looked up while it ran, in the order they
were first seen, one entry per kernel and device (the extension's `ck.kernel` carries the CUDA
context or AMD device). Every compile and every launch through `@cuda`/`@roc`, a
KernelAbstractions kernel or `cufunction`/`hipfunction` is a lookup, so a kernel compiled before
the call counts as long as `f` launches it again that way. A kernel object built before `f`
(`k = @cuda launch=false …`) and only called inside it does no lookup and is not recorded.
Reflection inside `f` (`@device_code_*`, `kernel_instruction_mix`) of a kernel already linked
on that device is recorded too. `pattern` (a `Regex` or `AbstractString`) keeps only entries whose
`name` or `signature` matches — the way to pick a production kernel that is a closure inside
its driver:

    cks = compiled_kernels(backend; pattern = r"_my_driver!") do
        my_driver!(state)              # one step of the real workload is enough
    end

Tasks that `f` spawns are recorded too, as long as `f` waits for them; they keep the hook for
their whole lifetime. While the hook is active the runtime bypasses its fast kernel cache, so
time a workload outside the block, not inside it. Recordings do not nest: a `compiled_kernels`
or `@device_code_*` inside `f` replaces the outer hook for its own extent, and the outer
recording misses the kernels looked up there.
The CPU backend compiles nothing: `f` runs and the result is empty. Pass entries to
[`kernel_resources`](@ref) or [`kernel_instruction_mix`](@ref).

`launches = true` (backends with the `:launch_records` capability: CUDA) also records every launch
`f` makes, into each entry's `launches` ([`KernelLaunch`](@ref): block, grid, device-side start and
duration, stream, device) and the shared `recording` ([`LaunchRecording`](@ref)). It turns on
CUPTI's activity tracing in the process for the extent of `f`, with a callback on every kernel
launch, and then:

- before `f`, it steps aside (runs `f` once, unrecorded, and says why; it never throws there) when a
  profiler is attached ([`profiler_attached`](@ref): Nsight Compute holds CUPTI for itself), when
  CUDA.jl's own CUPTI tracing is active (inside `CUDA.@profile`), when another recording with launches
  is active, or when CUPTI refuses to start or starting it throws;
- after `f`, it synchronizes every CUDA context the block launched in that CUDA.jl still holds (the
  active primary contexts and the current one), so the call returns only once those kernels have
  finished, and an asynchronous kernel error surfaces here. A context the block destroyed, or one
  CUDA.jl does not hold, is not waited for and its handle is not used again (the detail says so);
- each record is joined to the function that was launched through the correlation id of the launch
  callback. As a check that the records and the callbacks were read sanely, a record joined to a
  recorded kernel must carry the runtime's name of that kernel's function; names are not unique, so
  this does not prove which function ran. A record joined to a function no entry holds is listed in
  `recording.unmatched` under the name in its record, whatever that name is. Any dropped record,
  buffer that did not come back, launch without a record, record of a recorded kernel without a
  launch callback, failed check or interval outside the block makes the whole recording
  `:not_recorded`, with a warning and the reason in `recording`: never a partial list.

The recording is process-wide: launches other tasks make while `f` runs are in it too, attributed
to the recorded kernel they launched (when `f` looked it up) or listed in `unmatched`, and the
recording's wall and busy time are the process's during `f`. Its window closes when `f` returns: a
launch by another task while the recording starts, or after `f` returned, is neither counted nor in
the result. A kernel launched before the block is not in it, even when it runs into the block. A
launch call that fails inside `f` (and that `f` catches) makes the recording `:records_missing`: the
callback counted the call, and no kernel ran. Launches through an API the launch callback does not
follow (a CUDA graph) are not followed: their records come without a callback, and the contexts only
they launched in are not waited for. The join relies on CUPTI giving a kernel record the correlation
id of its launch call with only the kernel activity enabled; the hardware suite checks that on the
toolkits named in the resource report docs, and the name check guards it. When `f` looked up no
kernel, or `pattern` keeps no entry, the result is empty and its recording cannot be reached from it:
[`kernel_times`](@ref)`(f, backend)` returns the recording's table in every case.

It is off by default ([`LAUNCHES_DEFAULT`](@ref)): nothing can detect beforehand that code inside
the block uses CUPTI itself (`CUDA.code_sass` or `CUDA.@device_code_sass` inside `f` then throws
`CUPTIError` code 39 in that code), or that another client of CUPTI's activity API is active. The
recording replaces that client's buffer callbacks, takes the records CUPTI still held for it,
disables the kernel activity kind when it stops, and leaves this package's buffer callbacks
registered (CUPTI cannot remove them; without a recording they hand out no buffer), so that client
can lose its records also after the call returned. CUDA.jl registers its own callbacks each time it
traces. The recording holds CUDA.jl's CUPTI lock for its extent, and a `CUDA.@profile` inside `f` is
not supported: on the same task it runs and takes the recording's buffer (the recording is then
`:buffers_unreturned`, and with CUDA.jl 6.5 that 4 MiB buffer stays allocated, each time this happens); on another
task it waits until the recording ends, so an `f` that waits for such a task never finishes. A later
recording is not affected. `CUDA.@metrics` or `CUDA.@sample` inside `f` throw. A failed stop leaves
the buffers allocated, and every later recording in the process steps aside (`:teardown_failed`). Its
cost and its effect on the kernels are measured in the resource report docs. Under Nsight Compute
nothing is recorded; take the block size of the same launch from the collection instead."""
function compiled_kernels(f, backend::KA.Backend; pattern::Union{Regex, AbstractString, Nothing} = nothing,
        launches::Bool = LAUNCHES_DEFAULT)
    _require(backend, :kernel_inventory, :compiled_kernels)
    if launches
        _require(backend, :launch_records, :compiled_kernels)
        ks, rec = _record_launches(f, backend)
        rec.status === :recorded || @warn "compiled_kernels: launches not recorded ($(rec.reason)): $(rec.detail)"
    else
        ks = backend_record_kernels(f, backend)
    end
    pattern === nothing && return ks
    return filter(k -> occursin(pattern, k.name) || occursin(pattern, k.signature), ks)
end

"""    backend_record_kernels(f, backend) -> Vector{CompiledKernel}

Backend hook (`:kernel_inventory`): run `f()` and return every kernel it compiled or launched
on `backend`, each wrapped with [`backend_wrap_kernel`](@ref). [`compiled_kernels`](@ref)
filters over it."""
backend_record_kernels(f, ::KA.CPU) = (f(); CompiledKernel[])
backend_record_kernels(f, b::KA.Backend) = throw(BackendUnsupported(b, :kernel_inventory, :compiled_kernels))

"""
    BLOCK_SIZE_SOURCES

Where the block size of a [`KernelResources`](@ref) comes from (`block_size_source`), in the
order [`kernel_resources`](@ref) tries them; the first that exists is used:

- `:given` — the caller passed `block_size`;
- `:static` — the kernel's static KernelAbstractions workgroup size;
- `:predicted` — the block size a launch over the `ndrange` the caller passed gets, from the
  launch-geometry functions a KernelAbstractions launch calls (CUDA and AMD);
- `:launched` — the size of most of the kernel's recorded launches (ties: the larger), when they
  were recorded (`compiled_kernels(f, backend; launches = true)`);
- `:suggested` — the block size the vendor runtime suggests for the function, which a
  KernelAbstractions launch of a dynamic kernel asks for (CUDA: `launch_configuration(fun).threads`;
  AMD: `HIP.launch_configuration(fun).groupsize`, capped at the function's maximum threads per block).
  It is what a launch over a one-dimensional range of at least that many items gets with
  `prefer_blocks = false`, not a record of any launch; other ranges launch other sizes;
- `:assumed` — none of the above: 256.
"""
const BLOCK_SIZE_SOURCES = (:given, :static, :predicted, :launched, :suggested, :assumed)
const _ASSUMED_BLOCK_SIZE = 256

# The block size of a report and its source: the first candidate, in the order of
# `BLOCK_SIZE_SOURCES`, that is not `nothing`. A candidate is a value or a function that
# computes it, called only when every earlier one is `nothing`.
function _choose_block_size(candidates::NamedTuple)
    for source in BLOCK_SIZE_SOURCES
        source === :assumed && break
        c = get(candidates, source, nothing)
        v = c isa Base.Callable ? c() : c
        v === nothing || return (Int(v), source)
    end
    return (_ASSUMED_BLOCK_SIZE, :assumed)
end

# Threads per block => launches, most launches first, ties to the larger size.
function _launched_block_sizes(launches)
    counts = Dict{Int, Int}()
    for l in launches
        t = prod(l.block)
        counts[t] = get(counts, t, 0) + 1
    end
    return sort!(collect(counts); by = p -> (-p.second, -p.first))
end

"""
    kernel_resources(backend, ck::CompiledKernel; block_size = nothing, ndrange = nothing)
    kernel_resources(f, backend; pattern = nothing, kwargs...) -> Vector

Compile-time resource report of a compiled kernel (see [`compiled_kernels`](@ref)), and the
theoretical occupancy the vendor runtime computes from it for a launch of `block_size`
threads per block. Without `block_size` the size is the first of the kernel's static
KernelAbstractions workgroup size, the size a launch over `ndrange` gets (when given, on a
backend that can predict it), the size of most of its recorded launches, the runtime's suggested
size, and 256; `block_size_source` says which (see [`BLOCK_SIZE_SOURCES`](@ref)), and
`launched_block_sizes` lists every recorded size.
Returns a [`KernelResources`](@ref) (registers, local/spill and shared memory, `const_mem_bytes`,
`max_threads_per_block`, a [`KernelOccupancy`](@ref) block or `missing`), plus:

- `isa` — a `Dict{String, Any}` of extra figures read from the compiled code where the
  vendor exposes them: on AMD, `sgpr_count`, `vgpr_count`, `agpr_count` (CDNA), the
  `sgpr_spill_count`/`vgpr_spill_count`, `scratch_bytes`, `lds_bytes`,
  `max_flat_workgroup_size`, `wavefront_size`, `code_bytes` and the compiler's own
  `occupancy_waves_per_simd` estimate (register budget only — compare with `occupancy` to see
  whether LDS or the block size is the binding constraint); on NVIDIA the `ptx_version` and
  `binary_version` the kernel was built for, plus the `ptxas --verbose` figures of a
  regenerated compile with the kernel's own options: `ptxas_registers`, `stack_frame_bytes`
  (the call-ABI / private-array frame), `spill_store_bytes`, `spill_load_bytes` (true
  register spills — the driver's local-memory figure lumps both together; these three are the
  kernel's entry function's), `callee_spill_store_bytes` / `callee_spill_load_bytes` (the same
  for the device functions assembled out of line, summed), `exception_helper_spill_store_bytes`
  / `exception_helper_spill_load_bytes` (for the exception path, see
  [`is_exception_helper`](@ref); entry + callee + exception helper is the whole kernel, and
  equals the tagged `spill_*_bytes` of [`kernel_instruction_mix`](@ref) when both describe the
  same compilation: this report assembles regenerated PTX with ptxas's default options, so a
  kernel built with other assembler options can differ), `callee_stack_frame_bytes_max` (the
  largest stack frame among those device functions; the callee keys are absent when ptxas
  named a function without printing its figures),
  `cumulative_stack_bytes` (absent when ptxas does not print it), and `ptxas_functions`, the device functions assembled
  out-of-line (a non-empty list beyond the runtime's exception helpers means Julia did not
  inline them; compare `CUDABackend(always_inline = true)`). `ptxas_matches_attributes`
  says whether that regenerated compile reproduced the runtime's register count.

`ndrange` (an integer or a tuple of positive integers) is a launch of a dynamic KernelAbstractions
kernel that passes no `workgroupsize` (the launch the backend tunes), with the options of `backend`
(CUDA's `prefer_blocks`). Its block size comes from the functions a KernelAbstractions launch calls:
KernelAbstractions' own launch geometry with the backend's tuning (CUDA.jl's and AMDGPU.jl's
`launch_threads`). With an `ndrange` and recorded launches, the prediction is used: the caller asked
for that launch. An `ndrange` that would launch another specialization of the kernel (another number
of dimensions, or another launch mode), or that KernelAbstractions refuses (a kernel built with a static
`ndrange`), throws an `ArgumentError`; so does an invalid `ndrange` (not integers, an empty dimension, a
dimension that does not fit an `Int`), also next to `block_size`. A static workgroup size wins over it.
The prediction replays non-exported functions of KernelAbstractions' launch path and of the vendor
package's tuning, so it is made only with the exact released versions it was checked against:
KernelAbstractions 0.10.7, 0.10.8 or 0.10.9, with CUDA.jl 6.5.1 or 6.6.0, or AMDGPU.jl 2.12.0 or 2.13.1
(`GPUDiagnostics._prediction_checked`; see the resource report docs for what ran with which). With
another version, or on a backend without it, the `ndrange` is not used and a warning says so.

The `f` form maps [`compiled_kernels`](@ref)`(f, backend; pattern)` through the report
(possibly empty); running `f` launches whatever `f` launches. The report itself launches
nothing; the AMD ISA dump and the NVIDIA PTX regeneration re-run the compiler for a few seconds.
"""
function kernel_resources(backend::KA.Backend, ck::CompiledKernel;
        block_size::Union{Integer, Nothing} = nothing, ndrange = nothing)
    _require(backend, :resources, :kernel_resources)
    block_size === nothing || block_size > 0 || throw(ArgumentError("kernel_resources: block_size must be > 0 (got $block_size)"))
    nd = ndrange === nothing ? nothing : _ndrange_tuple(ndrange)
    launched = ck.launches === nothing ? Pair{Int, Int}[] : _launched_block_sizes(ck.launches)
    block_size, source = _choose_block_size((;
        given = block_size,
        static = ck.workgroup_size,
        predicted = nd === nothing ? nothing : () -> backend_predicted_block_size(backend, ck, nd),
        launched = isempty(launched) ? nothing : first(first(launched)),
        suggested = () -> supports(backend, Val(:occupancy)) ? backend_suggested_block_size(backend, ck.kernel) : nothing))
    # an `ndrange` the report could not use is said, not dropped: the caller asked for that launch
    nd === nothing || source in (:given, :static, :predicted) ||
        @warn "kernel_resources: the ndrange was not used, the block size is $source. No prediction on this backend, " *
            "or not with these versions: KernelAbstractions $(something(pkgversion(KA), "of an unknown version")) and the " *
            "vendor package loaded (checked: $(_checked_versions_text()))"
    attrs = map(_reported, backend_kernel_attributes(backend, ck.kernel))   # registers, local/shared/const bytes, max threads
    isa = backend_kernel_isa_info(backend, ck)                              # vendor extras (may be empty)
    occupancy = if supports(backend, Val(:occupancy))
        occ = backend_kernel_occupancy(backend, ck.kernel, Int(block_size))   # active blocks/SM + device capacities
        warps_per_block = cld(Int(block_size), occ.warp_size)
        max_warps = occ.max_threads_per_sm ÷ occ.warp_size
        active_warps = occ.active_blocks_per_sm * warps_per_block
        max_warps > 0 ?
            KernelOccupancy(occ.active_blocks_per_sm, active_warps, max_warps, occ.warp_size,
                occ.max_threads_per_sm, occ.shared_mem_per_sm, active_warps / max_warps) :
            missing
    else
        missing
    end
    return KernelResources(ck.name, ck.signature, Int(block_size), attrs.registers, attrs.local_mem_bytes,
        attrs.shared_mem_bytes, attrs.const_mem_bytes, attrs.max_threads_per_block, occupancy, isa, source, launched)
end
kernel_resources(f, backend::KA.Backend; pattern::Union{Regex, AbstractString, Nothing} = nothing, kwargs...) =
    [kernel_resources(backend, ck; kwargs...) for ck in compiled_kernels(f, backend; pattern)]

function _ndrange_tuple(ndrange)
    nd = ndrange isa Integer ? (ndrange,) : ndrange isa Tuple && all(x -> x isa Integer, ndrange) ? ndrange :
        throw(ArgumentError("kernel_resources: ndrange must be an integer or a tuple of integers, got $(repr(ndrange))"))
    all(>(0), nd) || throw(ArgumentError("kernel_resources: an ndrange with an empty dimension launches nothing, got $nd"))
    all(<=(typemax(Int)), nd) || throw(ArgumentError("kernel_resources: every dimension of an ndrange must fit an Int, got $nd"))
    return Int.(nd)
end

"""    backend_suggested_block_size(backend, kernel) -> Union{Int, Nothing}

Backend hook (`:occupancy`, optional): the block size the vendor runtime suggests for the vendor
`kernel` object, the one its KernelAbstractions backend asks for when the workgroup size is
dynamic (CUDA: `launch_configuration(fun).threads`; AMD: `HIP.launch_configuration(fun).groupsize`,
capped at the function's maximum threads per block). Default: `nothing`, and the report falls
back to an assumed size."""
backend_suggested_block_size(::KA.Backend, kernel) = nothing

"""    backend_predicted_block_size(backend, ck::CompiledKernel, ndrange::Tuple) -> Union{Int, Nothing}

Backend hook (`:resources`, optional): the threads per block a launch of `ck` over `ndrange`
gets on `backend`, computed by the functions the backend's KernelAbstractions launch calls, not
by a copy of their rules. The vendor extensions call `GPUDiagnostics._ka_launch_block_size` with
their tuning function and `checked = GPUDiagnostics._prediction_checked(vendor, version)`, inside the
kernel's device scope. Throws an `ArgumentError` for an
`ndrange` that would launch another specialization of the kernel. Default: `nothing` (no prediction)."""
backend_predicted_block_size(::KA.Backend, ck, ndrange) = nothing

# The versions the prediction below is made with, an exact set of released versions of
# KernelAbstractions and of the vendor package that holds the tuning function (CUDA.jl 6.5.1 pins
# CUDACore 6.5.1, where `CUDAKernels.launch_threads` lives). What ran: 0.10.9 with CUDA.jl 6.5.1 and 6.6.0,
# where the hardware suite holds this code against recorded launches, and with AMDGPU.jl 2.13.1 on an
# MI350X, where it holds it against the launched workgroup; 0.10.7 with AMDGPU.jl 2.12.0 on an MI350X,
# where an investigation script (not this code) matched the same rule. 0.10.8 has the same
# `backend_launch.jl` and `launch.jl` and was not run. It replays non-exported functions of the launch
# path, so another version gets no prediction until the hardware suite's sweep has passed with it (the
# suite says so): a number that is silently wrong would be worse than none.
const _KA_GEOMETRY_CHECKED = (v"0.10.7", v"0.10.8", v"0.10.9")
const _VENDOR_GEOMETRY_CHECKED = (; CUDA = (v"6.5.1", v"6.6.0"), AMDGPU = (v"2.12.0", v"2.13.1"))

# Whether the prediction is made with this vendor package's version and this KernelAbstractions:
# both in their sets, compared exactly (a prerelease or another patch is not in). Pure; each vendor
# extension calls it with its package's version.
_prediction_checked(vendor::Symbol, vendor_version, ka_version = pkgversion(KA)) =
    ka_version in _KA_GEOMETRY_CHECKED && vendor_version in get(_VENDOR_GEOMETRY_CHECKED, vendor, ())
_checked_versions_text() = "KernelAbstractions " * join(_KA_GEOMETRY_CHECKED, ", ") * "; " *
    join(("$(k).jl " * join(v, ", ") for (k, v) in pairs(_VENDOR_GEOMETRY_CHECKED)), "; ")

# The threads per block of a KernelAbstractions launch of the recorded kernel `ck` over `ndrange`
# on `backend`, from the calls KernelAbstractions makes at a launch (`launch_tuple` and
# `launch_kernel` in KernelAbstractions 0.10.9): the iteration space, the launch mode, the tuning
# and the launch geometry. `threads(nitems)` is the backend's tuning, what its
# `KernelInterface.launch_configuration` returns for the kernel. The kernel object is rebuilt from
# the recorded signature (the `@kernel` function, a singleton, and the static or dynamic sizes of
# its context type). Internals that moved in another KernelAbstractions version make this return
# `nothing` rather than a guess.
function _ka_launch_block_size(backend::KA.Backend, ck::CompiledKernel, ndrange::Tuple, threads; checked::Bool)
    checked || return nothing    # internals of an unchecked version: neither its layout nor its calls are read
    try
        K = typeof(ck.kernel)
        F, TT = K.parameters[1], K.parameters[2]
        C = TT isa DataType && TT <: Tuple && !isempty(TT.parameters) ? TT.parameters[1] : nothing
        C isa DataType && C <: KA.CompilerMetadata ||
            throw(ArgumentError("kernel_resources: $(ck.name) is not a KernelAbstractions kernel; an ndrange does not apply"))
        F isa DataType && Base.issingletontype(F) ||
            throw(ArgumentError("kernel_resources: the kernel function of $(ck.name) carries state; its launch cannot be rebuilt"))
        S, I, L = C.parameters[1], C.parameters[5], C.parameters[6]   # static ndrange, iteration space, launch mode
        N = I.parameters[1]
        length(ndrange) == N ||
            throw(ArgumentError("kernel_resources: $(ck.name) was compiled for a $N-dimensional ndrange, got $ndrange"))
        W = I.parameters[3]
        W <: KA.NDIteration.StaticSize && return prod(KA.NDIteration.get(W))
        obj = KA.Kernel{typeof(backend), W, S, F}(backend, F.instance)
        sized = KA.sizes_only(obj)
        r, wgs, iterspace, _ = try
            KA.launch_config(sized, ndrange, nothing)
        catch err   # KernelAbstractions refuses the range (a kernel built with a static ndrange): the caller's
            err isa ErrorException || rethrow()
            throw(ArgumentError("kernel_resources: KernelAbstractions refuses a launch of $(ck.name) over $ndrange: $(err.msg)"))
        end
        launch = KA.select_launch(sized, wgs, iterspace)
        typeof(launch) === L || throw(ArgumentError("kernel_resources: a launch of $(ck.name) over $ndrange is a " *
            "$(typeof(launch)); the recorded kernel was compiled for a $L launch"))
        range = something(r, KA.static_ndrange(obj))
        t = threads(KA.saturated_prod(KA.extents(range)))
        t === nothing && return nothing
        subgroups = KA.kernel_subgroups(obj)
        kctx = KA.mkcontext(obj, r, iterspace, launch; subgroups)
        _, _, items = KA.launch_geometry(sized, launch, subgroups, r, iterspace, kctx, Int(t))
        return prod(items)
    catch err
        # a layout or a function that moved: no guess. The caller's mistakes (ArgumentError) propagate.
        err isa Union{MethodError, UndefVarError, BoundsError} || (isdefined(Base, :FieldError) && err isa Base.FieldError) ||
            rethrow()
        @debug "kernel_resources: the launch geometry of this KernelAbstractions version differs" exception = err
        return nothing
    end
end

# The vendor runtimes report "not available" as a negative count (HIP's CONST_SIZE_BYTES is
# −1); the API boundary says `missing`.
_reported(x::Integer) = x < 0 ? missing : x
_reported(x) = x

"""    backend_kernel_attributes(backend, kernel) -> NamedTuple

Backend hook (`:resources`): what the compiler gave the vendor `kernel` object, as
`(; registers, local_mem_bytes, shared_mem_bytes, const_mem_bytes, max_threads_per_block)` —
a field the runtime cannot report is `missing` (a negative count is normalised to `missing`
by [`kernel_resources`](@ref))."""
function backend_kernel_attributes end

"""    backend_kernel_occupancy(backend, kernel, block_size) -> NamedTuple

Backend hook (`:occupancy`): the runtime's occupancy calculator for `kernel` at `block_size`
and the device capacities it is measured against, as `(; active_blocks_per_sm, warp_size,
max_threads_per_sm, shared_mem_per_sm)`."""
function backend_kernel_occupancy end

"""    backend_kernel_isa_info(backend, ck::CompiledKernel) -> Dict{String, Any}

Backend hook (optional): vendor extras for the resource report — SGPR/VGPR/spill counts from
the AMD ISA dump, `ptxas` figures on NVIDIA. Default: empty."""
backend_kernel_isa_info(::KA.Backend, ck::CompiledKernel) = Dict{String, Any}()

# ── Pure helpers (vendor-neutral, tested on the CPU) ────────────────────────────────────────

"""    backend_wrap_kernel(kernel) -> CompiledKernel

Build a [`CompiledKernel`](@ref) from a kernel record of type `K{F, TT}`, parametrized by the
Julia function type and the argument tuple type (the extensions' `RecordedKernel`, like the
vendors' own kernel structs). A backend whose kernel type is shaped differently adds its own method."""
function backend_wrap_kernel(kernel)
    F, TT = typeof(kernel).parameters[1], typeof(kernel).parameters[2]
    return CompiledKernel(string(nameof(F)), string(TT), _static_workgroup_size(TT), kernel)
end

# Static KernelAbstractions workgroup size of a compiled kernel from its argument types: KA
# kernels take a `CompilerMetadata{…, Iterspace}` context first, whose `NDRange{N, Blocks,
# Workitems, …}` records a static workgroup size as `StaticSize{(256,)}`. `nothing` when the
# size is dynamic or the kernel is not a KA kernel.
function _static_workgroup_size(@nospecialize(TT::Type))
    TT <: Tuple && length(TT.parameters) >= 1 || return nothing
    ctx = TT.parameters[1]
    ctx isa DataType && ctx <: KA.CompilerMetadata && length(ctx.parameters) >= 5 || return nothing
    iterspace = ctx.parameters[5]
    iterspace isa DataType && iterspace <: KA.NDIteration.NDRange && length(iterspace.parameters) >= 3 || return nothing
    W = iterspace.parameters[3]
    W isa DataType && W <: KA.NDIteration.StaticSize || return nothing
    return prod(KA.NDIteration.get(W))
end

# Parse the resource figures the LLVM AMDGPU backend writes into a kernel's ISA dump: the
# `; Kernel info:` comment block (`; NumVgprs: 123`, `; ScratchSize: 584`, `; Occupancy: 10`,
# …) and the code-object metadata YAML (`.sgpr_spill_count: 83`, `.group_segment_fixed_size:
# 65536`, …). Returns the figures found (any subset; an empty Dict for text without them).
const _AMDGPU_INFO_KEYS = (
    # "; <Key>: <n>" comment lines                     → report key
    "NumSgprs" => "sgpr_count", "TotalNumSgprs" => "sgpr_count", "NumVgprs" => "vgpr_count",
    "NumAgprs" => "agpr_count", "TotalNumVgprs" => "total_vgpr_count",
    "ScratchSize" => "scratch_bytes", "Occupancy" => "occupancy_waves_per_simd",
    "codeLenInByte" => "code_bytes",
    # ".<key>: <n>" metadata lines
    ".sgpr_count" => "sgpr_count", ".vgpr_count" => "vgpr_count", ".agpr_count" => "agpr_count",
    ".sgpr_spill_count" => "sgpr_spill_count", ".vgpr_spill_count" => "vgpr_spill_count",
    ".group_segment_fixed_size" => "lds_bytes", ".private_segment_fixed_size" => "scratch_bytes",
    ".max_flat_workgroup_size" => "max_flat_workgroup_size", ".wavefront_size" => "wavefront_size",
    ".kernarg_segment_size" => "kernarg_bytes",
)
function _parse_amdgpu_kernel_info(asm::AbstractString)
    info = Dict{String, Any}()
    for line in eachline(IOBuffer(asm))
        m = match(r"^\s*;\s*(\w+)\s*[:=]\s*(\d+)", line)            # "; NumVgprs: 123", "; codeLenInByte = 42124"
        m === nothing && (m = match(r"^\s*(\.\w+):\s*(\d+)\s*$", line))   # ".vgpr_count:     123"
        m === nothing && continue
        key = m[1]
        for (src, dst) in _AMDGPU_INFO_KEYS
            src == key || continue
            # the metadata YAML is authoritative where both forms name the same figure
            (haskey(info, dst) && !startswith(key, '.')) || (info[dst] = parse(Int, m[2]))
            break
        end
        # `; LDSByteSize: 65536 bytes/workgroup (compile time only)`
        m2 = match(r"^\s*;\s*LDSByteSize:\s*(\d+)", line)
        m2 === nothing || haskey(info, "lds_bytes") || (info["lds_bytes"] = parse(Int, m2[1]))
    end
    return info
end

# One `Function properties for <name>` block of `ptxas --verbose`: a function of the kernel's
# code (the entry, or a device function assembled out of line) with its own stack frame and the
# bytes of spill stores and loads the allocator emitted in it (width x instructions, static).
const _PtxasFunction = NamedTuple{(:name, :entry, :stack_frame_bytes, :spill_store_bytes, :spill_load_bytes),
    Tuple{String, Bool, Int, Int, Int}}

# Parse `ptxas --verbose` output for the entry function: its stack frame / spill bytes and
# register count, plus the names of the other functions ptxas assembled (device functions
# Julia left out of line — the runtime's exception helpers always appear). ptxas prints:
#   ptxas info    : Compiling entry function '<entry>' for 'sm_120a'
#   ptxas info    : Function properties for <entry>
#       1712 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
#   ptxas info    : Used 128 registers, used 0 barriers, 1712 bytes cumulative stack size
#   ptxas info    : Function properties for julia_GPUCubicSpline_15704
#       0 bytes stack frame, 0 bytes spill stores, 8 bytes spill loads
# Returns the figures found (an empty Dict for text without them).
function _parse_ptxas_verbose(log::AbstractString)
    info = Dict{String, Any}()
    entry = nothing          # the first entry ptxas compiles: the kernel
    entries = 1              # entries in the log: with several, which one calls a device function is not known
    compiling = nothing      # the entry whose compilation the current lines belong to
    current = nothing
    others = String[]
    funcs = _PtxasFunction[]
    for line in eachline(IOBuffer(log))
        m = match(r"Compiling entry function '([^']+)'", line)
        if m !== nothing
            compiling = m[1]
            entry === nothing ? (entry = compiling) : (entries += 1)
            current = nothing
            continue
        end
        compiling == entry || continue      # a second entry in the log is another kernel: not this report's
        m = match(r"Function properties for (\S+)", line)
        if m !== nothing
            current = m[1]
            current == entry || push!(others, current)
            continue
        end
        m = match(r"(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads", line)
        if m !== nothing && current !== nothing
            f = _PtxasFunction((String(current), current == entry, parse(Int, m[1]), parse(Int, m[2]), parse(Int, m[3])))
            push!(funcs, f)
            if f.entry      # the entry function's own figures: callees are reported separately below
                info["stack_frame_bytes"] = f.stack_frame_bytes
                info["spill_store_bytes"] = f.spill_store_bytes
                info["spill_load_bytes"] = f.spill_load_bytes
            end
            current = nothing
            continue
        end
        # ptxas may leave the cumulative stack out ("Used 10 registers, used 0 barriers"); the key is then absent.
        m = match(r"Used (\d+) registers", line)
        if m !== nothing
            info["ptxas_registers"] = parse(Int, m[1])
            ms = match(r"(\d+) bytes cumulative stack size", line)
            ms === nothing || (info["cumulative_stack_bytes"] = parse(Int, ms[1]))
        end
    end
    callees = filter(f -> !f.entry, funcs)
    # totals over the callees only when every function ptxas named also got its figures: a log cut
    # short would otherwise read as callees without spills
    # ... and only for a log with one entry (the package compiles one kernel per module): with
    # several, a device function printed between them cannot be given to one of them
    complete = !isempty(funcs) && length(callees) == length(others) && entries == 1
    complete && merge!(info, _ptxas_callee_figures(callees))
    isempty(others) || entries > 1 || (info["ptxas_functions"] = others)   # the entry name itself is mangled noise
    return info
end

# What `kernel_resources(...).isa` reports about the functions assembled out of line, from their
# `_PtxasFunction` blocks (the entry function is not among `callees`). Two disjoint groups, so
# that entry + callee + exception helper is the whole kernel and equals the tagged spill bytes
# of a listing of the same compilation: the device functions Julia did not inline, and the
# exception path (`is_exception_helper`: by name, so a misfiled function moves bytes between
# the two groups and leaves their sum right). Frames are live along one call chain only and
# ptxas prints the cumulative stack itself, so only the largest frame among the device
# functions is reported, not a sum.
function _ptxas_callee_figures(callees::Vector{_PtxasFunction})
    helpers = filter(f -> is_exception_helper(f.name), callees)
    others = filter(f -> !is_exception_helper(f.name), callees)
    total(fs, field) = sum((getfield(f, field) for f in fs); init = 0)
    return Dict{String, Any}(
        "callee_spill_store_bytes" => total(others, :spill_store_bytes),
        "callee_spill_load_bytes" => total(others, :spill_load_bytes),
        "exception_helper_spill_store_bytes" => total(helpers, :spill_store_bytes),
        "exception_helper_spill_load_bytes" => total(helpers, :spill_load_bytes),
        "callee_stack_frame_bytes_max" => maximum((f.stack_frame_bytes for f in others); init = 0))
end
