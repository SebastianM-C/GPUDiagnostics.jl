"""
    CounterSet

A profiler preset: native `metrics`, the `validated_on` architecture/tool descriptions,
`passes` (known only in the first of those validation contexts), and `notes`. Presets express intent;
they do not promise identical counters or collection cost on different architectures.
"""
struct CounterSet
    metrics::Vector{String}
    validated_on::Vector{String}
    passes::Union{Missing, Int}
    notes::String
end

"""
    HWDispatch

Identity and metadata for one logical profiled launch. `id` is tool-local, so identify a
dispatch with `(process_id, device_id, context_id, queue_id, id)`. Numeric IDs retain the
profiler's indexing. `start_s` is in the tool's clock domain, not a host epoch. `duration_s`
is a profiled duration, potentially assembled over replay passes. `resources` and `device`
contain native metadata for THIS dispatch. Unavailable fields are `missing`; `slots` is
the caller's work-item iteration count for this launch, not inferred from the grid.
"""
struct HWDispatch
    id::Int
    process_id::Union{Missing, Int}
    device_id::Union{Missing, Int}
    context_id::Union{Missing, Int}
    queue_id::Union{Missing, Int}
    kernel::String
    start_s::Union{Missing, Float64}
    duration_s::Union{Missing, Float64}
    resources::Dict{String, Any}
    device::Dict{String, Any}
    slots::Union{Missing, Float64}
end

"""
    HWCounters

Portable per-dispatch counter data for one selected kernel. `dispatches` aligns with rows
of `values`; `counters` names its columns, and `units` retains each native metric's unit
(missing where the tool does not supply one). Index by native name: `hc["SQ_WAVES"]`.
`vendor`, `tool`, `name`, `kernel`, and `provenance` describe the collection. Parsers never
load a GPU package, run a profiler, or silently summarize launches. Use
[`hw_counter_derived`](@ref) for derived columns and [`hw_counter_summary`](@ref) for reduction.
"""
struct HWCounters
    vendor::Symbol
    tool::Symbol
    name::String
    kernel::String
    dispatches::Vector{HWDispatch}
    counters::Vector{String}
    values::Matrix{Union{Missing, Float64}}
    units::Dict{String, Union{Missing, String}}
    provenance::Dict{String, Any}
end
Base.length(h::HWCounters) = length(h.dispatches)
Base.keys(h::HWCounters) = h.counters
Base.haskey(h::HWCounters, key::AbstractString) = key in h.counters
function Base.getindex(h::HWCounters, key::AbstractString)
    j = findfirst(==(key), h.counters)
    j === nothing && throw(KeyError(key))
    return h.values[:, j]
end
Base.show(io::IO, h::HWCounters) = print(io, "HWCounters(", h.tool, ": ", length(h),
    " dispatches of ", first(split(h.kernel, '(')), " × ", length(h.counters), " counters)")

"""
    HWCounterAvailability

Tool discovery, separate from permission to collect: `tool`, `executable` (path or
`missing`), `available::Bool`, `permitted::Union{Missing,Bool}`, `searched` (the
executables looked for, in order: the one given, or the places [`hw_counter_status`](@ref)
searches) and `detail` (why `permitted` is what it is; empty when not checked). Discovery
([`hw_counter_status`](@ref)) leaves `permitted = missing`; only a profiling run
([`hw_counter_permission`](@ref)) establishes access.
"""
struct HWCounterAvailability
    tool::Symbol
    executable::Union{Missing, String}
    available::Bool
    permitted::Union{Missing, Bool}
    searched::Vector{String}
    detail::String
end
# 0.9's constructor
HWCounterAvailability(tool, executable, available, permitted) =
    HWCounterAvailability(tool, executable, available, permitted, String[], "")
# By content, as before `searched` (a Vector) was a field: two discoveries that found the same are equal (`missing`
# fields equal, as the default comparison of the 0.9 struct had them).
const _AVAILABILITY_FIELDS = fieldnames(HWCounterAvailability)
Base.:(==)(a::HWCounterAvailability, b::HWCounterAvailability) = isequal(a, b)
Base.isequal(a::HWCounterAvailability, b::HWCounterAvailability) = all(f -> isequal(getfield(a, f), getfield(b, f)), _AVAILABILITY_FIELDS)
Base.hash(a::HWCounterAvailability, h::UInt) = foldr((f, acc) -> hash(getfield(a, f), acc), _AVAILABILITY_FIELDS; init = hash(:HWCounterAvailability, h))

_counter_vendor(v::Symbol) = v in (:amd, :nvidia) ? v : throw(ArgumentError("unknown counter vendor :$v"))

"""
    HWCounterCollector

External profiler selected by a backend extension. Use [`RocprofV3`](@ref) or
[`NsightCompute`](@ref) explicitly when preparing an external workload without a GPU runtime.
"""
abstract type HWCounterCollector end

"""    backend_counter_collector(backend) -> HWCounterCollector

Backend hook (`:hw_counters`): select the external profiler used by collection commands
and tool discovery. The CUDA extension returns `NsightCompute()` and the AMDGPU extension
returns `RocprofV3()`. CSV parsing does not use this hook or load an extension.
"""
backend_counter_collector(b::Backend) = throw(BackendUnsupported(b, :hw_counters, :hw_counter_command))

# The executables a collector looks for when the caller passes none, in order: names looked up on PATH
# or paths. The first that exists is the one it runs.
_executable_candidates(c::HWCounterCollector) = [String(_counter_tool(c))]
function _default_executable(c::HWCounterCollector)
    cs = _executable_candidates(c)
    i = findfirst(x -> Sys.which(x) !== nothing, cs)
    return i === nothing ? first(cs) : cs[i]
end
# Other names of a preset's metrics, which the command also asks for (see `_NCU_SPELLINGS`), and the preset
# metrics a raw counter table does not hold: none by default.
_metric_spellings(::HWCounterCollector) = Dict{String, Vector{String}}()
_report_only_metrics(::HWCounterCollector) = String[]
# A preset's metrics with each metric's other names after it.
function _with_spellings(collector::HWCounterCollector, metrics)
    spell = _metric_spellings(collector)
    return unique!(String[m for c in metrics for m in (c, get(spell, c, String[])...)])
end

"""    hw_counter_status(backend; executable = nothing) -> HWCounterAvailability
    hw_counter_status(collector::HWCounterCollector; executable = nothing)

Discover the profiler executable without initializing a GPU or asserting profiling
permissions. An unsupported backend reports unavailable. A supplied path can locate a
tool outside PATH. Without one, Nsight Compute is looked for on PATH, then in the CUDA
toolkit (`\$CUDA_HOME/bin`, `\$CUDA_PATH/bin`, `/usr/local/cuda/bin`), then in the standalone
installs under `/opt/nvidia/nsight-compute/<version>/`, newest version first; for
`ROCBackend()` the default is the rocprofv3 of the ROCm install AMDGPU loaded, when it has
one (see [`RocprofV3`](@ref)). `searched` lists the places looked at, in that order, and
[`hw_counter_command`](@ref) runs the executable found. This does not run the tool: see
[`hw_counter_permission`](@ref) for whether it may collect.
"""
function hw_counter_status(b::Backend; kwargs...)
    supports(b, :hw_counters) || return HWCounterAvailability(:none, missing, false, missing)
    return hw_counter_status(backend_counter_collector(b); kwargs...)
end
function hw_counter_status(collector::HWCounterCollector; executable = nothing)
    tool = _counter_tool(collector)
    searched = executable === nothing ? _executable_candidates(collector) : [String(executable)]
    i = findfirst(c -> Sys.which(c) !== nothing, searched)
    path = i === nothing ? missing : Sys.which(searched[i])
    return HWCounterAvailability(tool, path, !ismissing(path), missing, searched, "")
end

"""    hw_counters_available(backend; executable = nothing) -> Bool
    hw_counters_available(collector::HWCounterCollector; executable = nothing)

Whether the backend has a collector and its tool is discoverable. This is NOT a permission
check; [`hw_counter_status`](@ref) leaves permission unknown and does not run the collector.
"""
hw_counters_available(v::Union{Backend, HWCounterCollector}; kwargs...) = hw_counter_status(v; kwargs...).available

# The package a child process loads to get the backend: the extensions name it (CUDA.jl defines `CUDABackend` in its
# `CUDACore` subpackage, which an environment with CUDA cannot load by that name); otherwise the backend type's package.
_backend_package(b::Backend) = nameof(Base.moduleroot(parentmodule(typeof(b))))

"""
    hw_counter_permission(backend; executable = nothing, timeout_s = 600, kwargs...) -> HWCounterAvailability

Whether the profiler may collect counters here, found the only way it can be: by collecting. A
child process of this Julia, with the active project, loads the backend's package (CUDA.jl,
AMDGPU.jl) and launches one broadcast kernel on its default device, under
[`hw_counter_command`](@ref) with the `:issue` preset (`kwargs` go to that command, e.g.
`set`, or a rocprofv3 device qualifier). The result is the [`hw_counter_status`](@ref) of the
collector with `permitted` and `detail` set:

- `true` — a launch of the child has its counters;
- `false` — the tool reported that the driver refused (Nsight Compute's `ERR_NVGPUCTRPERM`,
  which it writes to its log file, not to the terminal; containers on rented GPUs often
  refuse);
- `missing` — neither: no tool found, the backend has no collector, or the run failed for
  another reason (the package is not in the active project, no GPU, the collector could not
  start); `detail` holds the tool's or the child's last messages.

On AMD the result is `true` or `missing`, never `false`: no rocprofv3 message that means a
refusal of counter access is known (on an MI300X VM, without access to `/dev/kfd` the GPU
runtime itself does not start, which is `missing` here).

It takes as long as starting Julia, loading the package and compiling one kernel under the
profiler, from about 8 s (MI300X) to tens of seconds; run it before a long job, not inside
one. The answer is for this process's user and the child's default device (the first one
visible to it, as `CUDA_VISIBLE_DEVICES` / `ROCR_VISIBLE_DEVICES` select): another device or
user can be allowed or refused otherwise. `dir` and `name` are the check's own and cannot be
passed.
"""
function hw_counter_permission(b::Backend; executable = nothing, timeout_s::Union{Nothing, Real} = 600, kwargs...)
    bad = intersect(keys(kwargs), (:dir, :name))
    isempty(bad) || throw(ArgumentError("hw_counter_permission: $(join(bad, " and ")) are chosen by the check, not passed"))
    st = hw_counter_status(b; executable)
    result(permitted, detail) = HWCounterAvailability(st.tool, st.executable, st.available, permitted, st.searched, detail)
    supports(b, :hw_counters) || return result(missing, "$(nameof(typeof(b))) has no counter collector")
    st.available || return result(missing, "no $(st.tool) found; searched $(join(st.searched, ", "))")
    pkg = _backend_package(b)
    script = "using $pkg; a = $pkg.zeros(Float32, 1 << 16); a .+= 1f0; $pkg.synchronize()"
    project = something(Base.active_project(), "@.")
    child = `$(Base.julia_cmd()) --startup-file=no --project=$project -e $script`
    return mktempdir() do dir
        cmd = hw_counter_command(b, child; dir, name = "permission", executable = st.executable, timeout_s, kwargs...)
        out = IOBuffer()
        proc = try
            run(pipeline(ignorestatus(cmd); stdout = out, stderr = out))
        catch e
            e isa Base.IOError || rethrow()       # the command could not start (no `timeout`, an executable gone)
            return result(missing, "the collection could not start: " * sprint(showerror, e))
        end
        text = String(take!(out))
        logs = join((read(f, String) for f in readdir(dir; join = true) if endswith(f, ".csv")), "\n")
        if occursin("ERR_NVGPUCTRPERM", text) || occursin("ERR_NVGPUCTRPERM", logs)
            return result(false, "the driver refused profiling access (ERR_NVGPUCTRPERM): this user may not read " *
                "the GPU's performance counters on this system")
        end
        hs = try
            hw_counter_kernels(dir; name = "permission")
        catch e
            e isa ArgumentError || rethrow()
            sprint(showerror, e)
        end
        if hs isa Vector && any(h -> any(x -> !ismissing(x) && x > 0, h.values), hs)
            n = sum(length, hs)
            return result(true, "collected $(n) launch$(n == 1 ? "" : "es") of a broadcast kernel with $(st.executable)")
        end
        lines = filter(!isempty, strip.(split(text, '\n')))
        errors = filter(l -> startswith(l, "ERROR:") || startswith(l, "==ERROR=="), lines)
        last_lines = join(unique!([first(errors, 3); last(lines, 5)]), " | ")
        return result(missing, "the collection gave no counters (exit code $(proc.exitcode))" *
            (hs isa String ? ": " * hs : "") * (isempty(last_lines) ? "" : "; last output: " * last_lines))
    end
end

"""
    hw_counter_command(backend, cmd; set = :issue, dir, name,
                       metrics = nothing, env = (), timeout_s = 600, kill_after_s = 20, ...)
    hw_counter_command(collector::HWCounterCollector, cmd; kwargs...)

Build a `Cmd` wrapping a workload in rocprofv3 or Nsight Compute. Nothing is run or written
by this function. The caller creates `dir` and runs the command. The working directory and
environment are preserved; an `env` prefix sets [`PROFILER_ENV`](@ref) for the collector and the
workload (child processes inherit the marker whether or not ncu injects them; on Windows there is
no `env` and no marker). A `cmd` built with `addenv` or `setenv` carries its whole environment, and
so does the returned `Cmd`: printing it, as a failed `run` does, prints those variables. To set a few
variables use `env` instead, e.g. `env = ("JULIA_DEBUG" => "CUDA",)` (pairs, a `Dict` or a `NamedTuple`): they
go into the `env` prefix next to the marker, for the collector and the workload, over an inherited
variable of the same name, and nothing else of the environment enters the `Cmd`. They are part of the
command line, so printing the `Cmd` or listing processes shows them: keep secrets in the inherited
environment. (On Windows a non-empty `env` is an `ArgumentError`.)

`set` names a preset of
[`COUNTER_SETS`](@ref) (`:issue` when neither `set`, `metrics` nor ncu sections are given), or
several as a tuple or vector, `set = (:traffic, :caches)`, collected in one run as the union of
their metrics; a name the vendor has no preset for is an `ArgumentError`. One run of several presets
describes the same launches, and costs fewer replay passes than separate runs where the tool can
group their counters: `(:traffic, :caches)` took five passes per launch on sm_90 with Nsight Compute
2026.1.0 and 2026.3.1, as many as `:traffic` alone, and six on sm_80 with 2026.3.1. On AMD the union goes to rocprofv3 as one
`--pmc` group, which this package does not check against the hardware's counter limits: on gfx942 with
rocprofv3 1.1.0 a fifth TCC counter in one group aborted it (see the `:l2` notes); no AMD combination has
been run. Record the
combination in the readers' `provenance` as `counter_set = (:traffic, :caches)`, kept as
`"traffic+caches"`. A preset metric that some GPUs name differently is asked for under each name
(on NVIDIA, `dram__bytes_read.sum` is `dram__bytes_op_read.sum` on the RTX 50 series): the tool
leaves out the name the GPU does not have, and the readers take the one that is there. `metrics`
overrides the presets and is passed as given. `executable` overrides the tool location. A finite timeout
uses the external `timeout` utility; `nothing` disables it. The backend extension selects
the collector. For an external workload, explicitly pass `RocprofV3()` or `NsightCompute()`
without loading AMDGPU or CUDA. Vendor symbols are used only for offline parsing and preset
lookup, not collector selection.

AMD: `kernel_trace=true` (the dispatch trace rocprofv3 writes next to the counters; the parser
does not read it, but when no counter CSV appears it shows how far the workload got), optional
`kernel` regex filter; rocprofv3 follows child processes by itself. NVIDIA: `kernel`,
`launch_skip=0`, `launch_count=nothing`, `clock_control=:none`, `cache_control=:all`,
`replay_mode=:kernel`, `target_processes=:application` (`:all` when the GPU work runs in a
subprocess of the launched command; it also injects precompile workers and the sampler child).

NVIDIA section sets: `section_set` (ncu `--set`, e.g. `:detailed` or `:full`) and `sections`
(ncu `--section` identifiers, e.g. `["WarpStateStats", "SchedulerStats"]`) collect ncu's own
sections; without `set` or `metrics` they replace the default preset, with one they are
collected together. `ncu --list-sets` / `--list-sections` name what the installed version has.
A section set costs many replay passes per launch (25 to 27 for `:detailed` plus the two
sections above on sm_120, depending on the ncu version), so select launches with `kernel`, a
window or `launch_count`.
`profile_from_start=false` starts ncu with profiling off: only launches inside
[`hw_counter_window`](@ref) (or the workload's own `cuProfilerStart` / `cuProfilerStop`)
are profiled, which selects a steady-state window without counting launches.

NVIDIA writes `<name>_ncu.csv` and `<name>.ncu-rep` (`<name>.ncu-repz` with Nsight Compute 2026.3.1); AMD writes `<name>_counter_collection.csv`
and its companion files. Preset metric availability and pass counts depend on architecture.
Profiling can replay/serialize work and change cache state; profiled times are not ordinary
execution times. Filter and warm up a small workload explicitly.
"""
function hw_counter_command(b::Backend, cmd::Cmd; kwargs...)
    _require(b, :hw_counters, :hw_counter_command)
    return hw_counter_command(backend_counter_collector(b), cmd; kwargs...)
end
function hw_counter_command(collector::HWCounterCollector, cmd::Cmd; set::Union{Nothing, Symbol, Tuple, AbstractVector} = nothing,
        dir::AbstractString, name::AbstractString, metrics = nothing, executable = nothing, env = (),
        timeout_s::Union{Nothing, Real} = 600, kill_after_s::Real = 20,
        kernel = nothing, kwargs...)
    vendor = _counter_vendor(collector)
    isempty(name) && throw(ArgumentError("name must not be empty"))
    basename(name) == name && name ∉ (".", "..") || throw(ArgumentError("name must be a file prefix, not a path"))
    timeout_s === nothing || (isfinite(timeout_s) && timeout_s > 0) || throw(ArgumentError("timeout_s must be positive and finite"))
    isfinite(kill_after_s) && kill_after_s > 0 || throw(ArgumentError("kill_after_s must be positive and finite"))
    # Collector-specific keywords are checked here, so a keyword of the other vendor's collector is
    # an ArgumentError naming the collector, not a MethodError from the private builder.
    bad = [k for k in keys(kwargs) if !(k in _collector_keywords(collector))]
    isempty(bad) || throw(ArgumentError("$(nameof(typeof(collector))) does not accept the keyword(s) $(join(bad, ", ")); it accepts $(join(_collector_keywords(collector), ", "))"))
    # ncu sections replace the default preset; an explicit `set` or `metrics` is collected next to them.
    sections = _collects_sections(collector, kwargs)
    if metrics === nothing
        if set === nothing && sections
            metrics = String[]
        else
            metrics = _with_spellings(collector, _preset_metrics(vendor, something(set, :issue)))
        end
    end
    metrics isa AbstractVector || throw(ArgumentError("metrics must be a vector of native names"))
    pmc = String.(metrics)
    (isempty(pmc) && !sections) || any(isempty, pmc) ? throw(ArgumentError("metrics must not be empty")) : nothing
    exe = executable === nothing ? _default_executable(collector) : String(executable)
    filter = kernel === nothing ? nothing : kernel isa Regex ? kernel.pattern : String(kernel)
    args = _counter_command_args(collector, exe, pmc; dir, name, kernel = filter, kwargs...)
    append!(args, cmd.exec)
    timeout_s === nothing || (args = ["timeout", "-k", string(kill_after_s), string(timeout_s), args...])
    return Cmd(Cmd(_marked(args, collector; env = _env_assignments(env))); env = cmd.env, dir = cmd.dir)
end
"""
    hw_counter_provenance(backend; set = :issue, metrics = nothing, kwargs...) -> Dict{String, Any}
    hw_counter_provenance(collector::HWCounterCollector; kwargs...)

The provenance of a collection made by [`hw_counter_command`](@ref) with the same keywords, to
pass as `provenance` to [`hw_counters`](@ref) or [`hw_counter_kernels`](@ref). The profilers do
not write their settings into the files the readers parse, so a reader knows them only from what
the caller states; this states it from the keywords the command was built with, defaults
included, so the two cannot disagree by a retyped value:

```julia
opts = (; set = (:traffic, :caches), profile_from_start = false)
run(hw_counter_command(NsightCompute(), work; dir = "prof", name = "step", opts...))
hs = hw_counter_kernels("prof"; name = "step", provenance = hw_counter_provenance(NsightCompute(); opts...))
```

It holds `counter_set` (the preset or presets, as [`hw_counter_command`](@ref) collects them;
absent when `metrics` overrides the presets or only ncu sections are collected) and, for Nsight
Compute, `clock_control`, `cache_control` and `replay_mode`. Every keyword of
[`hw_counter_command`](@ref) is accepted, and those that say nothing about the collection
(`dir`, `name`, `executable`, `env`, `timeout_s`, `kill_after_s`, `kernel`, launch selection) are
ignored, so one set of keywords serves both calls. Nothing is run, written or read. It is
still the caller's statement: it describes the command these keywords build, not a collection
that was made with other ones. The replay pass count is not here; the readers take it from the
collection itself.
"""
function hw_counter_provenance(b::Backend; kwargs...)
    _require(b, :hw_counters, :hw_counter_provenance)
    return hw_counter_provenance(backend_counter_collector(b); kwargs...)
end
function hw_counter_provenance(collector::HWCounterCollector; set::Union{Nothing, Symbol, Tuple, AbstractVector} = nothing,
        metrics = nothing, dir = nothing, name = nothing, executable = nothing, env = (), timeout_s = nothing, kill_after_s = nothing,
        kernel = nothing, kwargs...)
    bad = [k for k in keys(kwargs) if !(k in _collector_keywords(collector))]
    isempty(bad) || throw(ArgumentError("$(nameof(typeof(collector))) does not accept the keyword(s) $(join(bad, ", ")); it accepts $(join(_collector_keywords(collector), ", "))"))
    vendor = _counter_vendor(collector)
    out = Dict{String, Any}()
    # as in hw_counter_command: `metrics` overrides the presets, and ncu sections alone collect none
    if metrics === nothing && !(set === nothing && _collects_sections(collector, kwargs))
        out["counter_set"] = join(String.(_preset_names(vendor, something(set, :issue))), "+")
    end
    return merge!(out, _collection_settings(collector, kwargs))
end
# The settings of a collection the collector's command line carries and its output does not: none by default.
_collection_settings(::HWCounterCollector, kwargs) = Dict{String, Any}()

# The metrics of one preset, or the union of several (`(:traffic, :caches)`) in the order given.
function _preset_metrics(vendor, set)
    presets = _preset_names(vendor, set)
    # one preset: its metric vector as it is, as before several could be given
    length(presets) == 1 && set isa Symbol && return COUNTER_SETS[vendor][set].metrics
    out = String[]
    for s in presets
        append!(out, COUNTER_SETS[vendor][s].metrics)
    end
    return unique!(out)
end
# The preset names of `set` (a Symbol, or a tuple or vector of them), each a preset of the vendor, each once.
function _preset_names(vendor, set)
    presets = set isa Symbol ? (set,) : Tuple(set)
    isempty(presets) && throw(ArgumentError("set must name at least one preset"))
    out = String[]
    for s in presets
        s isa Symbol || throw(ArgumentError("set is a preset name or a tuple or vector of them, got $(repr(s))"))
        haskey(COUNTER_SETS[vendor], s) || throw(ArgumentError("unknown $vendor counter set :$s (available: $(join(sort!(collect(keys(COUNTER_SETS[vendor]))), ", ")))"))
    end
    return unique!(collect(Symbol, presets))
end

# The marker lets the workload (and `peak_flops_probe`) know it runs under a counter collector. Set through
# `env`, not `addenv`: that would copy all of ENV into the Cmd, which prints it (secrets included) on failure.
function _marked(args, collector; env::Vector{String} = String[], windows::Bool = Sys.iswindows())
    if windows   # no `env` there; `profiler_attached` still looks for the Nsight variables
        isempty(env) || throw(ArgumentError("the `env` keyword needs the `env` utility, which Windows does not have; set the variables in the calling process"))
        return args
    end
    # `env` reads every leading operand with a `=` as an assignment, and has no way to say otherwise.
    occursin('=', first(args)) && throw(ArgumentError("the collector's path contains `=`: $(first(args)); use another path, or a finite `timeout_s`"))
    return ["/usr/bin/env", PROFILER_ENV * "=" * String(_counter_tool(collector)), env..., args...]
end

# The `env` keyword as `NAME=value` operands of the `env` utility. It reads a leading `-` as an option and
# splits at the first `=`, so such names cannot be passed.
function _env_assignments(env)
    vars = env isa Pair ? (env,) : env isa Union{NamedTuple, AbstractDict} ? pairs(env) : env
    out = String[]
    for var in vars
        var isa Pair || throw(ArgumentError("env must hold `name => value` pairs, got $(typeof(var))"))
        name, value = String(first(var)), last(var)
        (isempty(name) || startswith(name, '-') || occursin(r"[=\0]", name)) &&
            throw(ArgumentError("invalid environment variable name $(repr(name))"))
        name == PROFILER_ENV && throw(ArgumentError("$PROFILER_ENV is set by hw_counter_command itself"))
        value isa Union{AbstractString, Symbol, Real} ||
            throw(ArgumentError("the value of environment variable $name must be a string or a number, got $(typeof(value))"))
        push!(out, name * "=" * string(value))
    end
    return out
end

"""
    PROFILER_ENV

The environment variable [`hw_counter_command`](@ref) sets in the profiled workload, to the
collector's tool name (`"ncu"` or `"rocprofv3"`). [`profiler_attached`](@ref) reads it.
"""
const PROFILER_ENV = "GPUDIAGNOSTICS_PROFILER"

"""    profiler_attached() -> Union{Nothing, String}

The counter collector this process runs under, or `nothing`. Checks the marker
[`hw_counter_command`](@ref) sets ([`PROFILER_ENV`](@ref)), then what a collector started by
hand leaves in the environment: the Nsight injection variables (`NV_TPS_LAUNCH_TOKEN`,
`NV_NSIGHT_INJECTION_TRANSPORT_TYPE`; seen under ncu 2026.3, reported as `"nsight"`),
`CUDA_INJECTION64_PATH` (a CUPTI injection, `"cuda-injection"`) and a rocprofiler library in
`LD_PRELOAD` (`"rocprofv3"`). Under a profiler, kernels are replayed or serialized and clocks may be
locked, so a rate measured in the process (a peak probe, a timing) is not a peak or a timing.
"""
function profiler_attached()
    v = get(ENV, PROFILER_ENV, "")
    isempty(v) || return v
    any(k -> !isempty(get(ENV, k, "")), ("NV_TPS_LAUNCH_TOKEN", "NV_NSIGHT_INJECTION_TRANSPORT_TYPE")) && return "nsight"
    isempty(get(ENV, "CUDA_INJECTION64_PATH", "")) || return "cuda-injection"
    occursin("rocprofiler", get(ENV, "LD_PRELOAD", "")) && return "rocprofv3"
    return nothing
end

"""    backend_counter_window_start(backend)

Backend hook (`:counter_window`): open the profiling range of an attached counter collector,
the call [`hw_counter_window`](@ref) makes before the workload, after `KA.synchronize`; wait here
for whatever work of the device that does not cover (other tasks' streams).
[`backend_counter_window_stop`](@ref) closes the range. The CUDA extension calls `cuProfilerStart`, a no-op without a profiler.
"""
backend_counter_window_start(b::Backend) = throw(BackendUnsupported(b, :counter_window, :hw_counter_window))

"""    backend_counter_window_stop(backend)

Backend hook (`:counter_window`): wait for the device's work and close the range
[`backend_counter_window_start`](@ref) opened, also when the wait fails. The CUDA extension calls
`cuProfilerStop`.
"""
backend_counter_window_stop(b::Backend) = throw(BackendUnsupported(b, :counter_window, :hw_counter_window))

# The open windows on one device. The first one in opens the profiling range and the last one out
# closes it, so nested and concurrent windows share a range. The lock is per device: opening and
# closing wait for the device, and must not make another device's windows wait too.
mutable struct _DeviceWindows
    const lock::ReentrantLock
    open::Int
end
const _WINDOWS = Dict{Tuple{DataType, Int}, _DeviceWindows}()
const _WINDOWS_LOCK = ReentrantLock()
_device_windows(b, dev) = @lock _WINDOWS_LOCK get!(() -> _DeviceWindows(ReentrantLock(), 0), _WINDOWS, (typeof(b), dev))
_window_device(b) = supports(b, :devices) ? gpu_device(b) : 0

"""
    hw_counter_window(f, backend)

Run `f()` inside the counter collector's profiling range and return its result: with
`hw_counter_command(...; profile_from_start = false)`, only launches made while a window is open
are profiled. The device is synchronized before the range opens and before it closes, so work
launched before the window is not in it, and all of `f`'s work is. Without an attached profiler
the range still costs those synchronizations (on CUDA of the whole context, so of every task's work).
Mark a steady-state window (after warm-up steps whose count depends on the run) instead of
counting launches with `launch_skip`; ranges may repeat, and every one is profiled.

Windows on one device share a range: it opens with the first and closes when the last one
ends, so a nested window changes nothing and concurrent windows (one per task) are all
profiled. The range covers the device, not the task: launches other tasks make meanwhile are
profiled too. Windows on different devices are separate ranges (on a multi-GPU machine this is
tested with a fake backend only, not under ncu). The device is the calling task's when the
window opens; the range closes on that device even if `f` selects another one.

Use it with `profile_from_start = false` only: in a collection that profiles from the start, the
end of the window also ends profiling for the rest of the run.

NVIDIA only (`:counter_window`) for now: no AMD equivalent is wired up, so on AMD select
launches with the `kernel` filter.
"""
function hw_counter_window(f, b::Backend)
    _require(b, :counter_window, :hw_counter_window)
    dev = _window_device(b)
    windows = _device_windows(b, dev)
    @lock windows.lock begin
        if windows.open == 0
            KA.synchronize(b)
            backend_counter_window_start(b)
        end
        windows.open += 1
    end
    try
        r = f()
        KA.synchronize(b)   # on the calling task's device, where it also reports a failed kernel
        return r
    finally
        @lock windows.lock begin
            windows.open -= 1
            windows.open == 0 && _close_window(b, dev)
        end
    end
end
function _close_window(b, dev)
    now = _window_device(b)
    now == dev && return backend_counter_window_stop(b)
    gpu_device!(b, dev)
    try
        return backend_counter_window_stop(b)
    finally
        gpu_device!(b, now)
    end
end

"""    hw_counter_export_command(report; output, executable) -> Cmd

Explicitly export a report (`.ncu-rep`, or `.ncu-repz` as Nsight Compute 2026.3.1 writes it) to
raw CSV with the system tool. This returns a command;
[`hw_counters`](@ref) itself never invokes external software. Output is overwritten by ncu.
`executable` defaults to the ncu [`hw_counter_status`](@ref) finds (`"ncu"` when it finds none).
"""
function hw_counter_export_command(report::AbstractString; output::AbstractString, executable::AbstractString = _default_executable(NsightCompute()))
    return `$executable --import $report --csv --page raw --print-units base --log-file $output`
end

"""
    hw_counters(path; vendor = nothing, name = nothing, kernel = nothing, slots = nothing,
                device_overrides = Dict(), provenance = Dict(), required_metrics = nothing) -> HWCounters
    hw_counters(vendor::Symbol, path; kwargs...)

Parse raw CSV, without GPU packages or system tools. `path` is an AMD collection directory
or counter CSV, or an NVIDIA raw CSV/directory. Detection must resolve exactly one collection;
use `vendor` and/or `name` to resolve ambiguity. `kernel` is a substring or regex selecting
ONE full kernel name. Without it, exactly one user kernel must be present.

`slots` is a positive scalar for all selected dispatches, a vector aligned with them, or
`:threads`: each dispatch's launched work-items (`resources["grid_size"]`; `missing` where the
collection does not record the launch geometry). A slot is whatever unit the per-slot columns
should be per: the algorithmic work units of the launch, or with `:threads` the work-items.
`device_overrides` maps native device IDs to dictionaries of known properties, e.g.
`Dict(1 => Dict("n_xcd" => 8, "wave_size" => 64))`. Unknown properties stay missing.
`required_metrics` optionally requires finite values of each listed counter on every
selected dispatch; use the preset's `.metrics` to detect silently omitted tool metrics. That
does not work for `:traffic`: its per-instruction metrics are in the report, not in this CSV,
and three of them are labels without a value (`memory_type`, `memory_access_type`,
`memory_access_size_type`).
`provenance` can record `tool_version`, `clock_control`, `cache_control`, `replay_mode`,
and `counter_set`; only allowlisted measurement fields are retained, never commands or paths.
A `counter_set` of several presets, `(:traffic, :caches)`, must name presets of the collection's
vendor and is kept as `"traffic+caches"` (each preset once, in the order given, as the command
collects them). Provenance is the caller's statement of how the collection was made; the reader
does not check the settings against the collection. When it names presets, the reader warns, by
name, of each of their metrics that no dispatch of the collection has a value of (under any of its
names, see [`hw_counter_command`](@ref)): the profilers leave out a metric the GPU or tool version
does not have without a message (Nsight Compute 2025.4.1 and 2026.3.1 on sm_120), and whatever is
derived from it is then `missing`. Pass the provenance of [`hw_counter_provenance`](@ref) to get
that check.
"""
function hw_counters(path::AbstractString; vendor = nothing, name = nothing, kernel = nothing, slots = nothing,
        device_overrides = Dict(), provenance = Dict(), required_metrics = nothing)
    file, collector, dispatches, rows, units = _counter_collection(path; vendor, name, device_overrides)
    _warn_unreported(collector, file, provenance, dispatches, rows)
    ids, kname = _select_dispatches(dispatches, kernel)
    return _build_counters(collector, file, dispatches, rows, units, ids, kname; slots, provenance, required_metrics)
end
hw_counters(v::Symbol, path::AbstractString; kwargs...) = hw_counters(path; vendor = v, kwargs...)

"""
    hw_counter_kernels(path; vendor = nothing, name = nothing, kernel = nothing, slots = nothing,
                       device_overrides = Dict(), provenance = Dict()) -> Vector{HWCounters}

Parse a collection that profiled several kernels (a window of a whole step, a section-set
run) into one [`HWCounters`](@ref) per full kernel name, in the order the kernels first
appear. `kernel` (substring or regex) keeps only the matching names; without it every kernel
but AMD's runtime blit kernels is kept. `vendor`, `name`, `device_overrides` and `provenance`
are those of [`hw_counters`](@ref), the warning of a preset's missing metrics included.
`slots` is `nothing` (no per-slot columns) or `:threads` (each dispatch's launched work-items,
including the padding to whole workgroups, so `fp32_flop_per_slot` is per work-item for every
kernel);
`required_metrics` is not accepted (a metric can be absent for one kernel of a collection).
Group and rank
the result with [`hw_counter_by_kernel`](@ref).
"""
function hw_counter_kernels(path::AbstractString; vendor = nothing, name = nothing, kernel = nothing,
        slots::Union{Nothing, Symbol} = nothing, device_overrides = Dict(), provenance = Dict())
    file, collector, dispatches, rows, units = _counter_collection(path; vendor, name, device_overrides)
    _warn_unreported(collector, file, provenance, dispatches, rows)
    ids = findall(d -> _kernel_matches(kernel, d.kernel), dispatches)
    isempty(ids) && throw(ArgumentError("kernel selection matched no dispatch (available: $(join(unique(d.kernel for d in dispatches), ", ")))"))
    return [_build_counters(collector, file, dispatches, rows, units, filter(i -> dispatches[i].kernel == k, ids), k;
                slots, provenance, required_metrics = nothing)
            for k in unique(dispatches[i].kernel for i in ids)]
end

# Find the one collection under `path` and parse it: (file, collector, dispatches, rows, units).
function _counter_collection(path::AbstractString; vendor = nothing, name = nothing, device_overrides = Dict())
    vendor === nothing || _counter_vendor(vendor)
    candidates = Tuple{Symbol, String}[]
    files = isdir(path) ? readdir(path; join = true) : isfile(path) ? [String(path)] :
        throw(ArgumentError("counter path does not exist: $path"))
    for file in files
        endswith(file, ".csv") || continue
        toolvendor = _counter_csv_vendor(file)
        toolvendor === nothing && continue
        vendor === nothing || vendor === toolvendor || continue
        prefix = _collection_name(file, toolvendor)
        name === nothing || prefix == name || continue
        push!(candidates, (toolvendor, file))
    end
    if isempty(candidates)
        # a file the profiler wrote without a counter table: the one passed, or the named collection's
        bare = [f for f in files if endswith(f, ".csv") && (isfile(path) || (name !== nothing && startswith(basename(f), name))) &&
            _counter_csv_vendor(f) === nothing]
        # rocprofv3 writes its agent info and traces beside the counter table, and the agent info first: alone they
        # mean the counter table was never written, not that one of them is a broken counter table
        side = isfile(path) ? String[] : [f for f in files if occursin(_ROCPROF_SIDE_FILE, basename(f)) &&
            (name === nothing || startswith(basename(f), name))]
        filter!(f -> !(f in side), bare)
        if isempty(bare) && !isempty(side)
            stem = replace(basename(first(side)), _ROCPROF_SIDE_FILE => "")
            throw(ArgumentError("no counter table at $path: it holds $(join(basename.(side), ", ")) but no " *
                "$(stem)_counter_collection.csv (rocprofv3) or $(stem)_ncu.csv (Nsight Compute). rocprofv3 writes the " *
                "agent info first, so the collection stopped before any counter row, or collected nothing that " *
                "matched (a kernel filter, an unsupported counter); its own output says which"))
        end
        for f in bare
            errors = collect(Iterators.take((strip(l) for l in eachline(f) if startswith(strip(l), "==ERROR==")), 3))
            isempty(errors) || throw(ArgumentError("$f has no counter table; the profiler reported: $(join(errors, " "))"))
        end
        isempty(bare) || throw(ArgumentError(
            "$(first(bare)) has no counter table: neither a rocprofv3 nor an Nsight Compute header. " *
            "A collection that has not finished, or that failed, leaves only the tool's messages there"))
        throw(ArgumentError("no counter collection at $path" * (vendor === nothing && name === nothing ? "" : " for the given vendor/name") *
            ": expected a rocprofv3 or Nsight Compute raw CSV (`.csv`), or a directory that holds one"))
    end
    length(candidates) == 1 || throw(ArgumentError("expected one counter collection, found $(length(candidates)) " *
        "($(join((basename(f) for (_, f) in candidates), ", "))); select one with vendor and/or name, or pass its CSV file"))
    v, file = only(candidates)
    return (file, (v === :amd ? _parse_rocprof(file; device_overrides) : _parse_ncu(file; device_overrides))...)
end

const _ROCPROF_SIDE_FILE = r"_(agent_info|[a-z_]*_trace|[a-z_]*_stats)\.csv$"
_collection_name(file, v) = chopsuffix(chopsuffix(basename(file), v === :amd ? "_counter_collection.csv" : "_ncu.csv"), ".csv")
# The header is the first line that is not an ncu `==PROF==` log line; anything else in the
# directory (a kernel trace, agent info) is rejected after that one line, not after the whole file.
function _counter_csv_vendor(file)
    for line in eachline(file)
        startswith(strip(line), "==") && continue
        isempty(strip(line)) && continue
        f = try
            _csv_fields(rstrip(line, '\r'))
        catch e
            e isa ArgumentError || rethrow()
            return nothing          # not a CSV this package reads: another file of the directory
        end
        "Dispatch_Id" in f && "Counter_Name" in f && return :amd
        "ID" in f && "Kernel Name" in f && ("Metric Name" in f || any(c -> occursin("__", c), f)) && return :nvidia
        return nothing
    end
    return nothing
end

const _COUNTER_PROVENANCE = ("tool_version", "clock_control", "cache_control", "replay_mode", "counter_set", "passes")
# The provenance is the caller's statement of how a collection was made, not something read from it. A
# `counter_set` of several presets is checked against the vendor's presets and named the way the command collects
# them (each once, in the order given), so one collection gets one string.
function _counter_provenance(input; vendor::Union{Nothing, Symbol} = nothing)
    out = Dict{String, Any}()
    for (k, v) in pairs(input)
        String(k) in _COUNTER_PROVENANCE || continue
        ismissing(v) && continue
        if String(k) == "counter_set" && v isa Union{Tuple, AbstractVector}
            all(x -> x isa Symbol, v) || throw(ArgumentError("provenance counter_set: several presets are given as Symbols, got $(repr(v))"))
            v = join(String.(vendor === nothing ? unique(v) : _preset_names(vendor, v)), "+")
        end
        v isa Union{AbstractString, Symbol, Real} || throw(ArgumentError("provenance values must be scalars"))
        out[String(k)] = v isa Symbol ? String(v) : v
    end
    return out
end
# The metrics of the presets the provenance names that no dispatch of the collection has a value of, under any of
# their names: what the profiler was asked for and left out. Empty when the provenance names no preset of the
# collector's vendor (a caller's `metrics`, ncu sections alone, or no provenance). The whole collection counts, not
# the kernels a reader selects: a metric is left out per chip and tool version, not per kernel.
function _unreported_metrics(collector::HWCounterCollector, provenance, dispatches, rows)
    s = get(_counter_provenance(provenance), "counter_set", nothing)
    s isa AbstractString || return String[]
    vendor = _counter_vendor(collector)
    presets = Symbol.(split(s, '+'))
    all(p -> haskey(COUNTER_SETS[vendor], p), presets) || return String[]
    spell = _metric_spellings(collector)
    skip = _report_only_metrics(collector)
    reported(m) = any(r -> !ismissing(get(r, m, missing)), rows) ||
        any(d -> haskey(d.resources, m) || haskey(d.device, m), dispatches)
    return [m for m in _preset_metrics(vendor, presets) if !(m in skip) && !any(reported, (m, get(spell, m, String[])...))]
end
function _warn_unreported(collector, file, provenance, dispatches, rows)
    isempty(dispatches) && return      # nothing was profiled: the reader says so, not that metrics are missing
    missed = _unreported_metrics(collector, provenance, dispatches, rows)
    isempty(missed) && return
    tool = _counter_tool(collector)
    @warn "$(basename(file)): $(length(missed)) metric(s) of the `$(_counter_provenance(provenance)["counter_set"])` " *
        "preset have no value in the collection: $(join(first(missed, 8), ", "))$(length(missed) > 8 ? " and $(length(missed) - 8) more" : ""). $tool leaves out a metric this GPU or tool " *
        "version does not have, without a message; what is derived from it is missing"
    return
end
_kernel_matches(k::Regex, name) = occursin(k, name)
_kernel_matches(k::AbstractString, name) = occursin(k, name)
_kernel_matches(::Nothing, name) = !startswith(name, "__amd_rocclr_")
function _select_dispatches(dispatches, kernel)
    ids = findall(d -> _kernel_matches(kernel, d.kernel), dispatches)
    names = unique(d.kernel for d in dispatches[ids])
    if length(names) != 1
        avail = unique(d.kernel for d in dispatches)
        list = join(first(avail, 8), ", ") * (length(avail) > 8 ? " and $(length(avail) - 8) more" : "")
        throw(ArgumentError("kernel selection matched $(length(names)) names; this reader takes one kernel name, so pass " *
            "`kernel` (a full name, or a Regex matching one; one function compiled for several argument types has one " *
            "name per specialization). For every kernel of the collection use hw_counter_kernels (one result per name) " *
            "or hw_counter_by_kernel (a table grouped by kernel). Names in the collection: $list"))
    end
    return ids, only(names)
end
function _counter_slots(slots, ds::AbstractVector{HWDispatch})
    n = length(ds)
    slots === nothing && return fill(missing, n)
    if slots === :threads   # the launch's work-items, where the collection records them
        return Union{Missing, Float64}[(g = get(d.resources, "grid_size", missing); g isa Real && g > 0 ? Float64(g) : missing) for d in ds]
    end
    slots isa Symbol && throw(ArgumentError("slots must be a number, a vector, nothing or :threads, not :$slots"))
    v = slots isa Real ? fill(slots, n) : collect(slots)
    length(v) == n || throw(ArgumentError("slots must align with the selected dispatches"))
    all(x -> x isa Real && isfinite(x) && x > 0, v) || throw(ArgumentError("slots must be positive and finite"))
    return Float64.(v)
end
function _with_slots(d::HWDispatch, slots)
    return HWDispatch(d.id, d.process_id, d.device_id, d.context_id, d.queue_id, d.kernel,
        d.start_s, d.duration_s, d.resources, d.device, slots)
end
function _build_counters(collector::HWCounterCollector, file, dispatches, rows, units, ids, name; slots, provenance, required_metrics)
    vendor = _counter_vendor(collector)
    ds = [_with_slots(d, s) for (d, s) in zip(dispatches[ids], _counter_slots(slots, dispatches[ids]))]
    counters = sort!(unique(String[k for i in ids for k in keys(rows[i])]))
    values = Matrix{Union{Missing, Float64}}(missing, length(ids), length(counters))
    for (i, src) in enumerate(ids), (j, c) in enumerate(counters)
        values[i, j] = get(rows[src], c, missing)
    end
    if required_metrics !== nothing
        required_metrics isa AbstractVector || throw(ArgumentError("required_metrics must be a vector of native names"))
        for c in required_metrics
            j = findfirst(==(c), counters)
            (j === nothing || any(ismissing, values[:, j])) &&
                throw(ArgumentError("required counter $c is unavailable on one or more selected dispatches"))
        end
    end
    prov = _counter_provenance(provenance; vendor)
    # The tool's own replay pass count is provenance of THIS selection: every selected dispatch must
    # agree, and a caller-supplied value wins. (ncu writes it per launch as profiler__replayer_passes.)
    if !haskey(prov, "passes")
        ps = [get(d.resources, "profiler__replayer_passes", missing) for d in ds]
        !isempty(ps) && all(x -> x isa Integer, ps) && allequal(ps) && (prov["passes"] = first(ps))
    end
    return HWCounters(vendor, _counter_tool(collector), _collection_name(file, vendor), name, ds,
        counters, values, Dict(c => get(units, c, missing) for c in counters), prov)
end

_safe_ratio(a, b) = ismissing(a) || ismissing(b) || b <= 0 ? missing : a / b
_finite_metric(x) = ismissing(x) || !isfinite(x) ? missing : Float64(x)

"""
    hw_counter_derived(hc) -> Dict{String, Vector{Union{Missing,Float64}}}

Derived columns aligned with `hc.dispatches`, never medians. Unavailable inputs, unsupported
architecture-specific normalization, and zero denominators produce `missing`. Keys whose
inputs were not collected are omitted. Common names are used only for defined comparable
quantities; vendor-specific estimates keep a vendor prefix. See the hardware-counter guide
for denominators and units. Summary reduction is explicit in [`hw_counter_summary`](@ref).
"""
function hw_counter_derived(h::HWCounters)
    out = Dict{String, Vector{Union{Missing, Float64}}}()
    for (i, d) in enumerate(h.dispatches)
        raw = Dict(c => h.values[i, j] for (j, c) in enumerate(h.counters))
        derived = h.vendor === :amd ? _amd_derived(raw, d) : _nvidia_derived(raw, d, h.units)
        for (k, v) in derived
            col = get!(() -> Vector{Union{Missing, Float64}}(missing, length(h)), out, k)
            col[i] = _finite_metric(v)
        end
    end
    return out
end

function _counter_stats!(out, key, values)
    v = Float64[x for x in values if !ismissing(x) && isfinite(x)]
    isempty(v) && return
    m = Float64(Statistics.median(v))
    out[key * "_median"] = m
    out[key * "_min"] = minimum(v)
    out[key * "_max"] = maximum(v)
    out[key * "_samples"] = length(v)
    m == 0 || (out[key * "_rel_spread"] = (maximum(v) - minimum(v)) / abs(m))
    return
end

"""
    hw_counter_summary(hc) -> Dict{String,Any}

Flat reduction with vendor/tool identity, the named device and resource properties common
to every selected dispatch (`device_n_cu`, `resources_registers`, …; the vendor-namespaced
passthrough entries such as `launch__*` and `device__attribute_*` stay on the dispatch), and
`<metric>_median/min/max/samples/rel_spread`. Native counters have `raw_` prefixes and
unit keys; derived columns have `derived_` prefixes. A total profiled duration is emitted
only when every dispatch has a duration. Different device/launch properties are not
silently represented by the first dispatch. Missing keys are omitted.
"""
function hw_counter_summary(h::HWCounters)
    out = Dict{String, Any}("vendor" => String(h.vendor), "tool" => String(h.tool),
        "kernel" => h.kernel, "dispatches" => length(h), "counters" => copy(h.counters))
    duration = [d.duration_s for d in h.dispatches]
    _counter_stats!(out, "dispatch_s", duration)
    all(!ismissing, duration) && (out["dispatch_total_s"] = sum(duration))
    for field in (:device, :resources)
        dicts = [getfield(d, field) for d in h.dispatches]
        for k in sort!(collect(union((Set(keys(d)) for d in dicts)...)))
            occursin("__", k) && continue   # vendor-namespaced passthrough metadata stays on the dispatch
            v = get(first(dicts), k, missing)
            ismissing(v) && continue
            all(d -> isequal(get(d, k, missing), v), dicts) && (out[String(field) * "_" * k] = v)
        end
    end
    sv = [d.slots for d in h.dispatches]
    !ismissing(first(sv)) && all(isequal(first(sv)), sv) && (out["slots"] = first(sv))
    for c in h.counters
        _counter_stats!(out, "raw_" * c, h[c])
        u = h.units[c]
        ismissing(u) || (out["raw_" * c * "_unit"] = u)
    end
    for (k, v) in hw_counter_derived(h)
        _counter_stats!(out, "derived_" * k, v)
    end
    for (k, v) in h.provenance
        out["collection_" * k] = v
    end
    return out
end
