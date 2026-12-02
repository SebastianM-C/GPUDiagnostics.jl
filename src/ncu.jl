"""
    NsightCompute()

Nsight Compute collector for an external NVIDIA workload. The CUDA extension selects
this automatically for `CUDABackend()`. Use it explicitly with [`hw_counter_command`](@ref)
or [`hw_counter_status`](@ref) when no CUDA runtime is loaded.
"""
struct NsightCompute <: HWCounterCollector end
_counter_vendor(::NsightCompute) = :nvidia
_counter_tool(::NsightCompute) = :ncu
# Where Nsight Compute is looked for (see `hw_counter_status`): PATH, the CUDA toolkit, then the standalone installs,
# newest version first. Installs of both kinds often stay off PATH (`/usr/local/cuda/bin` is not on it by default).
function _executable_candidates(::NsightCompute)
    out = ["ncu"]
    for v in ("CUDA_HOME", "CUDA_PATH")
        d = get(ENV, v, "")
        isempty(d) || push!(out, joinpath(d, "bin", "ncu"))
    end
    push!(out, "/usr/local/cuda/bin/ncu")
    append!(out, _ncu_versions("/opt/nvidia/nsight-compute"))
    return unique!(out)
end
# The `ncu` of each `<root>/<version>/` (`2026.3.1`, also four parts, `2024.1.1.0`), newest version first; none
# when the directory cannot be read. Windows installs (`Program Files`) are not searched: pass `executable` there.
function _ncu_versions(root)
    names = try
        isdir(root) ? readdir(root) : String[]
    catch e
        e isa Base.IOError || rethrow()
        String[]
    end
    version(d) = (p = tryparse.(Int, split(d, '.')); all(!isnothing, p) && length(p) >= 2 ? Tuple(p) : nothing)
    vs = [(v, d) for (v, d) in ((version(d), d) for d in names) if v !== nothing]
    return [joinpath(root, d, "ncu") for (_, d) in sort!(vs; by = first, rev = true)]
end
_collector_keywords(::NsightCompute) = (:launch_skip, :launch_count, :clock_control, :cache_control, :replay_mode,
    :target_processes, :section_set, :sections, :profile_from_start)
# Whether the call collects ncu sections, which can stand in for a metric list.
_collects_sections(::HWCounterCollector, kwargs) = false
_collects_sections(::NsightCompute, kwargs) =
    get(kwargs, :section_set, nothing) !== nothing || !isempty(something(get(kwargs, :sections, nothing), ()))

_section_name(s::Union{Symbol, AbstractString}, what) =
    (t = String(s); isempty(t) || occursin(r"[\s,]", t) ? throw(ArgumentError("invalid ncu $what $(repr(s))")) : t)

# The collection settings that decide what the counters describe, with the defaults of the command. The
# command builder and `hw_counter_provenance` both take them from here, so the two cannot state different
# defaults.
const _NCU_SETTINGS = (; clock_control = :none, cache_control = :all, replay_mode = :kernel)
function _check_ncu_settings(clock_control, cache_control, replay_mode)
    clock_control in (:none, :base, :boost) || throw(ArgumentError("invalid clock_control"))
    cache_control in (:none, :all) || throw(ArgumentError("invalid cache_control"))
    replay_mode in (:kernel, :application) || throw(ArgumentError("replay_mode must be :kernel or :application"))
    return nothing
end
function _collection_settings(::NsightCompute, kwargs)
    s = map(k -> get(kwargs, k, _NCU_SETTINGS[k]), (; clock_control = :clock_control, cache_control = :cache_control, replay_mode = :replay_mode))
    all(v -> v isa Symbol, s) || throw(ArgumentError("clock_control, cache_control and replay_mode are Symbols"))
    _check_ncu_settings(s.clock_control, s.cache_control, s.replay_mode)
    return Dict{String, Any}(String(k) => String(v) for (k, v) in pairs(s))
end

function _counter_command_args(::NsightCompute, exe, metrics; dir, name, kernel,
        launch_skip::Integer = 0, launch_count::Union{Nothing, Integer} = nothing,
        clock_control::Symbol = _NCU_SETTINGS.clock_control, cache_control::Symbol = _NCU_SETTINGS.cache_control,
        replay_mode::Symbol = _NCU_SETTINGS.replay_mode,
        target_processes::Symbol = :application, section_set::Union{Nothing, Symbol, AbstractString} = nothing,
        sections = String[], profile_from_start::Bool = true)
    launch_skip >= 0 || throw(ArgumentError("launch_skip must be non-negative"))
    launch_count === nothing || launch_count > 0 || throw(ArgumentError("launch_count must be positive"))
    _check_ncu_settings(clock_control, cache_control, replay_mode)
    target_processes in (:application, :all) || throw(ArgumentError("target_processes must be :application or :all"))
    sections = something(sections, String[])
    sections isa Union{AbstractVector, Tuple} || throw(ArgumentError("sections must be a vector of ncu section identifiers"))
    # ncu's own default is `all`. `:application` injects only the launched process (`env`/`bash -c` exec into it, so those
    # wrappers are fine); `:all` follows every child — needed when the GPU work runs in a
    # subprocess, and otherwise a way to inject precompile workers and the telemetry sampler.
    args = String[exe, "--target-processes", target_processes === :all ? "all" : "application-only"]
    # Sections and a metric list add up: ncu collects the union, and the raw page exports all of it.
    section_set === nothing || append!(args, ["--set", _section_name(section_set, "section set")])
    for s in sections
        append!(args, ["--section", _section_name(s, "section")])
    end
    isempty(metrics) || append!(args, ["--metrics", join(metrics, ',')])
    profile_from_start || append!(args, ["--profile-from-start", "off"])
    append!(args, ["--clock-control", String(clock_control), "--cache-control", String(cache_control),
        "--replay-mode", String(replay_mode), "--launch-skip", string(launch_skip),
        "--csv", "--page", "raw", "--print-units", "base",
        "--log-file", joinpath(dir, name * "_ncu.csv"), "--export", joinpath(dir, name)])
    kernel === nothing || append!(args, ["--kernel-name", "regex:" * kernel])
    launch_count === nothing || append!(args, ["--launch-count", string(launch_count)])
    push!(args, "--")
    return args
end

"""
    NVIDIA_STALL_REASONS

The warp stall reasons Nsight Compute reports on both sm_120 and sm_80, each with what it
means, as `reason => description`. The metric of reason `r` is
`smsp__average_warps_issue_stalled_<r>_per_issue_active.ratio`: the average number of warps
stalled for `r` per issued instruction, which reads as cycles per issued instruction spent in
`r`. `selected` is the issuing cycle itself (1 by construction) and `not_selected` means the
warp was ready but another one issued, so neither is a stall to fix. Architectures add
reasons of their own, which are not in this table, the presets or `top_stalls` (ncu 2026.3.1
lists `imc_miss` on sm_80 and `mio_throttle_pipe_mio` on sm_120); `ncu --query-metrics` lists
what the installed GPU has. In a section-set export a reason the GPU lacks is absent, not
zero; in the `:stalls` / `:limiter` presets, which name every reason here, ncu may refuse the
collection instead on an architecture other than those two: pass a `metrics` list there.
"""
const NVIDIA_STALL_REASONS = (
    "long_scoreboard" => "waiting on an L1TEX result (global, local, texture or surface memory): memory latency",
    "lg_throttle" => "the local/global memory instruction queue of the LSU is full: too many memory instructions in flight",
    "membar" => "waiting at a memory fence, including the one a sequentially consistent atomic carries",
    "barrier" => "waiting at a block barrier (`@synchronize`) for the other warps of the block",
    "short_scoreboard" => "waiting on an MIO result: shared memory or a special-function (MUFU) instruction",
    "mio_throttle" => "the MIO instruction queue is full: shared memory, special math or dynamic branches",
    "math_pipe_throttle" => "the math pipe the next instruction needs is busy: the warp is compute-bound",
    "wait" => "a fixed-latency dependency between instructions",
    "tex_throttle" => "the texture unit's queue is full",
    "drain" => "waiting for memory stores to drain at the end of the warp",
    "branch_resolving" => "waiting for a branch target to be computed",
    "dispatch_stall" => "the dispatcher could not issue the selected instruction",
    "no_instruction" => "no instruction fetched: an instruction-cache miss or a branch to cold code",
    "sleeping" => "the warp is sleeping (`nanosleep`) or yielded",
    "misc" => "a stall ncu does not attribute to another reason",
    "not_selected" => "ready, but another warp issued: enough parallelism, not a stall to fix",
    "selected" => "the cycle the warp issued in (1 by construction)",
)
_stall_metric(r) = "smsp__average_warps_issue_stalled_" * r * "_per_issue_active.ratio"
const _NCU_STALLS = [_stall_metric(first(r)) for r in NVIDIA_STALL_REASONS]
# Speed of light and occupancy: the inputs of `hw_counter_limiter`.
const _NCU_SOL = ["sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
    "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", "sm__cycles_elapsed.avg.per_second",
    "sm__warps_active.avg.pct_of_peak_sustained_active", "sm__maximum_warps_per_active_cycle_pct"]

# Memory traffic per instruction. The first group are source-level metrics: one value per
# instruction address, read from the source page with `hw_counter_instructions` (the raw page
# carries their sums over the kernel). The second are the kernel-level counters those sums
# are held against. The local and global ones are the hardware counters: ncu derives
# `sass__inst_executed_local_loads` and its siblings from them. Asked for by their derived
# names alone (ncu 2026.1.0, sm_90), they were missing from the report without a message; no
# capture of that run is kept.
const _NCU_INSTRUCTION = ["inst_executed", "thread_inst_executed_true", "memory_type", "memory_access_type",
    "memory_access_size_type", "memory_l2_theoretical_sectors_global", "memory_l2_theoretical_sectors_global_ideal",
    "memory_l2_theoretical_sectors_local", "smsp__pcsamp_sample_count"]
const _NCU_TRAFFIC_TOTALS = ["smsp__inst_executed.sum", "sass__inst_executed_register_spilling",
    "smsp__sass_inst_executed_op_local_ld.sum", "smsp__sass_inst_executed_op_local_st.sum",
    "smsp__sass_inst_executed_op_global_ld.sum", "smsp__sass_inst_executed_op_global_st.sum"]

# What the caches did with a kernel's memory traffic (`cache_traffic`): the L1 hits of the loads per address space,
# the 32 B sectors the L2 received from L1 per operation, and the bytes DRAM read and wrote. The L1 counters of the
# other operations, every L2 hit or miss counter, the L2 counters of all sources and the ratios are left out: what
# each of them counts was checked against kernels with known answers and is not what its name suggests (the
# memory-traffic page of the docs says how).
const _NCU_CACHES = ["l1tex__t_sectors_pipe_lsu_mem_global_op_ld_lookup_hit.sum", "l1tex__t_sectors_pipe_lsu_mem_local_op_ld_lookup_hit.sum",
    "lts__t_sectors_srcunit_tex_op_read.sum", "lts__t_sectors_srcunit_tex_op_write.sum",
    "lts__t_sectors_srcunit_tex_op_atom.sum", "lts__t_sectors_srcunit_tex_op_red.sum",
    "dram__bytes_read.sum", "dram__bytes_write.sum"]

# Metrics some chips name differently: the preset's name, and the names that stand for it elsewhere. Nsight Compute
# leaves a metric the chip does not have out of the export without a message (2025.4.1 and 2026.3.1 on sm_120), so
# the command asks for every spelling and the readers take the one that is there. From `ncu --query-metrics --chip`
# (2026.3.1): tu102, ga100, ga102, ad102, gh100, gb100, gb102, gb110 and gb112 have dram__bytes_read / _write; gb202
# to gb207 (RTX 50 series, RTX PRO Blackwell) and gr100 have dram__bytes_op_read / _op_write.
const _NCU_SPELLINGS = Dict(
    "dram__bytes_read.sum" => ["dram__bytes_op_read.sum"],
    "dram__bytes_write.sum" => ["dram__bytes_op_write.sum"])
_metric_spellings(::NsightCompute) = _NCU_SPELLINGS
# The preset metrics that are not columns of the raw page: the per-instruction metrics of `:traffic` are on the
# report's source page (`hw_counter_instructions`).
_report_only_metrics(::NsightCompute) = _NCU_INSTRUCTION

const _NCU_COUNTERS = Dict(
    :issue => ["gpu__time_duration.sum", "smsp__inst_executed.sum", "smsp__thread_inst_executed.sum"],
    :occupancy => ["gpu__time_duration.sum", "sm__warps_active.avg.pct_of_peak_sustained_active"],
    :memory => ["gpu__time_duration.sum", "dram__bytes.sum"],
    :fp64 => ["gpu__time_duration.sum", "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum",
        "smsp__sass_thread_inst_executed_op_dadd_pred_on.sum", "smsp__sass_thread_inst_executed_op_dmul_pred_on.sum",
        "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active"],
    :fp32 => ["gpu__time_duration.sum", "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
        "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum", "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
        "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"],
    :l2 => ["gpu__time_duration.sum", "lts__t_sector_hit_rate.pct"],
    :dram => ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum"],
    :stalls => ["gpu__time_duration.sum"; _NCU_STALLS],
    :limiter => ["gpu__time_duration.sum"; _NCU_SOL; _NCU_STALLS],
    :traffic => ["gpu__time_duration.sum"; _NCU_TRAFFIC_TOTALS; _NCU_INSTRUCTION],
    :caches => ["gpu__time_duration.sum"; _NCU_CACHES],
)
# Replay passes of each preset where they were counted on sm_120: bounded FMA probe with ncu
# 2025.4.1, for :stalls the GPU suite's window probe and for :fp32 test/gpu/fp32_probe.jl, both with ncu 2026.3.1. :limiter is the same on sm_80: on sm_120 it
# was only counted (15) before it collected the SM clock.
const _NCU_PASSES = Dict(:issue => 1, :occupancy => 1, :memory => 1, :fp64 => 3, :fp32 => 3, :l2 => 3, :stalls => 7, :limiter => 11,
    :traffic => 5,   # on sm_90 with ncu 2026.1.0 and on sm_80 with 2026.3.1
    :caches => 1,   # alone, on sm_90 with ncu 2026.1.0: see _NCU_VALIDATED for the others and for (:traffic, :caches)
    :dram => 1)     # alone, on sm_120 with ncu 2026.3.1

const _NCU_VALIDATED = Dict(
    :dram => ["sm_120 / ncu 2026.3.1 / RTX 5090, the GPU suite's cache probe, 1 pass (3 with :fp32); the " *
        "dram__bytes_op_* spelling of the part read under the preset's names"],
    :fp32 => ["sm_120 / ncu 2026.3.1 / RTX 5090, Float32 kernels with known counts (test/gpu/fp32_probe.jl), 3 passes",
        "sm_90 / ncu 2026.3.1 / H100 PCIe, the same kernels in the GPU suite, 3 passes",
        "sm_80 / ncu 2026.3.1 / A100 PCIe, the same kernels: FFMA / FADD / FMUL exact"],
    :caches => ["sm_90 / ncu 2026.1.0 / H100 NVL, kernels with known answers, 1 pass alone, 5 with :traffic",
        "sm_80 / ncu 2026.3.1 / A100 PCIe, the same kernels, 3 passes alone, 6 with :traffic",
        "sm_90 / ncu 2026.3.1 / H100 PCIe, the same kernels, 1 pass alone, 5 with :traffic"],
    :traffic => ["sm_90 / ncu 2026.1.0 / calibration kernels with known counts (test/gpu/traffic_probe.jl), 5 passes",
        "sm_80 / ncu 2026.3.1 / the same kernels, 5 passes"],
    :stalls => ["sm_120 / ncu 2026.3.1 / window probe, 7 passes", "sm_80 / ncu 2026.3.1 / window probe, 6 passes"],
    :limiter => ["sm_80 / ncu 2026.3.1 / window probe, 11 passes",
        "sm_120 / ncu 2026.3.1 / window probe, 15 passes, without sm__cycles_elapsed.avg.per_second"],
)

# What each NVIDIA preset answers, and how its denominators differ from the AMD twin.
const _NCU_PRESET_NOTES = Dict{Symbol, String}(
    :issue => "Warp instructions (smsp__inst_executed.sum) and THREAD instructions " *
        "(smsp__thread_inst_executed.sum: every lane, predicated-off included; " *
        "smsp__thread_inst_executed_pred_on.sum is the predicated-on count) with the launch duration. " *
        "Thread instructions / slots (nvidia_insts_per_slot) is the per-slot dynamic count comparable " *
        "to AMD's wave count × wave_size; thread / (32 × warp) below 1 means partially populated or " *
        "divergent warps. Instruction counts are exact under replay; the duration is ncu's serialized, " *
        "cache-controlled replay, not a benchmark. One pass on sm_120.",
    :occupancy => "sm__warps_active.avg.pct_of_peak_sustained_active: achieved warps per SM as a " *
        "fraction of the SM maximum, averaged over ACTIVE cycles only (nvidia_active_occupancy). Idle " *
        "tails do not dilute it, so it is not the AMD elapsed-window estimate; hold it against " *
        "kernel_resources' theoretical occupancy, not against amd_elapsed_occupancy. One pass on sm_120.",
    :memory => "dram__bytes.sum: DRAM traffic of the launch; / duration is the achieved bandwidth. " *
        "There is no L1-pipe busy analogue in this preset — the nearest ncu metrics are the " *
        "l1tex__* family, passed as a custom `metrics` list. One pass on sm_120.",
    :fp32 => "Predicated-on FFMA / FADD / FMUL thread instructions: per-THREAD counts, so / slots directly (no " *
        "wave factor); fp32_flop_per_slot = 2·FMA + ADD + MUL. Plus the FMA pipe's active-cycle fraction of its " *
        "sustained peak (sm__pipe_fma_cycles_active…pct_of_peak_sustained_active → nvidia_fma_pipe_peak_fraction); " *
        "the FMA pipe (fmaheavy + fmalite) also runs FP32 compares, conversions and integer multiply-adds, so the " *
        "fraction is an upper bound on FP32 arithmetic. Exact on known-count Float32 kernels: 64 FFMA, 66 FADD and " *
        "64 FMUL per thread, and 128 FFMA from two independent chains. On sm_120 the FFMA count also includes FHFMA " *
        "(ncu's description); half-precision HFMA2 / HADD2 and tensor-core work are not counted. No paired FP32 " *
        "instruction was seen: two independent chains compiled to plain FFMAs on sm_80, sm_90 and sm_120, and when " *
        "cross-compiled for sm_100 and sm_103.",
    :fp64 => "Predicated-on DFMA / DADD / DMUL thread instructions: per-THREAD counts, so / slots " *
        "directly (no wave factor); fp64_flop_per_slot = 2·FMA + ADD + MUL. Plus the FP64 pipe's " *
        "active-cycle fraction of its sustained peak (sm__pipe_fp64_cycles_active…pct_of_peak_sustained_active " *
        "→ nvidia_fp64_pipe_peak_fraction), the question 'is the FP64 pipe the wall': a kernel at 88 % " *
        "pipe fraction gained only 7–9 % from removing integer work. Three to four replay passes on sm_120.",
    :dram => "DRAM bytes read and written during the launch (dram__bytes_read.sum, dram__bytes_write.sum; " *
        "dram__bytes_op_read / _op_write on the parts that spell them so, requested too) → dram_read_bytes, " *
        "dram_write_bytes, the names the AMD :dram_read and :dram_write presets give. What DRAM did while the launch ran: on a GPU that " *
        "runs other work at the same time, not only this launch's traffic. The same two metrics as in :caches, " *
        "which also has the L1 and L2 side.",
    :l2 => "lts__t_sector_hit_rate.pct (nvidia_l2_sector_hit_rate), which ncu --query-metrics describes as the " *
        "\"proportion of L2 sector lookups that hit\": its lookups are all of L2's, of every source and operation. " *
        "Measured, not NVIDIA's definition: write lookups were reported as hits, so it is not a read hit rate. A kernel " *
        "streaming 128 MiB of Float64 through, its 4,194,304 read sectors from L1 all L2 misses, gave 50.67 % on an H100 " *
        "NVL (Nsight Compute 2026.1.0: 6,496,926 hits in 12,822,436 lookups; reads 868 hits in 6,290,873, writes 6,303,516 " *
        "in 6,294,740) and 62.06 % on an A100 PCIe (2026.3.1: 10,231,058 in 16,484,449; reads 1,049 in 6,296,956, writes " *
        "6,298,131 in 6,288,349; the other 3,899,144 lookups, with 3,931,878 hits, are none of read, write, atomic or " *
        "reduction and are not explained). It also exceeded 100 % (100.5 % and 121.3 % for 4 and 8 MiB fills on the A100), " *
        "which is not explained; the Profiling Guide (Range and Precision) says \"A metric such as hit rate (hits / " *
        "queries) can have significant error if hits and queries are collected on different passes and the kernel does " *
        "not saturate the GPU to reach a steady state (generally > 20 µs)\". The runs are in the docs (Reading the " *
        "counters, item 9). Use it to compare launches of one kernel, not as the share of reads served by L2; what L2 " *
        "received from L1 and what DRAM moved per direction is the :caches preset, read with cache_traffic. " *
        "Sectors are not AMD's TCC requests, so the two hit rates have different denominators and are " *
        "not directly comparable. Three replay passes on sm_120.",
    :stalls => "Why warps do not issue: smsp__average_warps_issue_stalled_<reason>_per_issue_active.ratio for " *
        "every reason of NVIDIA_STALL_REASONS (→ nvidia_stall_<reason>), the average number of warps stalled " *
        "for that reason per issued instruction, i.e. cycles per issued instruction. Read the largest one " *
        "after `selected` (1 by construction) and `not_selected` (a ready warp that lost the pick): " *
        "long_scoreboard is memory latency (a strided or dependent load), lg_throttle a full LSU queue " *
        "(many narrow loads; vectorize or coalesce), membar a fence (an atomic with sequentially consistent " *
        "ordering where a relaxed one suffices), barrier a block barrier, math_pipe_throttle a busy math pipe. " *
        "The ratios are per issued instruction, so they compare kernels with different instruction counts; " *
        "a large ratio in a kernel that runs for microseconds still costs nothing. A stall reason says what " *
        "warps waited on, not that the wait limits the kernel: hold it against the throughputs (:limiter).",
    :traffic => "Memory traffic per instruction: for every instruction address the executed count per WARP " *
        "(inst_executed, whatever the predicate) and per predicated-on thread (thread_inst_executed_true), the " *
        "address space a memory access had when it ran (memory_type: a generic LD/ST is resolved to where it " *
        "went), its direction and width, the sectors its global accesses addressed against the ideal number " *
        "(memory_l2_theoretical_sectors_global and _ideal: 4 per full warp for a unit-stride Float32 load, 32 " *
        "for a gather), the local sectors, and the periodic program-counter samples taken at it " *
        "(smsp__pcsamp_sample_count, in any state of the warp; no stall reason comes with it, and the counts " *
        "differ from run to run). The sector metrics are the tool's theoretical counts: what the " *
        "accesses address, not what reached L2 or DRAM. All of these are in the report file, not in the raw CSV, " *
        "which has their kernel sums only: export them with hw_counter_source_command and read them with " *
        "hw_counter_instructions. The kernel-level counters next to them are what the per-instruction sums are " *
        "held against: sass__inst_executed_register_spilling (executed spill stores and refills, local and " *
        "shared memory together; it does not count the call ABI or untagged stack slots; a metric of Nsight " *
        "Compute 2025.1 and newer) and smsp__sass_inst_executed_op_local_ld / _local_st / _global_ld / " *
        "_global_st (loads and stores by the address space at run time: LDL plus the generic LD that went to " *
        "local memory, without an instruction whose predicate was false in every thread). The counts come from " *
        "replayed passes of each launch (five on sm_90 and sm_80), so they agree with each other when the " *
        "launch does the same work in every pass (kernels with atomics on shared data differed by up to 1 in " *
        "100,000 executed instructions between passes). The spill counter counts a tagged instruction at every " *
        "execution, whatever its predicate. The duration is the profiler's measurement under its own " *
        "conditions, not a benchmark.",
    :caches => "What the caches did with the memory traffic, per kernel, read with cache_traffic: the sectors of " *
        "global and of local LSU loads that hit in L1 (l1tex__t_sectors_pipe_lsu_mem_{global,local}_op_ld_lookup_hit), the " *
        "32 B sectors the L2 received from the L1TEX unit for reads, writes, atomics and reductions " *
        "(lts__t_sectors_srcunit_tex_op_{read,write,atom,red}) and the bytes DRAM read and wrote while the launch ran " *
        "(dram__bytes_read / _write; their sum equalled the :memory preset's dram__bytes in the launches compared; " *
        "the RTX 50 series and other gb20x chips name them dram__bytes_op_read / _op_write, which the command also asks " *
        "for and cache_traffic reads in their place). " *
        "Collect it together with :traffic, set = (:traffic, :caches): the per-instruction page gives the sectors each " *
        "class requested, and cache_traffic holds the two pages against a model of one flow; a value outside it is " *
        "inconsistent with the model and does not tell why. Left out because, on kernels with known answers, they did " *
        "not count what the view needs: L2 hits and misses (on the A100 the misses grew with the L2 fetch granularity " *
        "limit and exceeded the lookups; write lookups were reported as hits), the L2 counters of all sources (they " *
        "include the fabric between the two L2 partitions) and L1 store and atomic hits (every store sector reached L2 " *
        "whatever its L1 hit). DRAM reads exceeded the sectors L2 was asked for in spaced reads, and DRAM writes are not " *
        "the launch's own stores. Under kernel replay with cache_control = :none and several passes, the passes can have " *
        "started from different cache states (one pass saves and restores nothing); collect with :all (the kernel " *
        "alone, from empty caches) or with replay_mode = :application and :none (the kernel inside its step). One replay " *
        "pass alone and five with :traffic (as many as :traffic alone) on sm_90 with ncu 2026.1.0 and 2026.3.1, three " *
        "and six on sm_80 with 2026.3.1.",
    :limiter => "What limits the kernel: speed of light (sm__throughput, gpu__compute_memory_throughput and " *
        "gpu__dram_throughput as fractions of their sustained peak over the elapsed cycles → " *
        "nvidia_sm_throughput, nvidia_memory_throughput, nvidia_dram_throughput), achieved and theoretical " *
        "occupancy (nvidia_active_occupancy, nvidia_theoretical_occupancy) and the :stalls metrics; " *
        "hw_counter_limiter turns them into a label. Memory throughput is the busiest of the memory units " *
        "(L1, L2, DRAM), so it can be high with DRAM idle. Each ratio is to the peak at its own unit's clock: " *
        "a lower SM clock (clock_control = :base, ncu's own default) raises the SM throughput against the " *
        "DRAM throughput and can change the label. nvidia_elapsed_clock_GHz says which clock the collection ran at; " *
        "nvidia_max_clock_GHz is the device attribute max_gpu_frequency, the rated boost clock and not a ceiling: an " *
        "RTX 5090 ran at 2.8 to 3.0 GHz under ncu 2026.3.1 (clock_control = :none, this package's default) against an attribute of 2.66 GHz (NVML's maximum SM clock 3.21).",
)

"""
    COUNTER_SETS

Intent-based presets: `COUNTER_SETS[:amd][:issue]` / `COUNTER_SETS[:nvidia][:issue]`,
plus `:occupancy`, `:memory`, `:fp64`, `:fp32` and `:l2` for both vendors, DRAM bytes as `:dram` on NVIDIA and
`:dram_read` / `:dram_write` on AMD (the same derived keys; AMD needs five L2 counters for both, one more than
a pass collects), and on NVIDIA `:stalls`
(warp stall reasons, see [`NVIDIA_STALL_REASONS`](@ref)), `:limiter` (speed of light,
occupancy and stalls: the inputs of [`hw_counter_limiter`](@ref)), `:traffic` (memory
traffic per instruction, read with [`hw_counter_instructions`](@ref) and joined onto a listing
by [`memory_traffic`](@ref)) and `:caches` (what L1, L2 and DRAM did with that traffic, per
kernel, collected together with `:traffic` as `set = (:traffic, :caches)`). AMD has no per-reason stall
counters; its `:occupancy` preset splits wave time into issuing, waiting on the arbiter and
waiting on data. Each value is a [`CounterSet`](@ref) whose
`notes` say what the preset answers, how its raw values must be read (which counters are
per-wave, per-thread, event counts or quad-cycles) and the trap specific to it — read them
before interpreting a collection. AMD sets are validated on gfx942 with rocprofv3 1.1.0,
ROCm 7.2.4 (`:fp32` and `:dram_write` with rocprofv3 1.4.1), and each fits one pass there, except `:dram_read`, which has
not been run (its pass count is `missing`); the L2 set is at the TCC block's four-counter
capacity, and exceeding a block's capacity aborts rocprofv3 and hangs the workload (hence
`timeout -k` in [`hw_counter_command`](@ref)). NVIDIA presets were collected on sm_120 with ncu
2025.4.1, `:stalls`, `:limiter` and `:fp32` with 2026.3.1 on sm_80 and sm_120 (see `validated_on`, whose first
entry `passes` belongs to); pass counts apply to small probes only, not to arbitrary
workloads or other GPUs. Raw custom `metrics` remain available. Unsupported metrics are
errors from the collector, never silently replaced with different measurements.
"""
const COUNTER_SETS = Dict(
    :amd => Dict(k => CounterSet(copy(_AMD_COUNTERS[v]), get(_AMD_VALIDATED, k, ["gfx942 / rocprofv3 1.1.0 / ROCm 7.2.4"]), k === :dram_read ? missing : 1,
        _AMD_PRESET_NOTES[k]) for (k, v) in
        (:issue => :sq_issue, :occupancy => :sq_waves, :memory => :l1_pipe, :fp64 => :fp64, :fp32 => :fp32, :l2 => :l2,
            :dram_read => :dram_read, :dram_write => :dram_write)),
    :nvidia => Dict(k => CounterSet(copy(v), get(_NCU_VALIDATED, k, ["sm_120 / ncu 2025.4.1 / bounded FMA probe"]), get(_NCU_PASSES, k, missing),
        _NCU_PRESET_NOTES[k]) for (k, v) in _NCU_COUNTERS),
)

const _NCU_IDENTITY = ("ID", "Process ID", "Process Name", "Host Name", "Kernel Name", "Context",
    "Stream", "Device", "Device Name", "CC", "Block Size", "Grid Size", "Section Name")

# ncu supports long metric/value exports and raw wide exports with a separate units row.
# Retain each format's native numeric values/units, including partial and N/A metrics.
function _ncu_records(file)
    header = String[]
    records = Vector{String}[]
    for line in eachline(file)
        isempty(strip(line)) && continue
        startswith(strip(line), "==") && begin
            occursin("ERROR", line) && throw(ArgumentError("ncu reported an error; the collection is incomplete"))
            continue
        end
        f = _csv_fields(rstrip(line, '\r'))
        if "ID" in f && "Kernel Name" in f
            isempty(header) || f == header || throw(ArgumentError("inconsistent ncu CSV headers"))
            header = f
            continue
        end
        isempty(header) && continue
        length(f) == length(header) || throw(ArgumentError("malformed ncu CSV row"))
        push!(records, f)
    end
    isempty(header) && throw(ArgumentError("no ncu CSV header found"))
    return header, records
end

function _ncu_seconds(value, unit)
    ismissing(value) && return missing
    scales = Dict("nsecond" => 1e-9, "ns" => 1e-9, "usecond" => 1e-6, "us" => 1e-6,
        "µs" => 1e-6, "msecond" => 1e-3, "ms" => 1e-3, "second" => 1.0, "s" => 1.0)
    ismissing(unit) && return missing
    haskey(scales, unit) || throw(ArgumentError("unsupported ncu duration unit $unit"))
    return value * scales[unit]
end

function _ncu_dim_product(value)
    ismissing(value) && return missing
    m = match(r"^\(\s*(\d+),\s*(\d+),\s*(\d+)\s*\)$", value)
    return m === nothing ? missing : prod(parse.(Int, m.captures))
end

function _parse_ncu(file; device_overrides = Dict())
    header, records = _ncu_records(file)
    long = "Metric Name" in header
    long && foreach(c -> _csv_column(header, c, file), ("Metric Unit", "Metric Value"))
    units = Dict{String, Union{Missing, String}}()
    dispatches = HWDispatch[]
    rows = Dict{String, Union{Missing, Float64}}[]
    seen = Dict{Tuple, Int}()
    function setunit(c, u)
        u = ismissing(u) || isempty(u) ? missing : String(u)
        haskey(units, c) && !isequal(units[c], u) && throw(ArgumentError("inconsistent units for $c"))
        units[c] = u
    end
    for row in records
        getv(n) = _csv_get(header, row, n)
        if !long && ismissing(getv("ID"))
            for (j, c) in enumerate(header)
                c in _NCU_IDENTITY || setunit(c, row[j])
            end
            continue
        end
        id = _counter_int(getv("ID"))
        ismissing(id) && throw(ArgumentError("missing ncu launch ID"))
        pid = _counter_int(getv("Process ID"))
        dev = _counter_int(getv("Device"))
        ctx = _counter_int(getv("Context"))
        stream = _counter_int(getv("Stream"))
        key = (pid, dev, ctx, stream, id)
        kname = getv("Kernel Name")
        ismissing(kname) && throw(ArgumentError("missing ncu kernel name"))
        if !haskey(seen, key)
            device = _device_override(Dict{String, Any}("name" => getv("Device Name"), "architecture" => getv("CC")), dev, device_overrides)
            resources = Dict{String, Any}("grid" => getv("Grid Size"), "block" => getv("Block Size"))
            push!(dispatches, HWDispatch(id, pid, dev, ctx, stream, kname, missing, missing, resources, device, missing))
            push!(rows, Dict{String, Union{Missing, Float64}}())
            seen[key] = length(rows)
        end
        i = seen[key]
        dispatches[i].kernel == kname || throw(ArgumentError("conflicting kernel names for ncu dispatch $id"))
        for (key, col) in (("grid", "Grid Size"), ("block", "Block Size"))
            isequal(dispatches[i].resources[key], getv(col)) ||
                throw(ArgumentError("conflicting launch geometry for ncu dispatch $id"))
        end
        metrics = long ? [(String(getv("Metric Name")), getv("Metric Unit"), getv("Metric Value"))] :
            [(c, get(units, c, missing), row[j]) for (j, c) in enumerate(header) if c ∉ _NCU_IDENTITY]
        for (c, u, value) in metrics
            # `--page raw` exports everything ncu collected: every rollup of each requested metric,
            # and next to them ~170 device attributes, ~70 launch attributes, NVLink / C2C / NUMA
            # topology and the replay pass count. Those are not counters: they go to the dispatch's
            # `device` / `resources` (under their native names) and to `provenance["passes"]`, so
            # `counters` keeps only what the hardware measured.
            if c == "device__attribute_display_name"
                _set_metadata!(dispatches[i].device, "name", value, "device name", id)
                continue
            elseif any(pre -> startswith(c, pre), ("device__", "nvlink__", "c2clink__", "numa__"))
                _set_metadata!(dispatches[i].device, c, value, "device attribute", id)   # attributes and topology
                continue
            elseif startswith(c, "launch__") || c == "profiler__replayer_passes"
                _set_metadata!(dispatches[i].resources, c, value, "launch metadata", id)
                continue
            elseif startswith(c, "profiler__")
                continue
            end
            setunit(c, u)
            v = _counter_number(value)
            if haskey(rows[i], c)
                isequal(rows[i][c], v) || throw(ArgumentError("conflicting duplicate ncu metric $c for dispatch $id"))
            else
                rows[i][c] = v
            end
        end
    end
    for (i, d) in enumerate(dispatches)
        r = rows[i]
        duration = _ncu_seconds(get(r, "gpu__time_duration.sum", missing), get(units, "gpu__time_duration.sum", missing))
        !ismissing(duration) && duration < 0 && throw(ArgumentError("negative ncu duration"))
        # The common fields derive from routed launch metadata; a non-numeric cell there is `missing`, not an error.
        for (key, c) in (("registers", "launch__registers_per_thread"), ("shared_mem_bytes", "launch__shared_mem_per_block_static"))
            d.resources[key] = _numeric_or_missing(get(d.resources, c, missing))
        end
        blocks = _numeric_or_missing(get(d.resources, "launch__grid_size", _ncu_dim_product(get(d.resources, "grid", missing))))
        threads = _numeric_or_missing(get(d.resources, "launch__block_size", _ncu_dim_product(get(d.resources, "block", missing))))
        d.resources["grid_blocks"] = blocks
        d.resources["workgroup_size"] = threads
        d.resources["grid_size"] = blocks * threads  # common field: work-items, as on AMD
        dispatches[i] = HWDispatch(d.id, d.process_id, d.device_id, d.context_id, d.queue_id,
            d.kernel, d.start_s, duration, d.resources, d.device, d.slots)
    end
    return NsightCompute(), dispatches, rows, units
end

# A metadata cell: numeric where it parses as a number, the string otherwise, `missing` for the
# tools' no-value cells. Metadata repeated across a dispatch's rows must agree, as counters must.
function _metadata_value(value)
    ismissing(value) && return missing
    t = strip(String(value))
    lowercase(t) in _MISSING_CELLS && return missing
    v = tryparse(Float64, replace(t, "," => ""))
    return v === nothing ? String(value) : isinteger(v) ? Int(v) : v
end
function _set_metadata!(dict, key, value, what, id)
    v = _metadata_value(value)
    if haskey(dict, key) && !ismissing(dict[key])   # `missing` is unset (an identity column the export lacked)
        ismissing(v) || isequal(dict[key], v) || throw(ArgumentError("conflicting $what $key for ncu dispatch $id"))
    else
        dict[key] = v
    end
    return dict
end
_numeric_or_missing(x) = x isa Real ? x : missing

function _nvidia_derived(raw, d, units)
    out = Dict{String, Union{Missing, Float64}}()
    function percent(key, c)
        haskey(raw, c) || return
        u = get(units, c, missing)
        ismissing(u) || u in ("%", "percent") || throw(ArgumentError("expected percent units for $c"))
        out[key] = raw[c] / 100
    end
    # Active-cycle SM averaging and sector lookups are not the AMD elapsed-device
    # window and TCC request denominator. Keep these metrics explicitly qualified.
    percent("nvidia_active_occupancy", "sm__warps_active.avg.pct_of_peak_sustained_active")
    percent("nvidia_l2_sector_hit_rate", "lts__t_sector_hit_rate.pct")
    percent("nvidia_fp64_pipe_peak_fraction", "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active")
    percent("nvidia_fma_pipe_peak_fraction", "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active")
    for (key, name) in (("dram_read_bytes", "dram__bytes_read.sum"), ("dram_write_bytes", "dram__bytes_write.sum"))
        names = [name; get(_NCU_SPELLINGS, name, String[])]
        i = findfirst(n -> !ismissing(get(raw, n, missing)), names)   # a column of another chip's rows can be present and empty
        i === nothing && continue
        c = names[i]
        u = get(units, c, missing)
        scale = ismissing(u) ? 1.0 : get(Dict("byte" => 1.0, "Kbyte" => 1e3, "Mbyte" => 1e6, "Gbyte" => 1e9), u, missing)
        ismissing(scale) && throw(ArgumentError("unexpected unit $u for $c"))
        out[key] = raw[c] * scale
    end
    percent("nvidia_sm_throughput", "sm__throughput.avg.pct_of_peak_sustained_elapsed")
    percent("nvidia_memory_throughput", "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed")
    percent("nvidia_dram_throughput", "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed")
    percent("nvidia_theoretical_occupancy", "sm__maximum_warps_per_active_cycle_pct")
    for (r, _) in NVIDIA_STALL_REASONS   # warps per issued instruction: a ratio, its unit cell varies by version
        c = _stall_metric(r)
        haskey(raw, c) && (out["nvidia_stall_" * r] = raw[c])
    end
    if haskey(raw, "sm__cycles_elapsed.avg.per_second")
        u = get(units, "sm__cycles_elapsed.avg.per_second", missing)
        scale = get(Dict("cycle/second" => 1e-9, "cycle/nsecond" => 1.0, "hz" => 1e-9, "GHz" => 1.0), u, missing)
        out["nvidia_elapsed_clock_GHz"] = raw["sm__cycles_elapsed.avg.per_second"] * scale
        khz = _numeric_or_missing(get(d.device, "device__attribute_max_gpu_frequency_khz", missing))
        ismissing(khz) || khz <= 0 || (out["nvidia_max_clock_GHz"] = khz * 1e-6)
    end
    if !ismissing(d.slots)
        function instructions(c)
            u = get(units, c, missing)
            # Imported CSV can use scaled units even though our collector requests base units.
            scale = get(Dict("inst" => 1.0, "Kinst" => 1e3, "Minst" => 1e6, "Ginst" => 1e9), u, missing)
            return raw[c] * scale
        end
        for (prec, p) in (("fp64", "d"), ("fp32", "f"))
            for op in ("fma", "add", "mul")
                c = "smsp__sass_thread_inst_executed_op_" * p * op * "_pred_on.sum"
                haskey(raw, c) && (out["insts_per_slot_" * prec * "_" * op] = _safe_ratio(instructions(c), d.slots))
            end
            ks = ["insts_per_slot_" * prec * "_" * op for op in ("fma", "add", "mul")]
            all(k -> haskey(out, k), ks) && (out[prec * "_flop_per_slot"] = 2out[ks[1]] + out[ks[2]] + out[ks[3]])
        end
        haskey(raw, "smsp__thread_inst_executed.sum") &&
            (out["nvidia_insts_per_slot"] = _safe_ratio(instructions("smsp__thread_inst_executed.sum"), d.slots))
    end
    return out
end
