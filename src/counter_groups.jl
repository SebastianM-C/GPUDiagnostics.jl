# Per-kernel tables over a multi-kernel collection, and a limiter label from speed-of-light
# counters. A window over a whole step profiles ~100 launches of a few dozen kernels; the
# question is which kernels hold the time and what limits each of them. Both functions only
# reduce what the collection holds: nothing is measured, and the label is a rule of thumb whose
# thresholds are keywords and whose inputs come back next to it.

"""    kernel_name_stem(name) -> String

The kernel's name without its parameter list, the `gpu_` prefix KernelAbstractions adds, and
one trailing underscore (a Julia `!` becomes `_`): `"gpu_resort_rank_kernel_(CompilerMetadata<…>, …)"`
→ `"resort_rank_kernel"`. It merges the launches of one Julia kernel compiled for different
argument types; [`kernel_group`](@ref), the default grouping of [`hw_counter_by_kernel`](@ref),
builds on it. `kernel_name_stem(name, signature)` ignores the signature, so that it can be
passed as the `group` of [`kernel_times_by_kernel`](@ref). Kernels that are told
apart by their argument types alone (a `foreachindex` loop, a broadcast) therefore share one
group, and so do `foo` and `foo!`: pass `group = identity` (or your own function) to keep them
separate. C++ template arguments stay in the name; a parenthesis in a C++ return type
(`decltype(f()) foo(int)`) is taken for the parameter list."""
function kernel_name_stem(name::AbstractString)
    s = chopsuffix(chopprefix(strip(_without_parameters(name)), "gpu_"), "_")
    return isempty(s) ? String(name) : String(s)
end
kernel_name_stem(name::AbstractString, signature::AbstractString) = kernel_name_stem(name)

"""    KA_ENZYME_KERNELS

The kernels KernelAbstractions' Enzyme extension compiles to differentiate a kernel, by the stem
of their name, with the tag [`kernel_group`](@ref) gives them: `"aug_fwd" => "aug"` (the
augmented forward pass, which records the tape), `"fwd" => "fwd"` (forward mode) and
`"rev" => "rev"` (the reverse pass). Each takes the kernel it differentiates as its second
argument."""
const KA_ENZYME_KERNELS = ("aug_fwd" => "aug", "fwd" => "fwd", "rev" => "rev")

"""    kernel_group(name, signature = ""; wrappers = KA_ENZYME_KERNELS) -> String

The group of a kernel for [`hw_counter_by_kernel`](@ref) and [`kernel_times_by_kernel`](@ref):
[`kernel_name_stem`](@ref) without a leading `#` or a trailing `!`, so that the Julia name of a
kernel (`#gpu_push_kernel!`, as [`kernel_times`](@ref) rows have it) and the profiler's
(`gpu_push_kernel_(…)`) give one group, except for the
kernels that differentiate another kernel. Those
are named after the kernel they differentiate, with a tag: `"push_kernel [rev]"` for the
reverse pass of `push_kernel!`, where the stem is `"rev"` for every kernel's reverse pass.

`wrappers` lists the stems of such kernels and their tags, as pairs (the default is
[`KA_ENZYME_KERNELS`](@ref)); a wrapper takes the differentiated kernel as its second
argument. The kernel is read from `signature` when it is given (the argument-type tuple of a
[`CompiledKernel`](@ref) or a [`kernel_times`](@ref) row, `Tuple{…, typeof(Mod.gpu_push_kernel!), …}`),
else from the second parameter of `name` (Nsight Compute's demangled name,
`rev(CompilerMetadata<…>, gpu_push_kernel_, …)`), and reduced to its stem, so both spellings
give one group. A kernel whose second argument is not a function (a `typeof(…)` in the
signature, a bare name in the profiler's) is not a wrapper, whatever its name: it gets its stem,
as does a wrapper whose name and signature hold no second argument. An Enzyme rule of
your own that names its kernels otherwise is covered by adding them:
`group = (n, s = "") -> kernel_group(n, s; wrappers = (KA_ENZYME_KERNELS..., "rev_active" => "rev"))`
(the second argument is the signature, which [`kernel_times_by_kernel`](@ref) passes).
"""
function kernel_group(name::AbstractString, signature::AbstractString = ""; wrappers = KA_ENZYME_KERNELS)
    stem = _julia_stem(name)
    for (w, tag) in wrappers
        w == stem || continue
        f = isempty(signature) ? _second_parameter(name, '(', ')') : _second_parameter(signature, '{', '}')
        f === nothing && return stem
        f = strip(f)
        if isempty(signature)
            # the profiler prints a function argument as its bare name, `gpu_push_kernel_`; anything else (an array, a
            # template) is an ordinary kernel that happens to be called `rev` or `fwd`
            occursin(r"^[A-Za-z_][A-Za-z0-9_]*$", f) || return stem
        else
            m = match(r"^typeof\((.+)\)$", f)          # `typeof(Mod.gpu_push_kernel!)`: a function, else not a wrapper
            m === nothing && return stem
            f = last(split(m.captures[1], '.'))
        end
        f = _julia_stem(replace(f, r"^var\"(.*)\"$" => s"\1"))
        return isempty(f) ? stem : string(f, " [", tag, "]")
    end
    return stem
end

# A stem that is one spelling for the Julia name of a kernel (`#gpu_push_kernel!`, as KernelAbstractions' kernels
# are recorded, or `var"#gpu_push_kernel!"`) and the profiler's (`gpu_push_kernel_(…)`).
_julia_stem(name) = String(chopsuffix(kernel_name_stem(lstrip(strip(name), '#')), "!"))

# The second of the comma-separated parameters inside the first `open … close` of `s`, at the
# outermost level of every bracket kind; `nothing` when there is no such parameter. A C++
# `operator<` in a parameter would unbalance the count; kernel arguments do not have one.
function _second_parameter(s::AbstractString, open::Char, close::Char)
    i = findfirst(==(open), s)
    i === nothing && return nothing
    depth, k, start = 0, 0, nextind(s, i)
    for j in start:lastindex(s)
        isvalid(s, j) || continue
        c = s[j]
        if depth == 0 && (c == ',' || c == close)
            k += 1
            k == 2 && return SubString(s, start, prevind(s, j))
            c == close && return nothing
            start = nextind(s, j)
        elseif c in "<({["
            depth += 1
        elseif c in ">)}]"
            depth -= 1
        end
    end
    return nothing
end

# The name up to its parameter list: the first `(` outside template arguments that is not part of
# the name itself (an anonymous namespace, a C++ operator).
const _NAME_TOKENS = ("(anonymous namespace)", "operator()", "operator<<", "operator<")   # a `>` outside template arguments is skipped anyway
function _without_parameters(name::AbstractString)
    depth = parens = 0   # open template brackets, and parentheses inside them, where `<` and `>` compare
    i = firstindex(name)
    previous = ' '
    while i <= lastindex(name)
        c = name[i]
        if c == '(' || (c == 'o' && !(isletter(previous) || isdigit(previous) || previous == '_'))
            rest = SubString(name, i)
            k = findfirst(t -> startswith(rest, t), _NAME_TOKENS)
            if k !== nothing
                i += ncodeunits(_NAME_TOKENS[k])
                previous = ' '
                continue
            end
        end
        if depth == 0
            c == '(' && return SubString(name, firstindex(name), prevind(name, i))
            c == '<' && (depth = 1)
        elseif c == '(' || c == ')'
            parens = max(0, parens + (c == '(' ? 1 : -1))
        elseif parens == 0 && (c == '<' || c == '>')
            depth += c == '<' ? 1 : -1
        end
        previous = c
        i = nextind(name, i)
    end
    return SubString(name)
end

# Stall reasons that are not stalls: the issuing cycle and a ready warp that lost the pick.
const _NOT_STALLS = ("selected", "not_selected")

# Means of every derived column over the dispatches of `hcs`. A per-slot column is weighted by the
# dispatch's slots, so the group's value is its total over its total slots (launches of different
# sizes, or :threads); every other column by the profiled duration when every dispatch has one, else
# 1 (and `time_s` is missing).
_per_slot_column(k) = occursin("_per_slot", k)
function _group_means(hcs)
    durations = [d.duration_s for h in hcs for d in h.dispatches]
    timed = !isempty(durations) && all(!ismissing, durations)
    sums = Dict{String, Float64}()
    weights = Dict{String, Float64}()
    for h in hcs
        for (k, col) in hw_counter_derived(h), (i, v) in enumerate(col)
            ismissing(v) && continue
            w = _per_slot_column(k) ? h.dispatches[i].slots : timed ? h.dispatches[i].duration_s : 1.0
            ismissing(w) && continue
            sums[k] = get(sums, k, 0.0) + w * v
            weights[k] = get(weights, k, 0.0) + w
        end
    end
    means = Dict{String, Float64}(k => sums[k] / weights[k] for k in keys(sums) if weights[k] > 0)
    return means, timed ? sum(Float64, durations) : missing
end

function _top_stalls(means::AbstractDict, n::Integer)
    stalls = Pair{String, Float64}[]
    for (r, _) in NVIDIA_STALL_REASONS
        r in _NOT_STALLS && continue
        v = get(means, "nvidia_stall_" * r, missing)
        ismissing(v) || v <= 0 || push!(stalls, r => v)
    end
    sort!(stalls; by = last, rev = true)
    return stalls[1:min(n, length(stalls))]
end

_pct(x) = string(round(Int, 100x), "%")

function _limiter(means::AbstractDict; bound::Real = 0.6, low::Real = 0.4, occupancy_low::Real = 0.25)
    0 < low <= bound <= 1 || throw(ArgumentError("thresholds must satisfy 0 < low ≤ bound ≤ 1"))
    sm = get(means, "nvidia_sm_throughput", missing)
    mem = get(means, "nvidia_memory_throughput", missing)
    stalls = _top_stalls(means, 1)
    top = isempty(stalls) ? missing : first(first(stalls))
    stall_text = ismissing(top) ? "" : string(", top stall ", top, " ", round(last(first(stalls)); digits = 1), " cycles/issue")
    (ismissing(sm) || ismissing(mem)) && return (limiter = missing, dominant = missing, fraction = missing, top_stall = top,
        reason = "no finite speed-of-light counters: collect the :limiter preset or an ncu section set (NVIDIA only)")
    clock = get(means, "nvidia_elapsed_clock_GHz", missing)
    max_clock = get(means, "nvidia_max_clock_GHz", missing)
    sol = string("SM ", _pct(sm), ", memory ", _pct(mem), " of peak", ismissing(clock) ? "" :
        string(" at ", round(clock; digits = 2), " GHz", ismissing(max_clock) ? "" : string(" (rated ", round(max_clock; digits = 2), ")")))
    dominant, fraction = sm >= mem ? (:compute, sm) : (:memory, mem)
    result(limiter, text) = (; limiter, dominant, fraction, top_stall = top, reason = sol * text * stall_text)
    if fraction >= bound
        return result(dominant === :compute ? :compute_bound : :memory_bound, "")
    elseif fraction < low
        occ = get(means, "nvidia_active_occupancy", missing)
        theo = get(means, "nvidia_theoretical_occupancy", missing)
        if !ismissing(occ) && occ < occupancy_low
            return result(:occupancy_limited, string(", achieved occupancy ", _pct(occ),
                ismissing(theo) ? "" : string(" of a theoretical ", _pct(theo))))
        end
        return result(:latency_bound, ismissing(occ) ? ", achieved occupancy unknown" : "")
    end
    return result(:mixed, " (between the thresholds)")
end

"""
    hw_counter_limiter(hc::HWCounters; bound = 0.6, low = 0.4, occupancy_low = 0.25)
    hw_counter_limiter(row; kwargs...)    # a row of hw_counter_by_kernel

A rule-of-thumb label for what limits a kernel, from NVIDIA speed-of-light counters (the
`:limiter` preset or an ncu section set), as `(limiter, dominant, fraction, top_stall, reason)`. With `sm` and
`mem` the SM and memory throughputs as fractions of their peak (time-weighted over the
dispatches), `limiter` is

- `:compute_bound` / `:memory_bound` when the larger of the two is at least `bound`;
- `:occupancy_limited` when both are below `low` and the achieved occupancy is below
  `occupancy_low`: too few warps to hide latency (theoretical occupancy capped by registers or
  shared memory, or a launch too small for the GPU);
- `:latency_bound` when both are below `low` otherwise: warps wait (`top_stall` says on what,
  `long_scoreboard` being memory latency);
- `:mixed` in between, and `missing` when the throughputs were not collected (AMD has no rules
  yet).

`dominant` (`:compute` or `:memory`) is the larger of the two throughputs and `fraction` its
value: the label has hard edges, so a kernel at 59 % and one at 62 % differ in `limiter`
although their `fraction`s are close; compare those. `:mixed` only says that the larger throughput is
between `low` and `bound`. The kernel may be balanced (compute 54 %, memory 59 %) or lean on one
side without reaching its peak (compute 13 %, memory 50 %); compare the two throughputs to tell.

The default thresholds are conventions, not measurements. Held against unprofiled timings on an
A100 (sm_80, SM clock locked to its 1410 MHz maximum), the labels agree at the extremes:

- a copy with 0 to 512 FMAs per element is `:memory_bound` up to 32 (1.02× the time without FMAs)
  and `:compute_bound` from 64 (1.24×). The larger throughput was never between 42 % and 84 %, so
  any `bound` in that range gives the same labels for both sweeps: 60 % itself is untested;
- a pointer chase is `:occupancy_limited` up to 1/4 of the GPU's resident blocks,
  `:latency_bound` at 1/2 and 3/4 (1.15× and 1.26× the 1/16 time) and `:mixed` at full occupancy (1.37×, 41 %
  memory throughput). The time rises smoothly, with no step at `occupancy_low` or `low`, and the
  1/4 and full-occupancy launches sit on those cutoffs (25 % occupancy, 41 % throughput).

Small launches are less clear, and none was timed unprofiled: in the GPU suite a 4 MiB copy is
`:latency_bound` on the A100 (35 to 37 % memory throughput, clock not locked) and `:mixed` on an RTX
PRO 6000 (52 %), and a small FMA kernel is at 61 to 62 % SM throughput on the A100, just above `bound`.

The label depends on the SM clock: SM throughput is relative to the SM clock and DRAM throughput
to the memory clock. At 1095 MHz (the base clock, with `clock_control = :base` or locked) the copy with 32 FMAs
became `:compute_bound` and the full-occupancy chase `:latency_bound`. Compare labels collected at the
same clock, the one the run holds; `reason` quotes it when it was collected (launches of tens of
microseconds read a few percent off, so it can exceed the maximum).

`reason` quotes the numbers the label came from. It is a starting point, not a diagnosis: read the
stall reasons and the throughputs before acting on it.
"""
hw_counter_limiter(h::HWCounters; kwargs...) = _limiter(first(_group_means([h])); kwargs...)
function hw_counter_limiter(row::NamedTuple; kwargs...)
    means = Dict{String, Float64}(String(k) => v for (k, v) in pairs(row) if v isa Real && !(v isa Bool) && isfinite(v))
    return _limiter(means; kwargs...)
end

"""
    hw_counter_by_kernel(path; group = kernel_group, top_stalls = 3, limiter = (;), kwargs...)
    hw_counter_by_kernel(hcs::AbstractVector{HWCounters}; group, top_stalls, limiter)

One row per kernel group of a multi-kernel collection (see [`hw_counter_kernels`](@ref), whose
keywords `path` takes), ordered by profiled time, as a vector of named tuples (a Tables.jl
table). `group` maps a full kernel name to its group; the default [`kernel_group`](@ref)
merges one kernel's launches across argument types, as [`kernel_name_stem`](@ref) does (the
default of 0.9), and names the reverse and augmented-forward kernels of KernelAbstractions'
Enzyme extension after the kernel they differentiate (`"push_kernel [rev]"`), where the stem
alone puts every kernel's reverse pass in one group, `"rev"`. Columns:

- `group`, `kernels` (the full names), `dispatches`;
- `time_s`, the summed profiled duration, and `share`, its fraction of the total over the
  kernels selected (AMD blit kernels and launches outside a `kernel` filter excluded);
- one column per derived column of [`hw_counter_derived`](@ref) present in any group, as the
  mean over the group's dispatches weighted by their durations (`missing` where the group
  lacks it); the per-slot columns (`fp32_flop_per_slot`, `insts_per_slot_*`, …) need `slots`
  and are weighted by them instead, so a group's value is its total over its total slots;
  `slots = :threads` makes them per work-item of each launch, and a dispatch without a recorded
  launch size is left out of them (not out of `time_s`);
- `top_stalls`, the `top_stalls` largest NVIDIA stall reasons as `reason => cycles per issued
  instruction` (`selected` and `not_selected` excluded), and `limiter`, `dominant`, `fraction`
  and `limiter_reason` from [`hw_counter_limiter`](@ref) with the `limiter` keywords. The AMD
  presets have no speed-of-light counters, so on AMD these are `missing` and `limiter_reason`
  says so.

Durations under replay (ncu) or with `clock_control = :base` are not the run's timings: the
shares are comparable within the collection, the seconds are not comparable with a timed
run. A group without a duration on every dispatch has `time_s = missing` and unweighted means,
and then every row's `share` is `missing` (the total is unknown). Stall ratios are weighted by
duration, not by issued instructions, so a group's `top_stalls` ranks where its time went.
"""
function hw_counter_by_kernel(path::AbstractString; group = kernel_group, top_stalls::Integer = 3,
        limiter = (;), kwargs...)
    return hw_counter_by_kernel(hw_counter_kernels(path; kwargs...); group, top_stalls, limiter)
end
function hw_counter_by_kernel(hcs::AbstractVector{HWCounters}; group = kernel_group,
        top_stalls::Integer = 3, limiter = (;))
    top_stalls >= 0 || throw(ArgumentError("top_stalls must be non-negative"))
    groups = Dict{String, Vector{HWCounters}}()
    order = String[]
    for h in hcs
        g = String(group(h.kernel))
        haskey(groups, g) || push!(order, g)
        push!(get!(() -> HWCounters[], groups, g), h)
    end
    reduced = [(g, _group_means(groups[g])...) for g in order]
    columns = sort!(unique(k for (_, means, _) in reduced for k in keys(means)))
    total = any(r -> ismissing(r[3]), reduced) ? missing : sum(Float64, (r[3] for r in reduced); init = 0.0)
    names = (:group, :kernels, :dispatches, :time_s, :share, Symbol.(columns)..., :top_stalls, :limiter, :dominant, :fraction, :limiter_reason)
    M = Union{Missing, Float64}
    NT = NamedTuple{names, Tuple{String, Vector{String}, Int, M, M, ntuple(_ -> M, length(columns))...,
        Vector{Pair{String, Float64}}, Union{Missing, Symbol}, Union{Missing, Symbol}, M, String}}
    rows = NT[]
    for (g, means, t) in reduced
        lim = _limiter(means; limiter...)
        share = ismissing(t) || ismissing(total) || total <= 0 ? missing : t / total
        push!(rows, NT((g, [h.kernel for h in groups[g]], sum(length, groups[g]), t, share,
            (get(means, c, missing) for c in columns)..., _top_stalls(means, top_stalls), lim.limiter, lim.dominant, lim.fraction, lim.reason)))
    end
    sort!(rows; by = r -> coalesce(r.time_s, -Inf), rev = true)
    return rows
end
