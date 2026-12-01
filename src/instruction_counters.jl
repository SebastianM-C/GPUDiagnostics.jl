# ── Counters per instruction: Nsight Compute's source page ──────────────────────────────────
#
# A kernel-level counter says how many local loads a launch executed; it does not say which
# instruction they came from. Nsight Compute also collects a set of metrics per instruction
# address (`ncu --query-metrics-collection source`): the executed count of each instruction, the
# address space a memory access had when it ran, the sectors it requested. They are in the
# `.ncu-rep` of a collection that asked for them and come out of it through the source page:
#
#     ncu --import <name>.ncu-rep --page source --print-source sass --csv --log-file <out.csv>
#
# One block per profiled launch:
#
#     "Kernel Name","gpu_k_(CompilerMetadata<…>, CuDeviceArray<Float32, (int)1, (int)1>)",
#     "Address","Source","inst_executed","memory_access_size_type","memory_type",…
#     "0x100057ea900","      LDC R1, c[0x0][0x28]","32768","-","-",…
#     "0x100057eaa10","      LDG.E.CONSTANT R5, desc[UR4][R4.64+0x4]","32768","32","Global",…
#
# The header is per block: a metric without a value in a kernel (the local sectors of a kernel
# that has no local access) has no column there.

"""
    InstructionCounters

The per-instruction counters of one kernel, read by [`hw_counter_instructions`](@ref) from
Nsight Compute's source page. Fields:

- `kernel` — the kernel's name as Nsight Compute prints it (the demangled signature, so two
  specializations of one Julia kernel are two entries);
- `launches` — the profiled launches whose counts are summed here: 1 unless the reader was
  asked to combine launches;
- `offsets` — the byte offset of every instruction from the kernel's first one, in listing
  order: the key of [`MemoryAccess`](@ref)`.offset`;
- `instructions` — the SASS text of every instruction (predicate, opcode, operands);
- `counters` and `values` — the names of the numeric metrics and their values, one row per
  instruction and one column per metric (`missing` where the tool printed none). Values are
  `Float64`: a count is exact below 2^53. In a combined entry a cell is the sum of the
  launches that printed a value, so it can be a partial sum;
- `labels` — the descriptive metrics, whose names end in `_type` (`memory_type`: the address
  space the access had when it ran, `memory_access_type`, `memory_access_size_type`), as strings
  per instruction, empty where the tool printed none;
- `ordinals` — which launches these are: the position of each among the export's blocks of the
  same kernel name (1 for the first launch of that name, 2 for the second, …), one entry per
  summed launch, positive and distinct (the constructor checks: an `ArgumentError` otherwise).
  The source page has no launch ID; [`cache_traffic`](@ref) assumes the raw page of the same
  collection lists that name's launches in the same order, by ID, to find their kernel-level
  counters (see there for what that rests on). Empty when not known (an entry built with the
  seven-argument constructor of 0.8.0).

`ic[name]` is the column of a numeric metric or the vector of a label. The layout changed after
0.8.0 (the `ordinals` field): an `InstructionCounters` serialized by 0.8.0 cannot be read back
by this version.
"""
struct InstructionCounters
    kernel::String
    launches::Int
    offsets::Vector{Int}
    instructions::Vector{String}
    counters::Vector{String}
    values::Matrix{Union{Missing, Float64}}
    labels::Dict{String, Vector{String}}
    ordinals::Vector{Int}
    InstructionCounters(kernel, launches, offsets, instructions, counters, values, labels, ordinals) =
        new(kernel, launches, offsets, instructions, counters, values, labels, _check_ordinals(ordinals, launches, "InstructionCounters"))
end
# Launch ordinals as they enter a result: positions from 1, each once, one per summed launch; or none (not known).
function _check_ordinals(ordinals, launches::Integer, what::AbstractString)
    o = collect(Int, ordinals)        # a copy: the caller's vector cannot change the result afterwards
    isempty(o) && return o
    all(>(0), o) || throw(ArgumentError("$what: launch ordinals are positions from 1, got $o"))
    allunique(o) || throw(ArgumentError("$what: launch ordinal $(first(filter(x -> count(==(x), o) > 1, o))) appears twice in $o"))
    length(o) == launches || throw(ArgumentError("$what: $(length(o)) launch ordinals for $launches launches"))
    return o
end
# 0.8.0's constructor: the launches it holds are not known
InstructionCounters(kernel, launches, offsets, instructions, counters, values, labels) =
    InstructionCounters(kernel, launches, offsets, instructions, counters, values, labels, Int[])

function Base.getindex(ic::InstructionCounters, name::AbstractString)
    haskey(ic.labels, name) && return ic.labels[name]
    j = findfirst(==(name), ic.counters)
    j === nothing && throw(KeyError(name))
    return view(ic.values, :, j)
end
Base.haskey(ic::InstructionCounters, name::AbstractString) = haskey(ic.labels, name) || name in ic.counters
Base.length(ic::InstructionCounters) = length(ic.offsets)

Base.show(io::IO, ic::InstructionCounters) = print(io, "InstructionCounters(", first(split(ic.kernel, '(')), ": ",
    length(ic), " instructions, ", ic.launches, ic.launches == 1 ? " launch, " : " launches, ",
    length(ic.counters) + length(ic.labels), " metrics)")

"""
    hw_counter_source_command(report; output, executable) -> Cmd
    hw_counter_source_command(dir; name, output, executable) -> Cmd

Export the per-instruction metrics of an Nsight Compute report (its source page, SASS view) to
CSV with the system tool, for [`hw_counter_instructions`](@ref). This returns a command;
GPUDiagnostics does not run it. Output is overwritten by ncu. `executable` defaults to the ncu
[`hw_counter_status`](@ref) finds (`"ncu"` when it finds none).

With `name`, the first argument is the directory of a collection made by
[`hw_counter_command`](@ref) with that `name`, and the report is found there under either
name Nsight Compute gives it (2026.1.0 wrote `<name>.ncu-rep`, 2026.3.1 writes a compressed
`<name>.ncu-repz`). A directory that holds both, left by two versions of the tool, gives the
one written last.
"""
function hw_counter_source_command(path::AbstractString; name::Union{Nothing, AbstractString} = nothing, output::AbstractString,
        executable::AbstractString = _default_executable(NsightCompute()))
    report = name === nothing ? path : _ncu_report(path, name)
    return `$executable --import $report --page source --print-source sass --csv --log-file $output`
end

# The source page writes an integer or boolean template argument with its type as a cast
# (`CartesianIndices<(int)3, …>`), the raw page without (`CartesianIndices<3, …>`). Kernel names are
# kept in the raw page's spelling, so one name selects the same kernel in the results of both. Only
# the two casts seen in captures are dropped, `(int)` and `(bool)` before a literal: another type
# (`(unsigned int)3`) stays, since the raw page's spelling of it is not known here.
_ncu_plain_name(name::AbstractString) = replace(name, r"\((?:int|bool)\)(?=-?\d|true\b|false\b)" => "")

# The report of a collection: `<name>.ncu-rep` or, from newer Nsight Compute versions, `<name>.ncu-repz`.
function _ncu_report(dir::AbstractString, name::AbstractString)
    found = filter(isfile, [joinpath(dir, name * ext) for ext in (".ncu-rep", ".ncu-repz")])
    isempty(found) && throw(ArgumentError("no Nsight Compute report $(name).ncu-rep or $(name).ncu-repz in $dir: did the collection run?"))
    return last(sort!(found; by = mtime))     # both: the newer one (a directory reused across versions of the tool)
end

# `@P0   EXIT`, `LDG.E.CONSTANT R5, desc[UR4][R4.64+0x4]` → predicate, opcode, operands: the text
# of an instruction as the source page prints it (nvdisasm's line without the offset comment).
const _SASS_TEXT = r"^(?:(@!?U?P[0-9T])\s+)?([A-Z][A-Z0-9_.]*)(.*)$"
function _sass_text_parts(text::AbstractString)
    m = match(_SASS_TEXT, strip(text))
    m === nothing && return (nothing, "", "")
    return (m[1], String(m[2]), String(strip(m[3])))
end
_sass_text_opcode(text::AbstractString) = _sass_text_parts(text)[2]

# The instructions of a profile as lines of `InstructionMix.code`: what makes two launches, or a
# launch and a listing, the same code.
_profile_code(offsets, instructions) = map(offsets, instructions) do o, text
    pred, op, operands = _sass_text_parts(text)
    _code_line(o, pred, op, operands)
end

# Descriptive per-instruction metrics: their values name a kind, they do not count.
_is_label_metric(name::AbstractString) = endswith(name, "_type")
_label_cell(s::AbstractString) = (t = strip(s); lowercase(t) in _MISSING_CELLS ? "" : String(t))

# One block of the source page: a launch of one kernel.
struct _SourceBlock
    kernel::String
    header::Vector{String}
    addresses::Vector{UInt64}
    instructions::Vector{String}
    rows::Vector{Vector{String}}
end

function _read_source_page(path::AbstractString)
    blocks = _SourceBlock[]
    kernel = nothing            # the name of a block whose column header has not come yet
    header = nothing
    at(n) = "$(basename(path)):$n"
    for (n, raw) in enumerate(eachline(path))
        line = rstrip(raw, '\r')
        isempty(strip(line)) && continue
        # the tool's own messages go to the same log file: an error means the export is not whole
        startswith(line, "==ERROR==") && throw(ArgumentError("$(at(n)): Nsight Compute reported an error in the export: $(strip(line))"))
        startswith(line, "==") && continue
        f = _csv_fields(line)
        if f[1] == "Kernel Name"
            kernel === nothing || throw(ArgumentError("$(at(n)): the kernel block before this one has no column header"))
            length(f) >= 2 && !isempty(strip(f[2])) || throw(ArgumentError("$(at(n)): a kernel block without a name"))
            kernel = _ncu_plain_name(f[2])
            header = nothing
        elseif f[1] == "Address"
            kernel === nothing && throw(ArgumentError("$(at(n)): a column header without a kernel name before it"))
            length(f) >= 2 && f[2] == "Source" || throw(ArgumentError("$(at(n)): expected the columns Address, Source, …; " *
                "export the SASS view (`--page source --print-source sass`)"))
            length(f) > 2 || throw(ArgumentError("$(at(n)): the block has no metric column: the collection asked for no per-instruction metric"))
            all(!isempty ∘ strip, f) || throw(ArgumentError("$(at(n)): a column without a name"))
            allunique(f) || throw(ArgumentError("$(at(n)): a column appears twice in the header"))
            header = f
            push!(blocks, _SourceBlock(kernel, f[3:end], UInt64[], String[], Vector{String}[]))
            kernel = nothing
        elseif startswith(f[1], "0x")
            header === nothing && throw(ArgumentError("$(at(n)): an instruction row before its column header"))
            length(f) == length(header) || throw(ArgumentError("$(at(n)): row with $(length(f)) fields, header has $(length(header))"))
            b = blocks[end]
            a = parse(UInt64, f[1])
            # the join looks an instruction up by its offset: two rows at one address would be one of them
            isempty(b.addresses) || a > b.addresses[end] || throw(ArgumentError("$(at(n)): instruction addresses must increase " *
                "within a kernel block, got $(f[1]) after 0x$(string(b.addresses[end]; base = 16))"))
            isempty(b.addresses) || a - b.addresses[1] <= typemax(Int32) || throw(ArgumentError("$(at(n)): $(f[1]) is more than 2 GiB " *
                "from the block's first instruction: not one kernel's code"))
            isempty(strip(f[2])) && throw(ArgumentError("$(at(n)): an instruction row without its text"))
            push!(b.addresses, a)
            push!(b.instructions, String(strip(f[2])))
            push!(b.rows, f[3:end])
        else
            throw(ArgumentError("$(at(n)): not a source-page row (starts with $(repr(first(f[1], 24)))); " *
                "this reader takes the export of `hw_counter_source_command`, not the raw page"))
        end
    end
    kernel === nothing || throw(ArgumentError("$(basename(path)): the last kernel block has no column header (a truncated export?)"))
    isempty(blocks) && throw(ArgumentError("$(basename(path)) has no kernel block: is it the source page of a collection with per-instruction metrics?"))
    for b in blocks
        isempty(b.addresses) && throw(ArgumentError("$(basename(path)): the kernel block of $(first(split(b.kernel, '('))) has no instructions"))
    end
    return blocks
end

# Blocks of the same code → one InstructionCounters, numeric columns summed; `ordinals` are the blocks'
# positions among the export's blocks of their kernel name.
function _instruction_counters(blocks::Vector{_SourceBlock}, ordinals::Vector{Int})
    b1 = first(blocks)
    n = length(b1.addresses)
    offsets = [Int(a - b1.addresses[1]) for a in b1.addresses]
    names = String[]
    for b in blocks, h in b.header
        h in names || push!(names, h)
    end
    counters = filter(!_is_label_metric, names)
    values = Matrix{Union{Missing, Float64}}(missing, n, length(counters))
    labels = Dict{String, Vector{String}}(h => fill("", n) for h in names if _is_label_metric(h))
    for b in blocks
        for (jb, h) in enumerate(b.header)
            if _is_label_metric(h)
                col = labels[h]
                for i in 1:n
                    isempty(col[i]) && (col[i] = _label_cell(b.rows[i][jb]))
                end
            else
                j = findfirst(==(h), counters)
                for i in 1:n
                    v = _counter_number(b.rows[i][jb])
                    ismissing(v) || (values[i, j] = coalesce(values[i, j], 0.0) + v)
                end
            end
        end
    end
    return InstructionCounters(b1.kernel, length(blocks), offsets, copy(b1.instructions), counters, values, labels, ordinals)
end

# The position of every block among the blocks of its kernel name, in export order.
function _block_ordinals(blocks::Vector{_SourceBlock})
    seen = Dict{String, Int}()
    return [seen[b.kernel] = get(seen, b.kernel, 0) + 1 for b in blocks]
end

"""
    hw_counter_instructions(path; combine = false) -> Vector{InstructionCounters}

Read the per-instruction counters of a collection from the CSV export of Nsight Compute's source
page (the command of [`hw_counter_source_command`](@ref)): one [`InstructionCounters`](@ref)
per profiled launch, in the order of the export. The collection must have asked for
per-instruction metrics: the `:traffic` preset of [`COUNTER_SETS`](@ref), or names from
`ncu --query-metrics-collection source` (`inst_executed`, `memory_type`,
`memory_l2_theoretical_sectors_global`, …) in `metrics`. NVIDIA only: there is no AMD
counterpart. Each entry records which launch of its kernel name it is (`ordinals`, see
[`InstructionCounters`](@ref)).

The export must be the tool's own: one block per profiled launch with the kernel's whole code,
addresses increasing. Lines of the tool's messages (`==WARNING== …`) are skipped, an
`==ERROR==` line and anything else that is not a block is an `ArgumentError`.

[`memory_traffic`](@ref) takes the whole vector and sums the launches of one kernel itself,
after it has decided, launch by launch, what each instruction did. `combine = true` sums
here instead: the launches with the same name, the same instruction text at every offset and
no instruction with two different descriptive values become one entry with every numeric
metric added up. That is a convenience for reading raw counts (executed instructions, sectors,
samples); launches are matched on addresses relative to the kernel's first instruction, so the
address a launch was loaded at does not matter. It is wrong for ratios (`derived__*`), a cell is the
sum of the launches that printed a value, and [`memory_traffic`](@ref) refuses an entry that
sums several launches (`launches > 1`), which cannot tell in which launch a predicate was false.
"""
function hw_counter_instructions(path::AbstractString; combine::Bool = false)
    blocks = _read_source_page(path)
    ordinals = _block_ordinals(blocks)
    combine || return [_instruction_counters([b], [o]) for (b, o) in zip(blocks, ordinals)]
    groups = Vector{_SourceBlock}[]
    group_ordinals = Vector{Int}[]
    keys_ = Tuple{String, Vector{UInt64}, Vector{String}}[]
    labels = Dict{String, Vector{String}}[]      # per group: the descriptive values seen so far
    for (b, o) in zip(blocks, ordinals)
        key = (b.kernel, b.addresses .- first(b.addresses), b.instructions)
        i = findfirst(k -> keys_[k] == key && _labels_agree(labels[k], b), eachindex(groups))
        i === nothing && (push!(groups, _SourceBlock[]); push!(group_ordinals, Int[]); push!(keys_, key);
            push!(labels, Dict{String, Vector{String}}()); i = length(groups))
        push!(groups[i], b)
        push!(group_ordinals[i], o)
        _merge_labels!(labels[i], b)
    end
    return map(_instruction_counters, groups, group_ordinals)
end

_block_labels(b::_SourceBlock) = ((h, [_label_cell(r[j]) for r in b.rows]) for (j, h) in enumerate(b.header) if _is_label_metric(h))
# no instruction with two different descriptive values (an empty one says nothing: the instruction did not run)
_labels_agree(seen, b::_SourceBlock) = all(_block_labels(b)) do (h, col)
    old = get(seen, h, nothing)
    old === nothing || all(i -> isempty(col[i]) || isempty(old[i]) || col[i] == old[i], eachindex(col))
end
function _merge_labels!(seen, b::_SourceBlock)
    for (h, col) in _block_labels(b)
        old = get!(seen, h, col)
        old === col || foreach(i -> isempty(old[i]) && (old[i] = col[i]), eachindex(col))
    end
    return seen
end
