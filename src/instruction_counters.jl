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
- `launches` — the profiled launches of that kernel whose counts are summed here;
- `offsets` — the byte offset of every instruction from the kernel's first one, in listing
  order: the key of [`MemoryAccess`](@ref)`.offset`;
- `instructions` — the SASS text of every instruction (predicate, opcode, operands);
- `counters` and `values` — the names of the numeric metrics and their values, one row per
  instruction and one column per metric (`missing` where the tool printed none);
- `labels` — the descriptive metrics, whose names end in `_type` (`memory_type`: the address
  space the access had when it ran, `memory_access_type`, `memory_access_size_type`), as strings
  per instruction, empty where the tool printed none.

`ic[name]` is the column of a numeric metric or the vector of a label.
"""
struct InstructionCounters
    kernel::String
    launches::Int
    offsets::Vector{Int}
    instructions::Vector{String}
    counters::Vector{String}
    values::Matrix{Union{Missing, Float64}}
    labels::Dict{String, Vector{String}}
end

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
    hw_counter_source_command(report; output, executable = "ncu") -> Cmd
    hw_counter_source_command(dir; name, output, executable = "ncu") -> Cmd

Export the per-instruction metrics of an Nsight Compute report (its source page, SASS view) to
CSV with the system tool, for [`hw_counter_instructions`](@ref). This returns a command;
GPUDiagnostics does not run it. Output is overwritten by ncu.

With `name`, the first argument is the directory of a collection made by
[`hw_counter_command`](@ref) with that `name`, and the report is found there under either
name Nsight Compute gives it (2026.1.0 wrote `<name>.ncu-rep`, 2026.3.1 writes a compressed
`<name>.ncu-repz`).
"""
function hw_counter_source_command(path::AbstractString; name::Union{Nothing, AbstractString} = nothing, output::AbstractString,
        executable::AbstractString = "ncu")
    report = name === nothing ? path : _ncu_report(path, name)
    return `$executable --import $report --page source --print-source sass --csv --log-file $output`
end

# The report of a collection: `<name>.ncu-rep` or, from newer Nsight Compute versions, `<name>.ncu-repz`.
function _ncu_report(dir::AbstractString, name::AbstractString)
    for ext in (".ncu-rep", ".ncu-repz")
        p = joinpath(dir, name * ext)
        isfile(p) && return p
    end
    throw(ArgumentError("no Nsight Compute report $(name).ncu-rep or $(name).ncu-repz in $dir: did the collection run?"))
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
    kernel = nothing
    header = nothing
    for (n, raw) in enumerate(eachline(path))
        line = rstrip(raw, '\r')
        isempty(strip(line)) && continue
        f = _csv_fields(line)
        if f[1] == "Kernel Name"
            length(f) >= 2 || throw(ArgumentError("$(basename(path)):$n: a kernel block without a name"))
            kernel = f[2]
            header = nothing
        elseif f[1] == "Address"
            kernel === nothing && throw(ArgumentError("$(basename(path)):$n: a column header before any kernel block"))
            length(f) >= 2 && f[2] == "Source" || throw(ArgumentError("$(basename(path)):$n: expected the columns Address, Source, …; " *
                "export the SASS view (`--page source --print-source sass`)"))
            header = f
            push!(blocks, _SourceBlock(kernel, f[3:end], UInt64[], String[], Vector{String}[]))
        elseif startswith(f[1], "0x")
            header === nothing && throw(ArgumentError("$(basename(path)):$n: an instruction row before its column header"))
            length(f) == length(header) || throw(ArgumentError("$(basename(path)):$n: row with $(length(f)) fields, header has $(length(header))"))
            b = blocks[end]
            push!(b.addresses, parse(UInt64, f[1]))
            push!(b.instructions, String(strip(f[2])))
            push!(b.rows, f[3:end])
        else
            throw(ArgumentError("$(basename(path)):$n: not a source-page row (starts with $(repr(first(f[1], 24)))); " *
                "this reader takes the export of `hw_counter_source_command`, not the raw page"))
        end
    end
    isempty(blocks) && throw(ArgumentError("$(basename(path)) has no kernel block: is it the source page of a collection with per-instruction metrics?"))
    return blocks
end

# Blocks of the same code → one InstructionCounters, numeric columns summed.
function _instruction_counters(blocks::Vector{_SourceBlock})
    b1 = first(blocks)
    n = length(b1.addresses)
    n > 0 || throw(ArgumentError("kernel block without instructions: $(first(split(b1.kernel, '(')))"))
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
    return InstructionCounters(b1.kernel, length(blocks), offsets, copy(b1.instructions), counters, values, labels)
end

"""
    hw_counter_instructions(path; combine = true) -> Vector{InstructionCounters}

Read the per-instruction counters of a collection from the CSV export of Nsight Compute's source
page (the command of [`hw_counter_source_command`](@ref)). The collection must have asked for
per-instruction metrics: the `:traffic` preset of [`COUNTER_SETS`](@ref), or names from
`ncu --query-metrics-collection source` (`inst_executed`, `memory_type`,
`memory_l2_theoretical_sectors_global`, …) in `metrics`. NVIDIA only: there is no AMD
counterpart.

With `combine = true` the launches of one kernel become one [`InstructionCounters`](@ref), in
order of first appearance, with every numeric metric summed over them. That is right for
counts (executed instructions, sectors, samples) and wrong for ratios (`derived__*`): read
those per launch with `combine = false`, which returns one entry per profiled launch. Launches
are the same kernel when they have the same name and the same opcode at every offset; one name
with different code (a kernel recompiled between launches) stays separate entries.
"""
function hw_counter_instructions(path::AbstractString; combine::Bool = true)
    blocks = _read_source_page(path)
    combine || return [_instruction_counters([b]) for b in blocks]
    code(b) = (b.addresses .- first(b.addresses), map(_sass_text_opcode, b.instructions))
    groups = Vector{_SourceBlock}[]
    codes = []
    for b in blocks
        c = code(b)
        i = findfirst(k -> groups[k][1].kernel == b.kernel && codes[k] == c, eachindex(groups))
        i === nothing ? (push!(groups, [b]); push!(codes, c)) : push!(groups[i], b)
    end
    return map(_instruction_counters, groups)
end
