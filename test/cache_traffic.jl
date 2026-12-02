using Test, GPUDiagnostics

# The capture in test/fixtures/caches/ (its README has the runs): seven kernels of test/gpu/cache_probe.jl with
# `set = (:traffic, :caches)`, one launch each, on an H100 NVL with Nsight Compute 2026.1.0.
cfx(f) = joinpath(@__DIR__, "fixtures", "caches", f)
const CACHE_KERNELS = ("stream", "table", "private", "red", "atom", "generic", "pair_store")
const PAIR_STORE_L2_WRITES = 238_116      # the paired store's L2 write sectors in the capture (README)
cache_mix(k) = instruction_mix(read(cfx("$(k)_sm90.sass"), String), :nvidia)
cache_raw(path = cfx("probe_raw_sm90.csv"); prov...) =
    Dict(kernel_name_stem(h.kernel) => h for h in hw_counter_kernels(path; provenance = Dict{String, Any}(String(k) => v for (k, v) in prov)))
requested(c, class) = only(r.requested for r in c.classes if r.class === class)
l1_hits(c, class) = only(r.l1_hits for r in c.classes if r.class === class)
text(c) = sprint(show, MIME"text/plain"(), c)

# The raw page with its launch rows rewritten by `f(header, row) -> rows`, written to `path`: cells are quoted, so
# `4,196,864` stays one cell, and a new value is written without separators. `units` rewrites the units row.
function edited_raw(f, path; units = identity)
    lines = readlines(cfx("probe_raw_sm90.csv"))
    header = GPUDiagnostics._csv_fields(lines[1])
    quoted(r) = join(("\"$x\"" for x in r), ",")
    out = String[lines[1], quoted(units(GPUDiagnostics._csv_fields(lines[2])))]
    for l in lines[3:end]
        append!(out, quoted.(f(header, GPUDiagnostics._csv_fields(l))))
    end
    write(path, join(out, "\n") * "\n")
    return path
end
cell(header, row, name) = row[findfirst(==(name), header)]
function setcell(header, row, name, v)
    r = copy(row)
    r[findfirst(==(name), header)] = string(v)
    return r
end
number(s) = parse(Int, replace(s, "," => ""))
is_kernel(h, row, k) = occursin("gpu_cache_$(k)_(", cell(h, row, "Kernel Name"))
# a MemoryTraffic with its accesses replaced
with_accesses(t, acc; unclassified = t.unclassified) =
    MemoryTraffic(t.kernel, t.launches, t.executed, t.samples, acc, t.memory, unclassified, t.line_info, t.ordinals)
remeasure(m; space = m.space, sectors = m.sectors, local_sectors = m.local_sectors, opcode = m.access.opcode) =
    MeasuredAccess(MemoryAccess(opcode, m.access.space, m.access.op, m.access.bytes, m.access.spill, m.access.block, m.access.hot_loop,
            m.access.stack, m.access.offset, m.access.function_name),
        m.executed, m.accessed, m.thread_executed, space, m.bytes, sectors, m.sectors_ideal, local_sectors, m.samples)

@testset "per-kernel cache view (cache_traffic)" begin
    ics = hw_counter_instructions(cfx("probe_source_sm90.csv"))
    traffic = Dict(k => memory_traffic(cache_mix(k), ics) for k in CACHE_KERNELS)
    raw = cache_raw(; cache_control = "all", replay_mode = "kernel", counter_set = (:traffic, :caches))
    views = Dict(k => cache_traffic(raw["cache_" * k]; traffic = traffic[k]) for k in CACHE_KERNELS)
    wN = 2^20 ÷ 32          # warps of the probe's N threads

    @testset "the fixture against the answers written in cache_probe.jl" begin
        @test all(ic -> ic.ordinals == [1], ics) && length(ics) == 7
        @test all(h -> h.provenance["passes"] == 5 && h.provenance["counter_set"] == "traffic+caches", values(raw))
        s = views["stream"]
        @test (requested(s, :global_load), requested(s, :global_store), l1_hits(s, :global_load)) == (4wN, 4wN, 0)
        @test (s.l2_read_sectors, s.l2_write_sectors, s.l2_atomic_sectors) == (4wN, 4wN, 0) && s.checks == (; loads = 0, stores = 0, atomics = 0)
        @test s.dram_read_bytes == 4_196_864 && s.dram_write_bytes == 0     # x read once from empty caches; the stores stay in L2
        # the table: L1 serves most of it; L2 reads fewer sectors than L1 missed
        t = views["table"]
        @test (requested(t, :global_load), l1_hits(t, :global_load), t.l2_read_sectors, t.checks.loads) == (8wN, 245_248, 7_312, -9_584)
        @test t.dram_read_bytes == 6_912
        # the private array: local loads mostly hit L1; L2 read one sector fewer than L1 missed in this capture
        p = views["private"]
        @test (requested(p, :local_load), l1_hits(p, :local_load), requested(p, :local_store)) == (993_248, 935_144, 524_288)
        @test (requested(p, :global_load), requested(p, :global_store), p.l2_read_sectors, p.l2_write_sectors) == (16_384, 8_192, 74_487, 532_480)
        @test p.checks == (; loads = -1, stores = 0, atomics = 0)
        # a reduction (RED) and an atomic with return (ATOMG): the global-atomic class, received by L2 one for one
        r, a = views["red"], views["atom"]
        @test any(m -> startswith(m.access.opcode, "RED") && m.space === :global && m.access.op === :atomic, traffic["red"].accesses)
        @test (requested(r, :global_atomic), r.l2_atomic_sectors, r.checks.atomics) == (4wN, 4wN, 0) && r.dram_read_bytes == 4_197_120
        @test (requested(a, :global_atomic), requested(a, :global_store), a.l2_atomic_sectors, a.l2_write_sectors) == (4wN, 4wN, 4wN, 4wN)
        # a generic load that went to global memory is in the global-load class
        @test any(m -> m.access.space === :generic && m.space === :global && m.access.op === :load, traffic["generic"].accesses)
        @test requested(views["generic"], :global_load) == 4wN && views["generic"].checks.loads == 0
        # two warps write alternate words of the same sectors: each requests every sector; L2 receives at least the distinct
        # sectors and at most the requested ones
        ps = views["pair_store"]
        @test requested(ps, :global_store) == 8wN && 4wN <= ps.l2_write_sectors <= 8wN && ps.checks.stores == ps.l2_write_sectors - 8wN
        @test ps.l2_write_sectors == PAIR_STORE_L2_WRITES
        @test all(v -> v.checks.loads <= 0 && v.checks.stores <= 0 && v.checks.atomics == 0, values(views))
    end

    @testset "rows, unknown values and the dictionary" begin
        # always the five classes, in order, as one row type, with or without the traffic
        bare = cache_traffic(raw["cache_stream"])
        for c in (views["red"], bare)
            @test [r.class for r in c.classes] == collect(CACHE_CLASSES) && isconcretetype(eltype(c.classes))
            @test eltype(c.classes) === eltype(views["stream"].classes)
        end
        # without the traffic nothing is requested and nothing is checked: unknown, with the reason, never 0
        @test all(r -> ismissing(r.requested), bare.classes) && all(ismissing, values(bare.checks)) && bare.l2_read_sectors == 4wN
        @test ismissing(l1_hits(bare, :global_store)) && l1_hits(bare, :global_load) == 0 && bare.dispatch_ids == [0] && bare.tie === :none
        @test all(c -> bare.notes[c] == "no per-instruction counters were given (`traffic`)", CACHE_CLASSES)
        tb = text(bare)
        @test occursin("checks: need the per-instruction counters", tb) && occursin(r"global load +unknown +0", tb) && !occursin("no global or local", tb)
        @test occursin("unknown (global load, local load, global store, local store, global atomic): no per-instruction counters", tb)
        # a profile that labels accesses the classes cannot place: the split is unknown, and the text says why, not "need traffic"
        u = traffic["stream"]
        odd = cache_traffic(raw["cache_stream"]; traffic = with_accesses(u, u.accesses; unclassified = 5))
        @test all(r -> ismissing(r.requested), odd.classes) && occursin("labels 5 executions", odd.notes[:global_load])
        @test occursin("unknown: not known: requested loads missing", text(odd)) && !occursin("need the per-instruction", text(odd))
        # a sector metric not collected: those classes are unknown, not "no traffic"
        nosec = cache_traffic(raw["cache_stream"]; traffic = with_accesses(u, [remeasure(m; sectors = missing) for m in u.accesses]))
        @test ismissing(requested(nosec, :global_load)) && requested(nosec, :local_load) == 0 && occursin("not collected", nosec.notes[:global_store])
        @test occursin(r"global load +unknown", text(nosec)) && !occursin("no global or local", text(nosec))
        # the dictionary: exactly the documented keys, the IDs and the pass count included; unknown values left out
        d = diagnostics_dict(views["private"]; prefix = "k_")
        stems = ["kernel", "launches", "dispatch_ids", "cache_control", "replay_mode", "passes",
            ("requested_" * String(c) for c in CACHE_CLASSES)..., "l1_hits_global_load", "l1_hits_local_load",
            "l2_read_sectors", "l2_write_sectors", "l2_atomic_sectors", "dram_read_bytes", "dram_write_bytes",
            "check_loads", "check_stores", "check_atomics"]
        @test sort!(collect(keys(d))) == sort!(["gpudiagnostics_schema"; ["k_caches_" * s for s in stems]])
        @test d["k_caches_requested_local_load"] == 993_248 && d["k_caches_l1_hits_local_load"] == 935_144 && d["k_caches_check_loads"] == -1
        @test d["k_caches_dispatch_ids"] == [2] && d["k_caches_passes"] == 5 && d["k_caches_replay_mode"] == "kernel"
        @test all(v -> v isa Union{Int, String, Vector{Int}}, values(d))
        db = diagnostics_dict(bare)
        @test !any(k -> startswith(k, "caches_requested_") || startswith(k, "caches_check_"), keys(db)) && db["caches_l2_read_sectors"] == 4wN
    end

    @testset "an instruction that reached both spaces: each sector column in its own class" begin
        tg = traffic["generic"]
        i = findfirst(m -> m.space === :global && m.access.op === :load && m.accessed > 0, tg.accesses)
        both = [k == i ? remeasure(m; local_sectors = 64) : m for (k, m) in enumerate(tg.accesses)]
        c = cache_traffic(raw["cache_generic"]; traffic = with_accesses(tg, both))
        @test (requested(c, :global_load), requested(c, :local_load)) == (4wN, 64)
        # and the other way: a load labelled local whose global sectors were counted too
        lp = traffic["private"]
        j = findfirst(m -> m.space === :local && m.access.op === :load && m.accessed > 0, lp.accesses)
        back = [k == j ? remeasure(m; sectors = 128) : m for (k, m) in enumerate(lp.accesses)]
        c2 = cache_traffic(raw["cache_private"]; traffic = with_accesses(lp, back))
        @test (requested(c2, :global_load), requested(c2, :local_load)) == (16_384 + 128, 993_248)
    end

    @testset "the scope of the load check: texture and surface loads" begin
        # the static classifier files a texture load under global loads; the L1 hit counters count LSU loads only
        tg = traffic["generic"]
        i = findfirst(m -> m.access.op === :load && m.accessed > 0, tg.accesses)
        tex = cache_traffic(raw["cache_generic"]; traffic = with_accesses(tg, [k == i ? remeasure(m; opcode = "TEX.LL") : m for (k, m) in enumerate(tg.accesses)]))
        @test ismissing(tex.checks.loads) && tex.checks.stores == 0 && occursin("texture, surface or LDGSTS", tex.notes[:loads])
        @test occursin("loads:   unknown: the kernel executed 1 texture", text(tex))
    end

    @testset "which launches: ordinals, ID order, executed totals" begin
        mktempdir() do dir
            # the export twice: the second block of each name is that kernel's second launch, IDs 7 to 13 on the raw page.
            # The raw rows are written out of ID order (each second launch first), so only the ID sort finds the right one.
            twice = joinpath(dir, "twice_source.csv")
            write(twice, read(cfx("probe_source_sm90.csv"), String)^2)
            ics2 = hw_counter_instructions(twice)
            path = edited_raw(joinpath(dir, "twice_ncu.csv")) do h, row
                second = setcell(h, setcell(h, row, "ID", number(cell(h, row, "ID")) + 7), "dram__bytes_read.sum",
                    number(cell(h, row, "dram__bytes_read.sum")) + 1000)       # the second launch is told apart by its DRAM reads
                [second, row]
            end
            hs = cache_raw(path)
            @test [d.id for d in hs["cache_stream"].dispatches] == [7, 0]       # the file's order is not the ID order
            m = cache_mix("stream")
            t2 = memory_traffic(m, [ics2[8]])            # the stream's second launch alone
            @test t2.ordinals == [2]
            c2 = cache_traffic(hs["cache_stream"]; traffic = t2)
            @test c2.dispatch_ids == [7] && c2.dram_read_bytes == 4_196_864 + 1000 && c2.launches == 1
            first_only = cache_traffic(hs["cache_stream"]; traffic = memory_traffic(m, [ics2[1]]))
            @test first_only.dispatch_ids == [0] && first_only.dram_read_bytes == 4_196_864
            both = cache_traffic(hs["cache_stream"]; traffic = memory_traffic(m, ics2))
            @test both.dispatch_ids == [0, 7] && both.dram_read_bytes == 2 * 4_196_864 + 1000 && requested(both, :global_load) == 2 * 4wN
            @test both.checks == (; loads = 0, stores = 0, atomics = 0) && both.tie === :executed
            # the first page has one launch of the name: the traffic of the second does not belong to it
            @test_throws "the two pages are not of one collection" cache_traffic(raw["cache_stream"]; traffic = t2)
            # launches of the name from two processes: the order that ties the pages is not known across them
            procs = edited_raw(joinpath(dir, "procs_ncu.csv")) do h, row
                [row, setcell(h, setcell(h, row, "ID", number(cell(h, row, "ID")) + 7), "Process ID", 101)]
            end
            @test_throws "from 2 processes" cache_traffic(cache_raw(procs)["cache_stream"]; traffic = t2)
        end
        # the executed totals of the selected launches against the traffic's: equal here, refused when apart by more than
        # the tolerance, and without the counter the tie is by name and order only
        s = views["stream"]
        @test s.tie === :executed && occursin("executed instructions 720,896 on the per-instruction page, 720,896 on the raw page", s.notes[:tie])
        mktempdir() do dir
            shifted(by) = edited_raw(joinpath(dir, "exec_$by.csv")) do h, row
                is_kernel(h, row, "stream") ? [setcell(h, row, "smsp__inst_executed.sum", number(cell(h, row, "smsp__inst_executed.sum")) + by)] : [row]
            end
            small = cache_raw(shifted(3_000))["cache_stream"]                  # 0.42 %
            @test cache_traffic(small; traffic = traffic["stream"]).tie === :executed
            @test_throws "more than executed_tolerance = 0.1 %" cache_traffic(small; traffic = traffic["stream"], executed_tolerance = 0.001)
            @test_throws "not the same launches, or not of one collection" cache_traffic(cache_raw(shifted(100_000))["cache_stream"]; traffic = traffic["stream"])
            none = edited_raw(joinpath(dir, "noexec.csv")) do h, row
                [setcell(h, row, "smsp__inst_executed.sum", "n/a")]
            end
            c = cache_traffic(cache_raw(none)["cache_stream"]; traffic = traffic["stream"])
            @test c.tie === :order && occursin("by name and launch order only", c.notes[:tie]) && occursin("launches tied by name and launch order only", text(c))
        end
        # a traffic that does not know its launches, of another kernel, or the same launch joined twice
        u = traffic["stream"]
        old = MemoryTraffic(u.kernel, u.launches, u.executed, u.samples, u.accesses, u.memory, u.unclassified, u.line_info)
        @test_throws "does not record which launches it joined" cache_traffic(raw["cache_stream"]; traffic = old)
        @test_throws "the traffic is of $(u.kernel), the counters of $(raw["cache_table"].kernel)" cache_traffic(raw["cache_table"]; traffic = u)
        @test_throws "is given more than once" memory_traffic(cache_mix("stream"), [ics[1], ics[1]])
    end

    @testset "checks: a value outside the model is reported, not explained" begin
        mktempdir() do dir
            # L2 reads above what the requested loads minus the L1 hits allow, and fewer atomic sectors than requested
            path = edited_raw(joinpath(dir, "odd_ncu.csv")) do h, row
                is_kernel(h, row, "stream") && return [setcell(h, row, "lts__t_sectors_srcunit_tex_op_read.sum", 4wN + 10)]
                is_kernel(h, row, "red") && return [setcell(h, row, "lts__t_sectors_srcunit_tex_op_red.sum", 4wN - 3)]
                return [row]
            end
            hs = cache_raw(path)
            c = @test_logs (:warn, r"10 more read sectors than the requested loads minus the L1 hits: inconsistent with the model of the checks. Causes include other launches or passes than the join's and other traffic on the device") cache_traffic(hs["cache_stream"]; traffic = traffic["stream"])
            @test c.checks.loads == 10 && occursin("ABOVE requested − L1 hits", text(c)) && occursin("this does not tell which", text(c))
            r = @test_logs (:warn, r"3 fewer atomic and reduction sectors than the atomics requested: inconsistent") cache_traffic(hs["cache_red"]; traffic = traffic["red"])
            @test r.checks.atomics == -3 && occursin("L2 atomics 3 below requested (131,072): inconsistent", text(r))
            # atomics and reductions are one field: with one of the two counters missing it is unknown, and the other's count is kept in a note
            half = edited_raw(joinpath(dir, "half_ncu.csv")) do h, row
                [setcell(h, row, "lts__t_sectors_srcunit_tex_op_atom.sum", "n/a")]
            end
            hr = cache_traffic(cache_raw(half)["cache_red"]; traffic = traffic["red"])
            @test ismissing(hr.l2_atomic_sectors) && ismissing(hr.checks.atomics) && occursin("op_red.sum was collected (131,072 sectors)", hr.notes[:l2_atomic_sectors])
        end
        # a deficit is no warning: stores that share sectors reach L2 as fewer writes, and the coalesced reads of the table
        @test_logs cache_traffic(raw["cache_pair_store"]; traffic = traffic["pair_store"])
        @test occursin("L2 writes $(GPUDiagnostics._grouped(8wN - PAIR_STORE_L2_WRITES)) below requested ($(GPUDiagnostics._grouped(8wN)))", text(views["pair_store"]))
        @test occursin("L2 reads 9,584 below requested − L1 hits (16,896)", text(views["table"]))
    end

    @testset "the cache state the passes started from" begin
        k = "cache_stream"
        h(; prov...) = cache_raw(; prov...)[k]
        alone = text(cache_traffic(h(; cache_control = :all, replay_mode = :kernel); traffic = traffic["stream"]))
        @test occursin("the kernel alone, from empty caches: the caches were flushed before every pass (kernel replay, cache_control = :all, 5 passes)", alone)
        step = cache_traffic(h(; cache_control = "none", replay_mode = "application"); traffic = traffic["stream"])
        @test occursin("the kernel inside its step: each pass was a run of the application", text(step)) && (step.cache_control, step.replay_mode) == ("none", "application")
        # kernel replay without cache control: one pass saves and restores nothing, so no warning and no claim of different states
        one = @test_logs cache_traffic(h(; cache_control = "none", replay_mode = "kernel", passes = 1))
        @test one.passes == 1 && occursin("one pass of kernel replay saves and restores nothing", text(one)) && !occursin("different", text(one))
        # several passes: they can have started from different states (a warning that says "can", not "did")
        five = @test_logs (:warn, r"the passes can have started from different cache states") cache_traffic(h(; cache_control = "none", replay_mode = "kernel"))
        @test five.passes == 5 && occursin("(5 passes)", text(five))
        # the pass count not known: the same caution
        hk = h(; cache_control = "none", replay_mode = "kernel")
        nopass = HWCounters(hk.vendor, hk.tool, hk.name, hk.kernel, hk.dispatches, hk.counters, hk.values, hk.units,
            Dict{String, Any}("cache_control" => "none", "replay_mode" => "kernel"))
        np = @test_logs (:warn, r"can have started") cache_traffic(nopass)
        @test ismissing(np.passes) && occursin("pass count unknown", text(np))
        # no provenance: unknown, not the default, in both forms of show
        unknown = cache_traffic(cache_raw()[k])
        @test ismissing(unknown.cache_control) && ismissing(unknown.replay_mode) && occursin("unknown", text(unknown))
        @test occursin("cache settings unknown", sprint(show, unknown)) && !haskey(diagnostics_dict(unknown), "caches_cache_control")
        @test occursin("CacheTraffic(gpu_cache_stream_: 1 launch, L2 from L1 131,072 read / 131,072 write / 0 atomic sectors, DRAM 4.0 MiB read / 0 B written, kernel replay, :all)",
            sprint(show, views["stream"]))
    end

    @testset "counts and units as the export gives them" begin
        # AMD collections have no such counters; a collection without the :caches preset neither
        amd = first(hw_counter_kernels(joinpath(@__DIR__, "fixtures", "rocprof", "sq2_counter_collection.csv")))
        @test_throws "Nsight Compute's" cache_traffic(amd)
        plain = hw_counter_kernels(joinpath(@__DIR__, "fixtures", "traffic", "probe_raw_sm90.csv"))
        @test_throws "none of the :caches counters" cache_traffic(first(plain))
        mktempdir() do dir
            header = GPUDiagnostics._csv_fields(readline(cfx("probe_raw_sm90.csv")))
            j = findfirst(==("dram__bytes_read.sum"), header)
            same(h, row) = [row]
            scaled = edited_raw(same, joinpath(dir, "scaled_ncu.csv"); units = u -> (v = copy(u); v[j] = "Kbyte"; v))
            @test_throws "export the raw page with `--print-units base`" cache_traffic(cache_raw(scaled)["cache_stream"])
            blank = edited_raw(same, joinpath(dir, "blank_ncu.csv"); units = u -> (v = copy(u); v[j] = ""; v))
            @test_throws "has no unit in an export that gives units" cache_traffic(cache_raw(blank)["cache_stream"])
            frac = edited_raw(joinpath(dir, "frac_ncu.csv")) do h, row
                [is_kernel(h, row, "stream") ? setcell(h, row, "dram__bytes_read.sum", "4196864.5") : row]
            end
            @test_throws "a count must be a whole number" cache_traffic(cache_raw(frac)["cache_stream"])
            # a cell one of several selected launches lacks: that field is unknown, the others are summed
            gap = edited_raw(joinpath(dir, "gap_ncu.csv")) do h, row
                [row, setcell(h, setcell(h, row, "ID", number(cell(h, row, "ID")) + 7), "dram__bytes_write.sum", "n/a")]
            end
            c = cache_traffic(cache_raw(gap)["cache_stream"])
            @test c.launches == 2 && ismissing(c.dram_write_bytes) && c.dram_read_bytes == 2 * 4_196_864 && !haskey(diagnostics_dict(c), "caches_dram_write_bytes")
        end
    end

    @testset "DRAM counters under the other spelling, and a preset metric the export lacks" begin
        mktempdir() do dir
            # gb20x chips (the RTX 50 series) export the DRAM bytes as dram__bytes_op_read / _op_write
            text = read(cfx("probe_raw_sm90.csv"), String)
            op = joinpath(dir, "op_ncu.csv")
            write(op, replace(text, "dram__bytes_read." => "dram__bytes_op_read.", "dram__bytes_write." => "dram__bytes_op_write."))
            prov = Dict("counter_set" => (:traffic, :caches))
            hs = @test_logs hw_counter_kernels(op; provenance = prov)        # every preset metric has a value: no warning
            h = only(h for h in hs if kernel_name_stem(h.kernel) == "cache_stream")
            @test haskey(h, "dram__bytes_op_read.sum") && !haskey(h, "dram__bytes_read.sum")
            c = cache_traffic(h)
            @test c.dram_read_bytes == 4_196_864 && c.dram_write_bytes == 0
            # neither name: the reader names the metrics the collection lacks, and the view has them missing
            none = joinpath(dir, "none_ncu.csv")
            write(none, replace(text, "dram__bytes_read." => "x__a.", "dram__bytes_write." => "x__b."))
            msg = r"2 metric\(s\) of the `traffic\+caches` preset have no value in the collection: dram__bytes_read.sum, dram__bytes_write.sum"
            hs = @test_logs (:warn, msg) hw_counter_kernels(none; provenance = prov)
            @test_logs (:warn, msg) match_mode = :any hw_counters(none; provenance = prov, kernel = "cache_stream")
            c = cache_traffic(only(h for h in hs if kernel_name_stem(h.kernel) == "cache_stream"))
            @test ismissing(c.dram_read_bytes) && ismissing(c.dram_write_bytes)
            # nothing profiled: the reader's error, not a warning that every metric is missing
            empty = joinpath(dir, "empty_ncu.csv")
            write(empty, join(readlines(cfx("probe_raw_sm90.csv"))[1:2], "\n") * "\n")
            @test_logs (@test_throws ArgumentError hw_counter_kernels(empty; provenance = prov))
            # without a preset in the provenance the reader does not know what was asked for
            @test_logs hw_counter_kernels(none)
            @test_logs hw_counter_kernels(none; provenance = Dict("counter_set" => "custom"))
        end
    end
end
