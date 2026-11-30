using Test, GPUDiagnostics

# The capture in test/fixtures/caches/ (its README has the run): seven kernels of test/gpu/cache_probe.jl with
# `set = (:traffic, :caches)`, one launch each, on an H100 NVL with Nsight Compute 2026.1.0.
cfx(f) = joinpath(@__DIR__, "fixtures", "caches", f)
const CACHE_KERNELS = ("stream", "table", "private", "red", "atom", "generic", "pair_store")
cache_mix(k) = instruction_mix(read(cfx("$(k)_sm90.sass"), String), :nvidia)
cache_raw(path = cfx("probe_raw_sm90.csv"); prov...) =
    Dict(kernel_name_stem(h.kernel) => h for h in hw_counter_kernels(path; provenance = Dict{String, Any}(String(k) => v for (k, v) in prov)))
requested(c, class) = only(r.requested for r in c.classes if r.class === class)
l1_hits(c, class) = only(r.l1_hits for r in c.classes if r.class === class)
text(c) = sprint(show, MIME"text/plain"(), c)

# The raw page with its launch rows rewritten by `f(header, row) -> rows`, written to `path`: cells are quoted, so
# `4,196,864` stays one cell, and a new value is written without separators.
function edited_raw(f, path)
    lines = readlines(cfx("probe_raw_sm90.csv"))
    header = GPUDiagnostics._csv_fields(lines[1])
    quoted(r) = join(("\"$x\"" for x in r), ",")
    out = String[lines[1], lines[2]]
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
        # the table: L1 serves most of it; L2 reads fewer sectors than L1 missed (the H100's L2 request coalescer)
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
        # every sector stored by two warps: L2 receives fewer write sectors than requested, never more
        ps = views["pair_store"]
        @test (requested(ps, :global_store), ps.l2_write_sectors, ps.checks.stores) == (8wN, 238_116, -24_028)
        @test all(v -> v.checks.loads <= 0 && v.checks.stores <= 0 && v.checks.atomics == 0, values(views))
    end

    @testset "rows, missing values and the dictionary" begin
        # always the five classes, in order, as one row type, with or without the traffic
        bare = cache_traffic(raw["cache_stream"])
        for c in (views["red"], bare)
            @test [r.class for r in c.classes] == collect(CACHE_CLASSES) && isconcretetype(eltype(c.classes))
            @test eltype(c.classes) === eltype(views["stream"].classes)
        end
        # without the traffic nothing is requested and nothing is checked: missing, not 0
        @test all(r -> ismissing(r.requested), bare.classes) && all(ismissing, values(bare.checks)) && bare.l2_read_sectors == 4wN
        @test ismissing(l1_hits(bare, :global_store)) && l1_hits(bare, :global_load) == 0 && bare.dispatch_ids == [0]
        @test occursin("checks: need the per-instruction counters", text(bare)) && !occursin("requested − L1 hits", text(bare))
        # the load rows still show what L1 did; a view without requested sectors does not claim there was no traffic
        @test occursin(r"global load +— +0", text(bare)) && occursin(r"local load +— +0", text(bare)) && !occursin("no global or local", text(bare))
        d = diagnostics_dict(views["private"]; prefix = "k_")
        stems = ["kernel", "launches", "cache_control", "replay_mode",
            ("requested_" * String(c) for c in CACHE_CLASSES)..., "l1_hits_global_load", "l1_hits_local_load",
            "l2_read_sectors", "l2_write_sectors", "l2_atomic_sectors", "dram_read_bytes", "dram_write_bytes",
            "check_loads", "check_stores", "check_atomics"]
        @test sort!(collect(keys(d))) == sort!(["gpudiagnostics_schema"; ["k_caches_" * s for s in stems]])     # exactly the documented keys
        @test d["k_caches_requested_local_load"] == 993_248 && d["k_caches_l1_hits_local_load"] == 935_144 && d["k_caches_check_loads"] == -1
        @test d["k_caches_replay_mode"] == "kernel" && d["k_caches_kernel"] == views["private"].kernel
        @test all(v -> v isa Union{Int, String}, values(d))
        db = diagnostics_dict(bare)
        @test !any(k -> startswith(k, "caches_requested_") || startswith(k, "caches_check_"), keys(db)) && db["caches_l2_read_sectors"] == 4wN
        # a profile that labels accesses the classes cannot place: the requested split is unknown, not partial
        u = traffic["stream"]
        odd = MemoryTraffic(u.kernel, u.launches, u.executed, u.samples, u.accesses, u.memory, 5, u.line_info, u.ordinals)
        @test all(r -> ismissing(r.requested), cache_traffic(raw["cache_stream"]; traffic = odd).classes)
        # a counter one launch lacks: that field is missing
        mktempdir() do dir
            path = edited_raw(joinpath(dir, "na_ncu.csv")) do h, row
                [occursin("cache_stream", cell(h, row, "Kernel Name")) ? setcell(h, row, "dram__bytes_write.sum", "n/a") : row]
            end
            c = cache_traffic(cache_raw(path)["cache_stream"]; traffic = traffic["stream"])
            @test ismissing(c.dram_write_bytes) && c.dram_read_bytes == 4_196_864 && !haskey(diagnostics_dict(c), "caches_dram_write_bytes")
        end
    end

    @testset "which launches: the ordinals of the join" begin
        mktempdir() do dir
            # the export twice: the second block of each name is that kernel's second launch, with IDs 7 to 13 on the raw page
            twice = joinpath(dir, "twice_source.csv")
            write(twice, read(cfx("probe_source_sm90.csv"), String)^2)
            ics2 = hw_counter_instructions(twice)
            path = edited_raw(joinpath(dir, "twice_ncu.csv")) do h, row
                second = setcell(h, setcell(h, row, "ID", number(cell(h, row, "ID")) + 7), "dram__bytes_read.sum",
                    number(cell(h, row, "dram__bytes_read.sum")) + 1000)       # the second launch is told apart by its DRAM reads
                [row, second]
            end
            hs = cache_raw(path)
            m = cache_mix("stream")
            t2 = memory_traffic(m, [ics2[8]])            # the stream's second launch alone
            @test t2.ordinals == [2]
            c2 = cache_traffic(hs["cache_stream"]; traffic = t2)
            @test c2.dispatch_ids == [7] && c2.dram_read_bytes == 4_196_864 + 1000 && c2.launches == 1
            both = cache_traffic(hs["cache_stream"]; traffic = memory_traffic(m, ics2))
            @test both.dispatch_ids == [0, 7] && both.dram_read_bytes == 2 * 4_196_864 + 1000 && requested(both, :global_load) == 2 * 4wN
            @test both.checks == (; loads = 0, stores = 0, atomics = 0)
            # the first page has one launch of the name: the traffic of the second does not belong to it
            @test_throws "the two pages are not of one collection" cache_traffic(raw["cache_stream"]; traffic = t2)
        end
        # a traffic that does not know its launches, of another kernel, or joining one launch twice
        u = traffic["stream"]
        old = MemoryTraffic(u.kernel, u.launches, u.executed, u.samples, u.accesses, u.memory, u.unclassified, u.line_info)
        @test_throws "does not record which launches it joined" cache_traffic(raw["cache_stream"]; traffic = old)
        @test_throws "the traffic is of $(u.kernel), the counters of $(raw["cache_table"].kernel)" cache_traffic(raw["cache_table"]; traffic = u)
        @test_throws "more than once" cache_traffic(raw["cache_stream"]; traffic = memory_traffic(cache_mix("stream"), [ics[1], ics[1]]))
    end

    @testset "checks: an excess says the two pages do not tie" begin
        mktempdir() do dir
            # L2 reads above what the requested loads minus the L1 hits allow, and fewer atomic sectors than requested
            path = edited_raw(joinpath(dir, "odd_ncu.csv")) do h, row
                k = cell(h, row, "Kernel Name")
                occursin("cache_stream", k) && return [setcell(h, row, "lts__t_sectors_srcunit_tex_op_read.sum", 4wN + 10)]
                occursin("cache_red", k) && return [setcell(h, row, "lts__t_sectors_srcunit_tex_op_red.sum", 4wN - 3)]
                return [row]
            end
            hs = cache_raw(path)
            c = @test_logs (:warn, r"10 more read sectors than the requested loads minus the L1 hits allow: the launches or passes of the two pages do not tie") cache_traffic(hs["cache_stream"]; traffic = traffic["stream"])
            @test c.checks.loads == 10 && occursin("ABOVE requested − L1 hits", text(c)) && occursin("do not tie", text(c))
            r = @test_logs (:warn, r"3 fewer atomic sectors than the atomics requested") cache_traffic(hs["cache_red"]; traffic = traffic["red"])
            @test r.checks.atomics == -3 && occursin("below requested", text(r))
        end
        # a deficit is no warning: stores that share sectors reach L2 as fewer writes
        @test_logs cache_traffic(raw["cache_pair_store"]; traffic = traffic["pair_store"])
        @test occursin("L2 writes 24,028 below requested (262,144)", text(views["pair_store"]))
        @test occursin("L2 reads 9,584 below requested − L1 hits (16,896)", text(views["table"]))
    end

    @testset "the three cache states of a collection" begin
        k = "cache_stream"
        alone = text(cache_traffic(cache_raw(; cache_control = :all, replay_mode = :kernel)[k]; traffic = traffic["stream"]))
        @test occursin("the kernel alone, from empty caches (kernel replay, cache_control = :all)", alone)
        step = cache_traffic(cache_raw(; cache_control = "none", replay_mode = "application")[k]; traffic = traffic["stream"])
        @test occursin("the kernel inside its step", text(step)) && (step.cache_control, step.replay_mode) == ("none", "application")
        bad = @test_logs (:warn, r"kernel replay without cache control") cache_traffic(cache_raw(; cache_control = "none", replay_mode = "kernel")[k])
        @test occursin("the passes started from different cache states", text(bad))
        # no provenance: unknown, not the default
        unknown = cache_traffic(cache_raw()[k])
        @test ismissing(unknown.cache_control) && ismissing(unknown.replay_mode) && occursin("unknown", text(unknown))
        @test !haskey(diagnostics_dict(unknown), "caches_cache_control")
        @test occursin("CacheTraffic(gpu_cache_stream_: 1 launch, L2 from L1 131,072 read / 131,072 write / 0 atomic sectors, DRAM 4.0 MiB read / 0 B written, kernel replay, :all)",
            sprint(show, views["stream"]))
    end

    @testset "what the view refuses" begin
        # AMD collections have no such counters; a collection without the :caches preset neither; scaled units are not read as base units
        amd = first(hw_counter_kernels(joinpath(@__DIR__, "fixtures", "rocprof", "sq2_counter_collection.csv")))
        @test_throws "Nsight Compute's" cache_traffic(amd)
        plain = hw_counter_kernels(joinpath(@__DIR__, "fixtures", "traffic", "probe_raw_sm90.csv"))
        @test_throws "none of the :caches counters" cache_traffic(first(plain))
        mktempdir() do dir
            lines = readlines(cfx("probe_raw_sm90.csv"))
            lines[2] = replace(lines[2], r"byte$" => "Kbyte")
            path = joinpath(dir, "scaled_ncu.csv")
            write(path, join(lines, "\n") * "\n")
            @test_throws "export the raw page with `--print-units base`" cache_traffic(cache_raw(path)["cache_stream"])
        end
    end
end
