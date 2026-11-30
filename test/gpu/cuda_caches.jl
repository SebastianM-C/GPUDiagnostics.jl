# CUDA-only section of runtests.jl (uses its `backend`): the per-kernel cache view on the kernels of
# cache_probe.jl, whose answers are written there before any run. L2 and DRAM counters count the whole
# device, and the machines these tests run on are shared: the measured half runs only when no other process
# has a context on the device (read through NVML before the collection and every 0.2 s during it), and its
# assertions are skipped, with the reason, when another process showed up. It is also skipped without
# Nsight Compute and when another profiling session holds the driver's counters.
include(joinpath(@__DIR__, "cache_probe.jl"))
using CUDA: NVML

_cache_device() = NVML.Device(CUDA.uuid(CUDA.device()))
_cache_pids() = Set{Int}(keys(NVML.compute_processes(_cache_device())))
_cache_command(pid) = (f = "/proc/$pid/comm"; isfile(f) ? strip(read(f, String)) : "?")

@testset "cache view (measured half skipped without Nsight Compute or on a shared device)" begin
    launches = cache_launches(backend)
    launch_all() = foreach(l -> (last(l)(); KernelAbstractions.synchronize(backend)), launches)
    launch_all()
    cks = compiled_kernels(launch_all, backend; pattern = r"cache_")
    stem(name) = replace(name, r"^#?(gpu_)?" => "", r"[^A-Za-z0-9_]" => "")
    mixes = Dict(stem(ck.name) => kernel_instruction_mix(backend, ck; ir = false) for ck in cks)
    @test sort!(collect(keys(mixes))) == sort!(first.(launches))
    # what the listings say before anything is measured: a generic load, a reduction and an atomic with return
    @test any(a -> a.space === :generic && a.op === :load, mixes["cache_generic"].accesses)
    @test any(a -> startswith(a.opcode, "RED"), mixes["cache_red"].accesses) && any(a -> startswith(a.opcode, "ATOMG"), mixes["cache_atom"].accesses)

    exe = get(ENV, "GPUDIAGNOSTICS_COUNTER_TOOL", nothing)
    st = hw_counter_status(backend; executable = exe)
    pids = _cache_pids()
    before = setdiff(pids, [getpid()])
    if !st.available
        @info "cache view: Nsight Compute not found, skipping the measured half"
    elseif !(getpid() in pids)
        @info "cache view: SKIPPED the measured half: NVML does not list this process on the device, so the guard cannot see the device's processes"
    elseif !isempty(before)
        @info "cache view: SKIPPED the measured half: other processes have a context on the device, and L2 and DRAM counters count the whole device" pids = [(p, _cache_command(p)) for p in before]
    else
        dir = mktempdir()
        pidfile = joinpath(dir, "probe.pid")
        probe = joinpath(@__DIR__, "cache_probe.jl")
        workload = `$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) $probe`
        cmd = hw_counter_command(backend, workload; set = (:traffic, :caches), dir, name = "caches", executable = exe, profile_from_start = false)
        log = joinpath(dir, "caches.log")
        seen = Set{Int}()
        running = Ref(true)
        watcher = @async while running[]
            union!(seen, _cache_pids())
            sleep(0.2)
        end
        # the workload inherits ENV (GPUDIAGNOSTICS_GPU included); the pid file tells the probe's process from others
        ok = withenv("GPUDIAGNOSTICS_CACHE_PID" => pidfile) do
            success(pipeline(ignorestatus(cmd); stdout = log, stderr = log))
        end
        running[] = false
        wait(watcher)
        probe_pid = isfile(pidfile) ? parse(Int, strip(read(pidfile, String))) : nothing
        own = [getpid(); something(probe_pid, Int[])]
        foreign = setdiff(seen, own)
        ncu_log = joinpath(dir, "caches_ncu.csv")
        busy_driver = isfile(ncu_log) && occursin("driver resource was unavailable", read(ncu_log, String))
        if busy_driver
            @info "cache view: SKIPPED the measured half: another profiling session held the driver's counters" log = readlines(ncu_log)[max(1, end - 3):end]
        elseif !ok
            # a collection that failed for another reason is a failure, not a skip
            foreach(l -> println(stderr, "  | ", l), readlines(log)[max(1, end - 15):end])
            @test ok
        elseif !isempty(foreign)
            @info "cache view: SKIPPED the assertions: other processes had a context on the device during the collection" pids = [(p, _cache_command(p)) for p in foreign]
        elseif probe_pid === nothing || !(probe_pid in seen)
            @info "cache view: SKIPPED the assertions: the guard did not see the probe's process on the device, so it cannot tell whether others were there" probe_pid
        else
            @test ok
            source = joinpath(dir, "caches_source.csv")
            @test success(hw_counter_source_command(dir; name = "caches", output = source, executable = st.executable))
            ics = hw_counter_instructions(source)
            @test length(ics) == length(launches) && all(ic -> ic.ordinals == [1], ics)
            prov = Dict("counter_set" => (:traffic, :caches), "cache_control" => "all", "replay_mode" => "kernel")
            raw = Dict(kernel_name_stem(h.kernel) => h for h in hw_counter_kernels(dir; name = "caches", provenance = prov))
            @info "cache view: (:traffic, :caches)" passes = get(first(values(raw)).provenance, "passes", missing)
            traffic = Dict(k => memory_traffic(m, ics) for (k, m) in mixes)
            views = Dict(k => cache_traffic(raw[k]; traffic = t) for (k, t) in traffic)

            # every kernel: the checks hold, and none is missing (both pages are of this collection)
            wN = 2^20 ÷ 32
            req(v, c) = only(r.requested for r in v.classes if r.class === c)
            hits(v, c) = only(r.l1_hits for r in v.classes if r.class === c)
            for (k, v) in views
                @test v.launches == 1 && v.dispatch_ids == [only(raw[k].dispatches).id] && raw[k].provenance["counter_set"] == "traffic+caches"
                @test v.checks.loads <= 0 && v.checks.stores <= 0 && v.checks.atomics == 0
                @test all(r -> !ismissing(r.requested), v.classes) && !ismissing(v.dram_read_bytes) && !ismissing(v.l2_read_sectors)
            end
            # stream: 4 sectors per warp each way, no L1 hit, L2 receives exactly that, DRAM reads the 4 MiB of x once
            s = views["cache_stream"]
            @test (req(s, :global_load), req(s, :global_store), hits(s, :global_load)) == (4wN, 4wN, 0)
            @test (s.l2_read_sectors, s.l2_write_sectors, s.checks.loads, s.checks.stores) == (4wN, 4wN, 0, 0)
            @test 1.0 <= s.dram_read_bytes / (32 * 4wN) <= 1.05            # from empty caches; 5 % for other traffic of the device
            # table: 2N threads read a 4 KiB table; L1 serves at least 80 %, DRAM reads far less than the 8 MiB requested
            tb = views["cache_table"]
            @test req(tb, :global_load) == 8wN && hits(tb, :global_load) >= 0.8 * 8wN && tb.dram_read_bytes < 2^20
            # private array: most local loads hit L1; every store sector reaches L2
            p = views["cache_private"]
            @test req(p, :local_load) > 0 && hits(p, :local_load) >= 0.5 * req(p, :local_load) && req(p, :local_store) > 0 && p.checks.stores == 0
            # a reduction and an atomic: in the global-atomic class, received by L2 one for one
            r, a = views["cache_red"], views["cache_atom"]
            @test (req(r, :global_atomic), r.l2_atomic_sectors) == (4wN, 4wN)
            @test (req(a, :global_atomic), req(a, :global_store), a.l2_atomic_sectors, a.checks.stores) == (4wN, 4wN, 4wN, 0)
            # the generic load went to global memory: global-load class
            g = views["cache_generic"]
            @test req(g, :global_load) == 4wN && any(m -> m.access.space === :generic && m.space === :global && m.access.op === :load, traffic["cache_generic"].accesses)
            # two warps write the two halves of each of 4wN sectors, 8wN requested: L2 receives at least the distinct sectors,
            # at most the requested ones
            ps = views["cache_pair_store"]
            @test req(ps, :global_store) == 8wN && 4wN <= ps.l2_write_sectors <= 8wN
            # the report layer
            d = diagnostics_dict(s; prefix = "k_")
            @test d["k_caches_requested_global_load"] == 4wN && d["k_caches_check_loads"] == 0 && d["k_caches_cache_control"] == "all"
            @test occursin("the kernel alone, from empty caches", sprint(show, MIME"text/plain"(), s))
            @info "cache view:\n" * join((sprint(show, views[k]) for k in sort!(collect(keys(views)))), "\n")
        end
    end
end
