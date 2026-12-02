# CUDA-only section of runtests.jl (uses its `backend`): the per-kernel cache view on the kernels of
# cache_probe.jl, whose answers are written there before any run. The static assertions are about what the
# compiler made of these kernels (a reduction, an atomic with return, a generic load); they held with CUDA.jl
# 6.5.1 on sm_80 and sm_90, and another compiler version may emit other forms.
#
# L2 and DRAM counters count the whole device, and the machines these tests run on are shared. The measured half
# runs only when Nsight Compute is found and NVML lists no compute process on the device but this one; NVML's list
# of compute processes is then read every 0.2 s during the collection, and the assertions are skipped when a process
# other than this one and the probe's appeared. That establishes less than exclusive use: a process whose context
# lives between two reads is not seen, nor is work of other engines (display, copies) that uses L2 and DRAM. Skips
# are `@test_skip` with the reason logged as counts, never process names, paths or profiler output.
include(joinpath(@__DIR__, "cache_probe.jl"))
using CUDA: NVML

_cache_device() = NVML.Device(CUDA.uuid(CUDA.device()))
_cache_pids() = Set{Int}(keys(NVML.compute_processes(_cache_device())))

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
    if !st.available || counters_refused()
        @info "cache view: Nsight Compute not found or refused, skipping the measured half" COUNTER_ACCESS.detail
        @test_skip st.available && !counters_refused()
    else
        pids = _cache_pids()
        visible = getpid() in pids                       # without this NVML cannot tell an idle device from a blind read
        others = length(setdiff(pids, [getpid()]))
        if !visible || others > 0
            @info "cache view: skipping the measured half" this_process_listed = visible other_processes = others
            @test_skip visible && others == 0
        else
            dir = mktempdir()
            pidfile = joinpath(dir, "probe.pid")
            probe = joinpath(@__DIR__, "cache_probe.jl")
            workload = `$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) $probe`
            opts = (; set = (:traffic, :caches), dir, name = "caches", executable = exe, profile_from_start = false)
            cmd = hw_counter_command(backend, workload; opts...)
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
            foreign = length(setdiff(seen, [getpid(); something(probe_pid, Int[])]))
            ncu_log = joinpath(dir, "caches_ncu.csv")
            busy_driver = isfile(ncu_log) && occursin("driver resource was unavailable", read(ncu_log, String))
            probe_seen = probe_pid !== nothing && probe_pid in seen
            if busy_driver
                @info "cache view: skipping the measured half: another profiling session held the driver's counters"
                @test_skip !busy_driver
            elseif !ok
                @test ok           # a collection that failed for another reason is a failure, not a skip
            elseif foreign > 0 || !probe_seen
                @info "cache view: skipping the assertions" other_processes_during_collection = foreign probe_process_seen = probe_seen
                @test_skip foreign == 0 && probe_seen
            else
                @test ok
                source = joinpath(dir, "caches_source.csv")
                @test success(hw_counter_source_command(dir; name = "caches", output = source, executable = st.executable))
                ics = hw_counter_instructions(source)
                @test length(ics) == length(launches) && all(ic -> ic.ordinals == [1], ics)
                prov = hw_counter_provenance(backend; opts...)       # the same keywords: what the command passed
                @test (prov["counter_set"], prov["cache_control"], prov["replay_mode"]) == ("traffic+caches", "all", "kernel")
                raw = Dict(kernel_name_stem(h.kernel) => h for h in hw_counter_kernels(dir; name = "caches", provenance = prov))
                @info "cache view: (:traffic, :caches)" passes = sort!(unique(get(h.provenance, "passes", missing) for h in values(raw)))
                traffic = Dict(k => memory_traffic(m, ics) for (k, m) in mixes)
                views = Dict(k => cache_traffic(raw[k]; traffic = t) for (k, t) in traffic)

                # every kernel: the checks hold, the launches are tied by their executed counts, and nothing is unknown
                wN = 2^20 ÷ 32
                req(v, c) = only(r.requested for r in v.classes if r.class === c)
                hits(v, c) = only(r.l1_hits for r in v.classes if r.class === c)
                for (k, v) in views
                    @test v.launches == 1 && v.dispatch_ids == [only(raw[k].dispatches).id] && raw[k].provenance["counter_set"] == "traffic+caches"
                    @test v.checks.loads <= 0 && v.checks.stores <= 0 && v.checks.atomics == 0 && v.tie === :executed
                    @test all(r -> !ismissing(r.requested), v.classes) && !ismissing(v.dram_read_bytes) && !ismissing(v.l2_read_sectors)
                end
                # stream: 4 sectors per warp each way, no L1 hit, L2 receives exactly that, DRAM reads the 4 MiB of x once
                s = views["cache_stream"]
                @test (req(s, :global_load), req(s, :global_store), hits(s, :global_load)) == (4wN, 4wN, 0)
                @test (s.l2_read_sectors, s.l2_write_sectors, s.checks.loads, s.checks.stores) == (4wN, 4wN, 0, 0)
                @test 1.0 <= s.dram_read_bytes / (32 * 4wN) <= 1.05            # from empty caches; 5 % for other traffic of the device
                # table: 2N threads read a 4 KiB table; L1 serves at least 80 %; from empty caches DRAM reads the table at least
                # once and far less than the 8 MiB requested
                tb = views["cache_table"]
                @test req(tb, :global_load) == 8wN && hits(tb, :global_load) >= 0.8 * 8wN && 4096 <= tb.dram_read_bytes < 2^20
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
end
