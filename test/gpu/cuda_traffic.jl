# CUDA-only section of runtests.jl (uses its `backend`): memory traffic per instruction, on the
# calibration kernels of traffic_probe.jl. The static half runs on every NVIDIA GPU; the measured half
# runs the probe under Nsight Compute in a second process and is skipped (not failed) without it.
# Some assertions are about what the compiler did with these kernels (every local access of the wide
# kernel a tagged spill, 16 local stores per warp for the aggregate): they held on sm_80 and sm_90 with
# the CUDA.jl of the captures, and another compiler version may place spills or stores differently.
include(joinpath(@__DIR__, "traffic_probe.jl"))

@testset "memory traffic per instruction (measured half skipped without Nsight Compute)" begin
    launches = traffic_launches(backend)
    launch_all() = foreach(l -> (last(l)(); KernelAbstractions.synchronize(backend)), launches)
    launch_all()
    cks = compiled_kernels(launch_all, backend; pattern = r"traffic_")
    stem(name) = replace(name, r"^#?(gpu_)?" => "", r"[^A-Za-z0-9_]" => "")
    mixes = Dict(stem(ck.name) => kernel_instruction_mix(backend, ck; ir = false) for ck in cks)
    @test sort!(collect(keys(mixes))) == sort!(first.(launches))
    # what the listings say before anything is measured
    capped = filter(a -> a.space === :local, mixes["traffic_spill"].accesses)
    @test !isempty(capped) && all(a -> a.spill, capped)
    @test mixes["traffic_wide"].memory.spill_load > 0 && mixes["traffic_private"].memory.spill_load == 0
    @test any(a -> a.space === :generic && startswith(a.function_name, "julia_traffic_callee"), mixes["traffic_call"].accesses)

    exe = get(ENV, "GPUDIAGNOSTICS_COUNTER_TOOL", nothing)
    st = hw_counter_status(backend; executable = exe)
    if !st.available || counters_refused()
        @info "memory traffic: Nsight Compute not found or refused, skipping the measured half" COUNTER_ACCESS.detail
    else
        dir = mktempdir()
        probe = joinpath(@__DIR__, "traffic_probe.jl")
        workload = `$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) $probe`
        cmd = hw_counter_command(backend, workload; set = :traffic, dir, name = "traffic", executable = exe, profile_from_start = false)
        log = joinpath(dir, "traffic.log")
        ok = success(pipeline(ignorestatus(cmd); stdout = log, stderr = log))
        ok || foreach(l -> println(stderr, "  | ", l), readlines(log)[max(1, end - 15):end])
        @test ok
        source = joinpath(dir, "traffic_source.csv")
        @test success(hw_counter_source_command(dir; name = "traffic", output = source, executable = st.executable))   # .ncu-rep or .ncu-repz
        ics = hw_counter_instructions(source)
        @test length(ics) == length(launches) && all(ic -> ic.launches == 1, ics)
        totals = Dict(kernel_name_stem(h.kernel) => h for h in hw_counter_kernels(dir; name = "traffic"))
        @info "traffic preset" passes = get(first(values(totals)).provenance, "passes", missing) metrics = first(ics).counters

        # This process's listing joined with the other process's profile, as the docstring of
        # `memory_traffic` has it. Against the kernel-level counters of the same collection: executed
        # instructions, local and global loads and stores, tagged spills (the counter also counts spills to
        # shared memory; these kernels have no shared and no atomic access).
        traffic = Dict(k => memory_traffic(m, ics) for (k, m) in mixes)
        for (k, t) in traffic
            total(n) = Int(only(totals[k][n]))
            @test t.executed == total("smsp__inst_executed.sum") && t.unclassified == 0
            @test t.memory.spill_load + t.memory.spill_store == total("sass__inst_executed_register_spilling")
            @test (t.memory.local_load, t.memory.local_store) ==
                (total("smsp__sass_inst_executed_op_local_ld.sum"), total("smsp__sass_inst_executed_op_local_st.sum"))
            @test (t.memory.global_load, t.memory.global_store) ==
                (total("smsp__sass_inst_executed_op_global_ld.sum"), total("smsp__sass_inst_executed_op_global_st.sum"))
        end

        # the calibration answers (traffic_probe.jl lists them): N ÷ 32 warps for the first three, M ÷ 32 for the others
        wN, wM = 2^20 ÷ 32, 2^16 ÷ 32
        ran(t) = filter(a -> a.executed > 0, t.accesses)
        u = traffic["traffic_unit"]
        @test (u.memory.global_load, u.memory.global_store, u.memory.local_load + u.memory.local_store) == (2wN, wN, 0)
        @test all(a -> a.sectors == a.sectors_ideal == 4wN, ran(u))                    # unit stride: 4 sectors per warp
        s = only(filter(a -> a.access.op === :load, ran(traffic["traffic_stride"])))
        @test (s.executed, s.sectors, s.sectors_ideal) == (wN, 32wN, 4wN)               # every thread in its own sector
        g = sort!([a.sectors for a in ran(traffic["traffic_gather"]) if a.access.op === :load])
        @test g[1] == 4wN && 31wN < g[2] <= 32wN                                        # the index is coalesced, the gather is not
        @test traffic["traffic_gather"].memory.global_load == 2wN
        p = traffic["traffic_private"]
        @test p.memory.local_load == 16wM && p.memory.spill_load + p.memory.spill_store == 0 && p.memory.local_generic_load == 0
        c = traffic["traffic_call"]
        @test c.memory.local_generic_load == wM && c.memory.local_store == 16wM && c.memory.spill_load + c.memory.spill_store == 0
        for k in ("traffic_wide", "traffic_spill")
            t = traffic[k]
            @test t.memory.spill_load + t.memory.spill_store == t.memory.local_load + t.memory.local_store > 0
        end
        # per source line: the private array's read is the top local site of its kernel by sectors
        rows = memory_sites(p; functions = !is_exception_helper)
        @test occursin("traffic_probe.jl", first(rows).site) && first(rows).loads == 16wM && first(rows).local_sectors > 16wM * 16
        @info "measured sites" private = [(basename(r.site), r.executed, r.local_sectors) for r in rows] wide_share = (traffic["traffic_wide"].memory.spill_load + traffic["traffic_wide"].memory.spill_store) / traffic["traffic_wide"].executed
    end
end
