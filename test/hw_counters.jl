using Test, GPUDiagnostics
import Statistics

# A listing summary with line `i` of its code rewritten by `f`: not the profiled code any more.
function edit_code(f, m, i)
    lines = split(m.code, '\n')
    lines[i] = f(lines[i])
    return (; vendor = m.vendor, total = m.total, accesses = m.accesses, code = join(lines, '\n'))
end

# A source page (the export `hw_counter_instructions` reads) of one kernel per `(name, rows)`, a row
# being `(address, text, cells...)` under the columns `cols`.
function source_page(path, blocks; cols = ("inst_executed", "memory_type", "thread_inst_executed_true"))
    open(path, "w") do io
        for (name, rows) in blocks
            println(io, "\"Kernel Name\",\"", name, "\",")
            println(io, join(("\"$c\"" for c in ("Address", "Source", cols...)), ","))
            foreach(r -> println(io, join(("\"$c\"" for c in r), ",")), rows)
        end
    end
    return path
end
# The listing nvdisasm would print for `(offset, text)` or `(offset, text, line)` instructions, as
# `instruction_mix` reads it; `line` files the instruction under /example/k.jl:line.
sass_listing(rows) = ".text.k:\n" * join((string(length(r) > 2 ? "\t//## File \"/example/k.jl\", line $(r[3])\n" : "",
    "        /*", string(r[1]; base = 16, pad = 4), "*/                   ", r[2], " ;") for r in rows), "\n") * "\n"

struct CounterTestBackend{C <: HWCounterCollector} <: GPUDiagnostics.KA.Backend end
GPUDiagnostics.supports(::CounterTestBackend, ::Val{:hw_counters}) = true
GPUDiagnostics.backend_counter_collector(::CounterTestBackend{C}) where {C} = C()

# Records what `hw_counter_window` does to the profiling range; the device is task-local, as in CUDA.jl.
struct WindowBackend <: GPUDiagnostics.KA.Backend
    log::Vector{Any}
    fail::Base.RefValue{Symbol}           # the hook that throws
    gates::Dict{Int, Base.Event}          # device => event its range waits for before it opens
end
WindowBackend() = WindowBackend([], Ref(:none), Dict())
struct OtherWindowBackend <: GPUDiagnostics.KA.Backend
    inner::WindowBackend
end
const _Windowed = Union{WindowBackend, OtherWindowBackend}
_window_log(b::WindowBackend) = b
_window_log(b::OtherWindowBackend) = b.inner
GPUDiagnostics.supports(::_Windowed, ::Union{Val{:counter_window}, Val{:devices}}) = true
GPUDiagnostics.gpu_device(::_Windowed) = get(task_local_storage(), :window_device, 1)
GPUDiagnostics.gpu_device!(b::_Windowed, i::Integer) = (p = gpu_device(b); task_local_storage(:window_device, Int(i)); p)
GPUDiagnostics.KA.synchronize(b::_Windowed) = (push!(_window_log(b).log, :sync); nothing)
function GPUDiagnostics.backend_counter_window_start(b::_Windowed)
    w = _window_log(b)
    w.fail[] === :start && error("no range")
    haskey(w.gates, gpu_device(b)) && wait(w.gates[gpu_device(b)])
    sleep(0.02)   # another task may try to open a window meanwhile
    push!(w.log, (:start, gpu_device(b)))
    return nothing
end
function GPUDiagnostics.backend_counter_window_stop(b::_Windowed)
    w = _window_log(b)
    push!(w.log, (:stop, gpu_device(b)))
    w.fail[] === :stop && error("range not closed")
    return nothing
end
# A regression must fail, not hang the suite.
_finished(ts...) = timedwait(() -> all(istaskdone, ts), 20) === :ok && all(!istaskfailed, ts)

@testset "hardware counters" begin
    fx = joinpath(@__DIR__, "fixtures", "rocprof")
    slots = 401 * 401 * 1666
    @test_throws ArgumentError hw_counters(fx)
    @test_throws ArgumentError hw_counters(fx; name = "sq2")
    @test_throws ArgumentError hw_counters(fx; name = "missing")
    @test_throws ArgumentError hw_counters(fx; name = "sq2", kernel = "absent")
    @test_throws ArgumentError hw_counters(fx; name = "sq2", kernel = "forindices", slots = 0)
    @test_throws ArgumentError hw_counters(fx; name = "sq2", kernel = "forindices", slots = [1, 2])
    @test_throws ArgumentError hw_counters(fx; name = "sq2", kernel = "forindices", required_metrics = ["absent"])
    h = hw_counters(fx; name = "sq2", kernel = "forindices", slots,
        provenance = Dict("tool_version" => "1.1.0", "hostname" => "excluded", "command" => "excluded"))
    @test h isa HWCounters && h.vendor === :amd && h.tool === :rocprofv3 && length(h) == 3
    @test [d.id for d in h.dispatches] == [2, 3, 4]
    @test h["GRBM_GUI_ACTIVE"] == [575399494.0, 570161410.0, 537860558.0]
    @test h["SQ_INSTS_VMEM_RD"] == [365118475.0, 365365297.0, 364581971.0]
    @test [d.duration_s for d in h.dispatches] ≈ [0.040019311, 0.039977577, 0.040177312]
    @test all(d -> d.device["n_cu"] == 304 && d.device["n_xcd"] == 8, h.dispatches)
    @test all(d -> d.resources["vgpr_count"] == 64 && d.resources["scratch_bytes"] == 92, h.dispatches)
    @test all(ismissing, values(h.units))
    @test h.provenance == Dict("tool_version" => "1.1.0")
    @test Set(keys(h)) == Set(COUNTER_SETS[:amd][:issue].metrics)
    @test_throws KeyError h["unknown"]
    derived = hw_counter_derived(h)
    @test derived["amd_insts_per_slot_vmem_rd"] ≈ h["SQ_INSTS_VMEM_RD"] .* 64 ./ slots
    @test derived["amd_active_clock_GHz"] ≈ h["GRBM_GUI_ACTIVE"] ./ 8 ./ [d.duration_s for d in h.dispatches] ./ 1e9
    @test !haskey(derived, "clock_GHz") # different averaging windows are not silently unified
    s = hw_counter_summary(h)
    @test s["raw_GRBM_GUI_ACTIVE_median"] == 570161410
    @test s["derived_amd_insts_per_slot_vmem_rd_median"] ≈ Statistics.median(derived["amd_insts_per_slot_vmem_rd"])
    @test s["dispatch_s_samples"] == 3 && s["resources_vgpr_count"] == 64
    @test s["collection_tool_version"] == "1.1.0" && !haskey(s, "collection_hostname")
    dd = diagnostics_dict(h; prefix = "hw_")
    @test dd["gpudiagnostics_schema"] == GPUDIAGNOSTICS_SCHEMA
    @test dd["hw_raw_GRBM_GUI_ACTIVE_median"] == 570161410
    @test all(k -> k == "gpudiagnostics_schema" || startswith(k, "hw_"), keys(dd))
    @test occursin("rocprofv3", sprint(show, h))
    varied = hw_counters(fx; name = "sq2", kernel = "forindices", slots = [slots, 2slots, slots])
    @test hw_counter_derived(varied)["amd_insts_per_slot_vmem_rd"][2] ≈ derived["amd_insts_per_slot_vmem_rd"][2] / 2
    @test !haskey(hw_counter_summary(varied), "slots")

    # rocprofv3 1.4 (ROCm 10.1) on a two-socket MI350X host: `Agent 2` is the GPU's
    # Logical_Node_Id; its Node_Id is 4 (the CPUs take 0 and 1)
    m350 = hw_counters(fx; name = "mi350x")
    d350 = first(m350.dispatches).device
    @test d350["architecture"] == "gfx950" && d350["wave_size"] == 64 && d350["n_cu"] == 256 && d350["n_xcd"] == 8
    @test m350["SQ_WAVES"] == [64.0, 64.0, 64.0]

    l1 = hw_counters(fx; name = "c2a")
    e = hw_counter_derived(l1)
    @test e["amd_td_busy"] ≈ l1["TD_TD_BUSY_sum"] ./ (l1["GRBM_GUI_ACTIVE"] ./ 8 .* 304)
    @test e["amd_l1_miss"] ≈ l1["TCP_TCC_READ_REQ_sum"] ./ l1["TCP_TOTAL_CACHE_ACCESSES_sum"]
    w0 = hw_counters(fx; name = "sq1")
    @test all(ismissing, hw_counter_derived(w0)["amd_resident_waves"])
    devid = first(w0.dispatches).device_id
    override = Dict(devid => Dict("architecture" => "gfx942", "n_cu" => 304, "n_xcd" => 8,
        "wave_size" => 64, "max_waves_per_cu" => 32, "n_se" => 32))
    w = hw_counters(fx; name = "sq1", device_overrides = override)
    e = hw_counter_derived(w)
    @test e["amd_resident_waves"] ≈ 4 .* w["SQ_WAVE_CYCLES"] ./ (w["GRBM_GUI_ACTIVE"] ./ 8)
    @test e["amd_elapsed_occupancy"] ≈ e["amd_resident_waves"] ./ 304 ./ 32
    @test e["amd_wave_wait_frac"] ≈ w["SQ_WAIT_ANY"] ./ w["SQ_WAVE_CYCLES"]
    @test !haskey(e, "achieved_occupancy")
    @test all(d -> d.device["sq_cycle_unit"] == 4, h.dispatches)   # gfx942 agent info → CDNA quad-cycles
    @test s["device_sq_cycle_unit"] == 4 && s["device_sq_instances"] == 32 && s["device_architecture"] == "gfx942"
    override[devid]["architecture"] = "gfx1100"   # RDNA: AMD's OccupancyPercent uses 100·, not 400·
    e1 = hw_counter_derived(hw_counters(fx; name = "sq1", device_overrides = override))
    @test e1["amd_resident_waves"] ≈ e["amd_resident_waves"] ./ 4 && e1["amd_wave_cycles"] ≈ e["amd_wave_cycles"] ./ 4
    @test e1["amd_active_clock_GHz"] ≈ e["amd_active_clock_GHz"]   # unit-independent
    @test e1["amd_sq_busy"] ≈ e["amd_sq_busy"] .* 32 ./ 152        # SQ_BUSY_CYCLES: per SE (32) on CDNA, per WGP (304 ÷ 2) on RDNA
    override[devid]["architecture"] = "gfx908"    # not in the table → the SQ unit is unknown, the rest stands
    e2 = hw_counter_derived(hw_counters(fx; name = "sq1", device_overrides = override))
    @test all(ismissing, e2["amd_resident_waves"]) && all(ismissing, e2["amd_wave_cycles"]) && all(ismissing, e2["amd_sq_busy"])
    @test e2["amd_active_clock_GHz"] ≈ e["amd_active_clock_GHz"] && e2["amd_wave_wait_frac"] ≈ e["amd_wave_wait_frac"]
    override[devid]["sq_cycle_unit"] = 4          # ... unless the caller supplies them
    override[devid]["sq_instances"] = 32
    e3 = hw_counter_derived(hw_counters(fx; name = "sq1", device_overrides = override))
    @test e3["amd_resident_waves"] ≈ e["amd_resident_waves"] && e3["amd_sq_busy"] ≈ e["amd_sq_busy"]
    @test hw_counter_summary(hw_counters(fx; name = "sq1", device_overrides = override))["device_sq_instances"] == 32
    override[devid]["sq_cycle_unit"] = 0
    @test_throws ArgumentError hw_counters(fx; name = "sq1", device_overrides = override)

    @testset "gfx1100 capture: RDNA SQ layout" begin
        S = 262144 * 100000
        w = hw_counters(fx; name = "w7900", kernel = "fma_probe", slots = [262144 * 8, S, S])
        dev = first(w.dispatches).device
        @test dev["architecture"] == "gfx1100" && dev["wave_size"] == 32 && dev["n_cu"] == 96 && dev["n_xcd"] == 1
        @test dev["sq_cycle_unit"] == 1 && dev["sq_instances"] == 48   # per WGP, not per shader engine (6)
        d = hw_counter_derived(w)
        @test d["amd_insts_per_slot_valu"][2] ≈ 1.00012 rtol = 1e-4        # one v_fma_f64 per slot + 12 VALU per work-item
        @test d["amd_insts_per_slot_valu"][1] ≈ (8 + 12) / 8 rtol = 1e-3
        @test all(x -> 0.89 < x < 0.90, d["amd_sq_busy"][2:3])            # 6 shader engines would give 7.1
        @test all(x -> 1300 < x < 1400, d["amd_resident_waves"][2:3])     # ×4 would exceed the 3072 hardware maximum
        @test all(x -> x < 1, d["amd_elapsed_occupancy"]) && d["amd_waves_per_cu"][2] ≈ d["amd_resident_waves"][2] / 96
        @test all(x -> 1.02 < x < 1.04, d["amd_active_clock_GHz"][2:3])   # 959 MHz shader clock pinned by STABLE_STD; GRBM counts ~7 % faster
        @test w["SQ_WAVES"][1:2] == [8192, 8192] && w["SQ_WAVES"][3] == 116097   # the glitch stays visible in the raw data
        @test hw_counter_summary(w)["raw_SQ_WAVES_median"] == 8192
    end

    @testset "directory detection stops at the first header line" begin
        mktempdir() do dir
            cp(joinpath(fx, "w7900_counter_collection.csv"), joinpath(dir, "w7900_counter_collection.csv"))
            trace = joinpath(dir, "w7900_kernel_trace.csv")   # a large non-counter CSV next to the collection
            open(trace, "w") do io
                println(io, "\"Kind\",\"Agent_Id\",\"Dispatch_Id\",\"Kernel_Name\",\"Start_Timestamp\"")
                for i in 1:2000; println(io, "KERNEL_DISPATCH,Agent 1,", i, ",k,", i); end
            end
            @test length(hw_counters(dir)) == 3
            @test GPUDiagnostics._counter_csv_vendor(trace) === nothing
            # only the first non-log line is inspected: a header on the second line does not count
            write(joinpath(dir, "late.csv"), "not,a,header\n\"Dispatch_Id\",\"Counter_Name\"\n")
            @test GPUDiagnostics._counter_csv_vendor(joinpath(dir, "late.csv")) === nothing
            write(joinpath(dir, "x_ncu.csv"), "==PROF== Connected\n\n\"ID\",\"Kernel Name\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"\r\n")
            @test GPUDiagnostics._counter_csv_vendor(joinpath(dir, "x_ncu.csv")) === :nvidia
        end
    end

    @testset "dispatch identity and partial metadata" begin
        mktempdir() do dir
            path = joinpath(dir, "probe_counter_collection.csv")
            write(path, "Dispatch_Id,Process_Id,Agent_Id,Kernel_Name,Counter_Name,Counter_Value,Grid_Size\n" *
                "1,10,Agent 1,probe,SQ_WAVES,3,256\n1,11,Agent 2,probe,SQ_WAVES,4,512\n" *
                "2,11,Agent 2,probe,OTHER,0,512\n")
            h = hw_counters(path)
            @test length(h) == 3 && [d.process_id for d in h.dispatches] == [10, 11, 11]
            @test isequal(h["SQ_WAVES"], [3.0, 4.0, missing])
            @test all(d -> ismissing(d.duration_s), h.dispatches)
            @test !haskey(hw_counter_summary(h), "resources_grid_size")
            @test !haskey(hw_counter_summary(h), "dispatch_total_s")
            @test hw_counter_summary(h)["raw_SQ_WAVES_samples"] == 2
            open(path, "a") do io
                println(io, "1,10,Agent 1,probe,SQ_WAVES,5,256")
            end
            @test_throws ArgumentError hw_counters(path)
        end
    end

    @testset "NVIDIA long and wide CSV, units, missing values" begin
        mktempdir() do dir
            long = joinpath(dir, "probe_ncu.csv")
            write(long, "==PROF== Connected\n" *
                "\"ID\",\"Process ID\",\"Kernel Name\",\"Context\",\"Stream\",\"Device\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"\n" *
                "0,10,\"probe(a, b)\",1,7,0,gpu__time_duration.sum,nsecond,1000\n" *
                "0,10,\"probe(a, b)\",1,7,0,smsp__sass_thread_inst_executed_op_dfma_pred_on.sum,inst,\"1,024\"\n" *
                "0,10,\"probe(a, b)\",1,7,0,smsp__sass_thread_inst_executed_op_dadd_pred_on.sum,inst,128\n" *
                "0,10,\"probe(a, b)\",1,7,0,smsp__sass_thread_inst_executed_op_dmul_pred_on.sum,inst,64\n" *
                "0,10,\"probe(a, b)\",1,7,0,sm__warps_active.avg.pct_of_peak_sustained_active,%,50\n" *
                "1,10,\"probe(a, b)\",1,7,0,gpu__time_duration.sum,nsecond,2000\n" *
                "1,10,\"probe(a, b)\",1,7,0,smsp__sass_thread_inst_executed_op_dfma_pred_on.sum,inst,n/a\n")
            h = hw_counters(long; slots = [128, 256])
            @test length(h) == 2 && h.vendor === :nvidia && h.tool === :ncu
            @test [d.duration_s for d in h.dispatches] ≈ [1e-6, 2e-6]
            @test h.units["gpu__time_duration.sum"] == "nsecond"
            @test first(h.dispatches).queue_id == 7
            d = hw_counter_derived(h)
            @test isequal(d["insts_per_slot_fp64_fma"], [8.0, missing])
            @test d["fp64_flop_per_slot"][1] == 17.5
            @test isequal(d["nvidia_active_occupancy"], [0.5, missing])
            @test hw_counter_summary(h)["derived_insts_per_slot_fp64_fma_samples"] == 1
            @test_throws ArgumentError hw_counters(long; required_metrics = ["smsp__sass_thread_inst_executed_op_dfma_pred_on.sum"])
            # routed metadata keeps the counters' rules: no-value cells are missing, repeats must agree
            hdr = "\"ID\",\"Process ID\",\"Kernel Name\",\"Context\",\"Stream\",\"Device\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"\n"
            meta = joinpath(dir, "meta_ncu.csv")
            write(meta, hdr * "0,1,k,1,1,0,launch__grid_size,,n/a\n0,1,k,1,1,0,launch__block_size,,256\n" *
                "0,1,k,1,1,0,launch__registers_per_thread,register/thread,16\n0,1,k,1,1,0,gpu__time_duration.sum,ns,10\n")
            m = hw_counters(meta)
            @test ismissing(first(m.dispatches).resources["grid_size"]) && ismissing(first(m.dispatches).resources["grid_blocks"])
            @test first(m.dispatches).resources["workgroup_size"] == 256 && first(m.dispatches).resources["registers"] == 16
            open(meta, "a") do io; println(io, "0,1,k,1,1,0,launch__registers_per_thread,register/thread,32"); end
            @test_throws ArgumentError hw_counters(meta)
            # replay passes are provenance of the SELECTED kernel, not of the whole export
            two = joinpath(dir, "two_ncu.csv")
            write(two, hdr * "0,1,warm,1,1,0,profiler__replayer_passes,pass,1\n0,1,warm,1,1,0,gpu__time_duration.sum,ns,5\n" *
                "1,1,hot,1,1,0,profiler__replayer_passes,pass,3\n1,1,hot,1,1,0,gpu__time_duration.sum,ns,7\n")
            @test hw_counters(two; kernel = "hot").provenance["passes"] == 3
            @test hw_counters(two; kernel = "warm").provenance["passes"] == 1
            wide = joinpath(dir, "wide_ncu.csv")
            write(wide, "ID,Process ID,Kernel Name,Device,gpu__time_duration.sum,lts__t_sector_hit_rate.pct\n" *
                ",,,,usecond,%\n0,10,probe,0,2,75\n0,11,probe,1,3,0\n")
            w = hw_counters(:nvidia, wide)
            @test [d.duration_s for d in w.dispatches] ≈ [2e-6, 3e-6]
            @test hw_counter_derived(w)["nvidia_l2_sector_hit_rate"] == [0.75, 0]
            @test_throws ArgumentError hw_counters(dir)
            @test length(hw_counters(dir; name = "wide")) == 2
            open(wide, "a") do io
                println(io, "==ERROR== collection failed")
            end
            @test_throws ArgumentError hw_counters(wide)
            @test_throws ArgumentError GPUDiagnostics._counter_number("bad")
            @test GPUDiagnostics._counter_int("1750000000000000001") == 1750000000000000001
            @test ismissing(GPUDiagnostics._safe_ratio(1, 0))
            @test_throws ArgumentError GPUDiagnostics._csv_fields("\"unterminated")
        end
    end

    @testset "commands and discovery" begin
        # the ncu the command runs by default is the first of the search that exists, "ncu" when none does
        ncu = GPUDiagnostics._default_executable(NsightCompute())
        for (collector, tool, exe) in ((RocprofV3(), "rocprofv3", "rocprofv3"), (NsightCompute(), "ncu", ncu))
            backend = CounterTestBackend{typeof(collector)}()
            cmd = setenv(`julia run.jl`, ["TEST_KEY=2"]; dir = "/tmp")
            c = hw_counter_command(backend, cmd; dir = "out", name = "probe", timeout_s = nothing)
            @test c.exec[1:3] == ["/usr/bin/env", "$PROFILER_ENV=$tool", exe]
            @test hw_counter_command(collector, `true`; dir = "out", name = "probe").env === nothing   # ENV is not copied into the Cmd
            @test c.exec == hw_counter_command(collector, cmd; dir = "out", name = "probe", timeout_s = nothing).exec
            @test c.env == cmd.env && c.dir == cmd.dir
            st = hw_counter_status(backend; executable = "gpudiag_no_such_profiler")
            @test st.tool == Symbol(tool) && !st.available && ismissing(st.permitted)
            @test !hw_counters_available(backend; executable = "gpudiag_no_such_profiler")
            @test hw_counter_command(backend, cmd; dir = "out", name = "probe",
                executable = "/custom/profiler", timeout_s = nothing).exec[3] == "/custom/profiler"
        end
        # `env` would read such a path as an assignment; behind `timeout` it is an ordinary argument
        @test_throws ArgumentError hw_counter_command(NsightCompute(), `true`; dir = "out", name = "probe", executable = "/a=b/ncu", timeout_s = nothing)
        @test hw_counter_command(NsightCompute(), `true`; dir = "out", name = "probe", executable = "/a=b/ncu").exec[7] == "/a=b/ncu"
        @test GPUDiagnostics._marked(["ncu", "x"], NsightCompute(); windows = true) == ["ncu", "x"]
        # `env`: only the named variables enter the command, next to the marker, and the workload sees them
        build(env; kw...) = hw_counter_command(NsightCompute(), `true`; dir = "out", name = "probe", timeout_s = nothing, env, kw...)
        for env in (["A" => "1 2", "B" => 3], (; A = "1 2", B = 3), ("A" => "1 2", "B" => 3))
            c = build(env)
            @test c.exec[1:5] == ["/usr/bin/env", "$PROFILER_ENV=ncu", "A=1 2", "B=3", ncu] && c.env === nothing
        end
        @test build("A" => "x=y").exec[3] == "A=x=y" && build(Dict("A" => "1")).exec[3] == "A=1" && build(()).exec[3] == ncu
        for env in ("A=B" => "1", "" => "1", "-u" => "1", PROFILER_ENV => "x", "A" => nothing, "A" => missing, ["A=1"])
            @test_throws ArgumentError build(env)
        end
        @test_throws ArgumentError GPUDiagnostics._marked(["ncu"], NsightCompute(); env = ["A=1"], windows = true)
        @test hw_counter_provenance(NsightCompute(); set = :fp64, env = ("A" => "1",)) == hw_counter_provenance(NsightCompute(); set = :fp64)
        if Sys.islinux()   # run it, with a collector that only runs the workload; `env` wins over the inherited value
            mktempdir() do d
                exe = joinpath(d, "ncu"); write(exe, "#!/bin/sh\nwhile [ \"\$1\" != -- ]; do shift; done; shift; exec \"\$@\"\n"); chmod(exe, 0o755)
                work = `sh -c 'echo "$GPUDIAG_A,$GPUDIAG_B"'`
                withenv("GPUDIAG_A" => "old", "GPUDIAG_B" => "kept") do
                    @test readchomp(hw_counter_command(NsightCompute(), work; dir = d, name = "p", executable = exe, env = ("GPUDIAG_A" => "a b",))) == "a b,kept"
                end
            end
        end
        c = hw_counter_command(RocprofV3(), `julia run.jl`; set = :occupancy, dir = "out", name = "probe")
        @test c.exec[3:8] == ["timeout", "-k", "20", "600", "rocprofv3", "--kernel-trace"]
        @test c.exec[10:17] == COUNTER_SETS[:amd][:occupancy].metrics
        @test c.exec[end-2:end] == ["--", "julia", "run.jl"]
        cmd = setenv(`julia run.jl`, ["TEST_KEY=1"]; dir = "/tmp")
        c = hw_counter_command(NsightCompute(), cmd; set = :fp64, dir = "out space", name = "probe",
            kernel = r"probe.*", launch_skip = 1, launch_count = 2, timeout_s = nothing)
        @test c.env == ["TEST_KEY=1"] && c.dir == "/tmp"
        @test "out space/probe_ncu.csv" in c.exec && "regex:probe.*" in c.exec
        @test c.exec[findfirst(==("--clock-control"), c.exec) + 1] == "none"
        @test c.exec[findfirst(==("--launch-count"), c.exec) + 1] == "2"
        @test "--print-metric-name" ∉ c.exec # unsupported with --page raw
        @test c.exec[findfirst(==("--target-processes"), c.exec) + 1] == "application-only"
        call = hw_counter_command(NsightCompute(), cmd; dir = "out", name = "p", target_processes = :all, timeout_s = nothing)
        @test call.exec[findfirst(==("--target-processes"), call.exec) + 1] == "all"
        @test hw_counter_export_command("p.ncu-rep"; output = "p.csv").exec ==
            [ncu, "--import", "p.ncu-rep", "--csv", "--page", "raw", "--print-units", "base", "--log-file", "p.csv"]
        @test !hw_counters_available(GPUDiagnostics.KA.CPU())
        st = hw_counter_status(NsightCompute(); executable = "gpudiag_no_such_profiler")
        @test !st.available && ismissing(st.permitted) && ismissing(st.executable)
        @test st.searched == ["gpudiag_no_such_profiler"] && st.detail == ""
        # 0.9's constructor
        @test HWCounterAvailability(:ncu, missing, false, missing).searched == String[]
        # compared by content, `missing` fields included, as the 0.9 struct was
        st2 = hw_counter_status(NsightCompute(); executable = "gpudiag_no_such_profiler")
        @test st == st2 && isequal(st, st2) && hash(st) == hash(st2) && length(Set([st, st2])) == 1
        @test st != hw_counter_status(NsightCompute(); executable = "gpudiag_other_profiler")
        @test_throws "chosen by the check" hw_counter_permission(CounterTestBackend{NsightCompute}(); dir = "x")
        # without an executable: PATH, the CUDA toolkit, then the standalone installs, newest first
        mktempdir() do d
            for v in ("2025.4.1", "2026.3.1", "2025.10.0", "notes")
                mkpath(joinpath(d, v))
            end
            cs = withenv("CUDA_HOME" => joinpath(d, "cuda"), "CUDA_PATH" => nothing) do
                GPUDiagnostics._executable_candidates(NsightCompute())
            end
            @test cs[1:3] == ["ncu", joinpath(d, "cuda", "bin", "ncu"), "/usr/local/cuda/bin/ncu"]
            mkpath(joinpath(d, "2024.1.1.0"))
            vs = GPUDiagnostics._ncu_versions(d)
            @test vs == [joinpath(d, v, "ncu") for v in ("2026.3.1", "2025.10.0", "2025.4.1", "2024.1.1.0")]
            @test GPUDiagnostics._ncu_versions(joinpath(d, "absent")) == String[]
            # one found off PATH is what the status reports and the command runs
            exe = joinpath(d, "cuda", "bin", "ncu")
            mkpath(dirname(exe)); write(exe, "#!/bin/sh\n"); chmod(exe, 0o755)
            withenv("CUDA_HOME" => joinpath(d, "cuda"), "CUDA_PATH" => nothing, "PATH" => d) do
                st = hw_counter_status(NsightCompute())
                @test st.available && st.executable == exe && st.searched[1:2] == ["ncu", exe]
                @test hw_counter_command(NsightCompute(), `true`; dir = "o", name = "p", timeout_s = nothing).exec[3] == exe
                @test hw_counter_export_command("p.ncu-rep"; output = "p.csv").exec[1] == exe
            end
        end
        # the permission check runs nothing for a backend without a collector
        p = hw_counter_permission(GPUDiagnostics.KA.CPU())
        @test p isa HWCounterAvailability && ismissing(p.permitted) && occursin("no counter collector", p.detail)
        p = hw_counter_permission(CounterTestBackend{NsightCompute}(); executable = "gpudiag_no_such_profiler")
        @test ismissing(p.permitted) && occursin("no ncu found", p.detail)
        # what the collection gives decides it; a stand-in ncu writes to its --log-file what the real one would
        if Sys.isunix()
            mktempdir() do d
                fake(body) = (exe = joinpath(d, "ncu_$(hash(body))"); write(exe, "#!/bin/sh\n" * body * "\n"); chmod(exe, 0o755); exe)
                log_to = """while [ "\$1" != "--log-file" ]; do shift; done; log="\$2"; """
                fixture = joinpath(@__DIR__, "fixtures", "ncu", "fp64_ncu.csv")
                b = CounterTestBackend{NsightCompute}()
                refused = fake(log_to * """echo '==ERROR== ERR_NVGPUCTRPERM - The user does not have permission' > "\$log"; exit 1""")
                p = hw_counter_permission(b; executable = refused, timeout_s = nothing)
                @test p.permitted === false && occursin("ERR_NVGPUCTRPERM", p.detail) && p.executable == refused
                allowed = fake(log_to * """cp '$fixture' "\$log" """)
                p = hw_counter_permission(b; executable = allowed, timeout_s = nothing)
                @test p.permitted === true && occursin("collected", p.detail)
                broken = fake("echo 'no GPU here' >&2; exit 3")
                p = hw_counter_permission(b; executable = broken, timeout_s = nothing)
                @test ismissing(p.permitted) && occursin("exit code 3", p.detail) && occursin("no GPU here", p.detail)
            end
        end
        @test hw_counters_available(RocprofV3()) == (Sys.which("rocprofv3") !== nothing)
        # A collector carrying a path (what the AMDGPU extension builds) uses it by default;
        # the executable keyword still wins.
        mktempdir() do d
            exe = joinpath(d, "rocprofv3")
            write(exe, "#!/bin/sh\n"); chmod(exe, 0o755)
            st = hw_counter_status(RocprofV3(exe))
            @test st.available && st.executable == exe
            @test hw_counter_command(RocprofV3(exe), `true`; dir = "o", name = "p", timeout_s = nothing).exec[3] == exe
            @test hw_counter_command(RocprofV3(exe), `true`; dir = "o", name = "p", timeout_s = nothing,
                executable = "/custom/profiler").exec[3] == "/custom/profiler"
            @test !hw_counter_status(RocprofV3(exe); executable = "gpudiag_no_such_profiler").available
        end
        @test RocprofV3() == RocprofV3(nothing)
        @test_throws BackendUnsupported hw_counter_command(GPUDiagnostics.KA.CPU(), `true`; dir = "o", name = "p")
        for opts in ((; set = :absent), (; metrics = String[]), (; timeout_s = 0),
                (; launch_skip = -1), (; launch_count = 0), (; clock_control = :invalid), (; kill_after_s = -1),
                (; target_processes = :children))
            @test_throws ArgumentError hw_counter_command(NsightCompute(), `true`; dir = "o", name = "p", opts...)
        end
        @test_throws ArgumentError hw_counter_command(RocprofV3(), `true`; dir = "o", name = "../p")
        err = try hw_counter_command(RocprofV3(), `true`; dir = "o", name = "p", launch_skip = 1); nothing catch e; e end
        @test err isa ArgumentError && occursin("RocprofV3 does not accept the keyword(s) launch_skip", err.msg) && occursin("kernel_trace", err.msg)
        err = try hw_counter_command(NsightCompute(), `true`; dir = "o", name = "p", kernel_trace = false, launch_count = 0); nothing catch e; e end
        @test err isa ArgumentError && occursin("NsightCompute does not accept the keyword(s) kernel_trace", err.msg)
        @test_throws MethodError hw_counter_command(:nvidia, `true`; dir = "o", name = "p")
        @test_throws MethodError hw_counter_status(:amd)
        amd = hw_counter_command(RocprofV3(), `true`; dir = "o", name = "p",
            kernel = r"probe.*", kernel_trace = false, metrics = ["SQ_WAVES:device=0"], timeout_s = nothing)
        @test amd.exec[3:end] == ["rocprofv3", "--kernel-include-regex", "probe.*", "--pmc",
            "SQ_WAVES:device=0", "--output-format", "csv", "-d", "o", "-o", "p", "--", "true"]
        @test all(p -> p.passes == 1, values(COUNTER_SETS[:amd]))
        for (v, extra) in ((:amd, (:dram_read, :dram_write)), (:nvidia, (:dram,)))   # the notes are the per-preset reading guide
            notes = [COUNTER_SETS[v][k].notes for k in (:issue, :occupancy, :memory, :fp64, :fp32, :l2, extra...)]
            @test all(n -> length(n) > 200, notes) && allunique(notes)
        end
        @test occursin("FOUR counters", COUNTER_SETS[:amd][:l2].notes) && occursin("per-WAVE", COUNTER_SETS[:amd][:issue].notes)
        @test occursin("EVENT counts", COUNTER_SETS[:amd][:memory].notes) && occursin("per-THREAD", COUNTER_SETS[:nvidia][:fp64].notes)
        # NVIDIA's L2 ratio is over every lookup, and write lookups were reported as hits: the note must not sell it as a
        # read hit rate, and must say what it does not explain
        @test occursin("write lookups were reported as hits", COUNTER_SETS[:nvidia][:l2].notes) && occursin("not explained", COUNTER_SETS[:nvidia][:l2].notes) && occursin("not a read hit rate", COUNTER_SETS[:nvidia][:l2].notes)
    end

    @testset "provenance from the command's keywords" begin
        flag(exec, name) = exec[findfirst(==(name), exec) + 1]
        # one source: for every combination the command line and the provenance state the same settings
        for kw in ((;), (; cache_control = :none), (; replay_mode = :application, cache_control = :none), (; clock_control = :base))
            exec = hw_counter_command(NsightCompute(), `julia run.jl`; dir = "o", name = "p", timeout_s = nothing, kw...).exec
            prov = hw_counter_provenance(NsightCompute(); kw...)
            @test (flag(exec, "--clock-control"), flag(exec, "--cache-control"), flag(exec, "--replay-mode")) ==
                (prov["clock_control"], prov["cache_control"], prov["replay_mode"])
            @test prov["counter_set"] == "issue"                                  # the default preset of the command
        end
        @test hw_counter_provenance(NsightCompute()) ==
            Dict("counter_set" => "issue", "clock_control" => "none", "cache_control" => "all", "replay_mode" => "kernel")
        # the keywords of the command that say nothing about the collection are accepted, so one set serves both calls
        opts = (; set = (:traffic, :caches), dir = "o", name = "p", executable = "/opt/ncu", timeout_s = 900, kill_after_s = 5,
            kernel = r"k", launch_skip = 1, launch_count = 2, profile_from_start = false, target_processes = :all)
        @test hw_counter_command(NsightCompute(), `julia run.jl`; opts...) isa Cmd
        p = hw_counter_provenance(NsightCompute(); opts...)
        @test p["counter_set"] == "traffic+caches" && p["cache_control"] == "all" && !haskey(p, "passes") && !haskey(p, "tool_version")
        @test hw_counter_provenance(NsightCompute(); set = (:traffic, :traffic, :caches))["counter_set"] == "traffic+caches"   # as collected: each once
        # presets that are not collected are not claimed: explicit metrics, or ncu sections alone
        @test !haskey(hw_counter_provenance(NsightCompute(); metrics = ["smsp__inst_executed.sum"]), "counter_set")
        @test !haskey(hw_counter_provenance(NsightCompute(); section_set = :detailed), "counter_set")
        @test hw_counter_provenance(NsightCompute(); set = :l2, section_set = :detailed)["counter_set"] == "l2"
        # the readers take it as it is, and the pass count still comes from the collection
        f = joinpath(@__DIR__, "fixtures", "traffic", "probe_raw_sm90.csv")
        h = first(hw_counter_kernels(f; provenance = hw_counter_provenance(NsightCompute(); set = :traffic, cache_control = :none)))
        @test (h.provenance["counter_set"], h.provenance["cache_control"], h.provenance["replay_mode"]) == ("traffic", "none", "kernel")
        @test h.provenance["passes"] == 5
        # rocprofv3: the preset only; its command line carries no setting the output lacks
        @test hw_counter_provenance(RocprofV3(); set = :fp64, kernel_trace = false) == Dict("counter_set" => "fp64")
        # the same refusals as the command
        @test_throws "does not accept the keyword(s) cache_control" hw_counter_provenance(RocprofV3(); cache_control = :none)
        @test_throws "does not accept the keyword(s) kernel_trace" hw_counter_provenance(NsightCompute(); kernel_trace = false)
        @test_throws "invalid cache_control" hw_counter_provenance(NsightCompute(); cache_control = :some)
        @test_throws "replay_mode must be" hw_counter_provenance(NsightCompute(); replay_mode = :range)
        @test_throws ArgumentError hw_counter_provenance(NsightCompute(); cache_control = "all")
        @test_throws "unknown nvidia counter set :nope" hw_counter_provenance(NsightCompute(); set = :nope)
    end

    @testset "ncu sections, window, stall and limiter presets" begin
        exec(; kw...) = hw_counter_command(NsightCompute(), `julia run.jl`; dir = "o", name = "p", timeout_s = nothing, kw...).exec
        after(e, flag) = e[findfirst(==(flag), e) + 1]
        # the default preset is :issue
        @test after(exec(), "--metrics") == join(COUNTER_SETS[:nvidia][:issue].metrics, ',')
        # sections alone replace the preset; with `set` or `metrics` both are collected
        e = exec(; section_set = :detailed, sections = ["WarpStateStats", "SchedulerStats"])
        @test after(e, "--set") == "detailed" && "--metrics" ∉ e
        @test e[findall(==("--section"), e) .+ 1] == ["WarpStateStats", "SchedulerStats"]
        @test "--metrics" ∉ exec(; sections = ["WarpStateStats"]) && "--metrics" ∉ exec(; sections = ("WarpStateStats",))
        @test after(exec(; section_set = "full", set = :stalls), "--metrics") == join(COUNTER_SETS[:nvidia][:stalls].metrics, ',')
        @test after(exec(; section_set = :detailed, metrics = ["dram__bytes.sum"]), "--metrics") == "dram__bytes.sum"
        # several presets in one run: the union of their metrics, in the order given, each metric once
        both = unique([COUNTER_SETS[:nvidia][:traffic].metrics; COUNTER_SETS[:nvidia][:caches].metrics])
        @test length(both) < length(COUNTER_SETS[:nvidia][:traffic].metrics) + length(COUNTER_SETS[:nvidia][:caches].metrics)   # the duration is in both
        spelled(ms) = GPUDiagnostics._with_spellings(NsightCompute(), ms)
        @test after(exec(; set = (:traffic, :caches)), "--metrics") == join(spelled(both), ',') == after(exec(; set = [:traffic, :caches]), "--metrics")
        @test after(exec(; set = :caches), "--metrics") == join(spelled(COUNTER_SETS[:nvidia][:caches].metrics), ',')     # one symbol as before
        # a metric some chips name otherwise is asked for under each name, next to the preset's; `metrics` is passed as given
        m = split(after(exec(; set = :caches), "--metrics"), ',')
        @test m[findfirst(==("dram__bytes_read.sum"), m) + 1] == "dram__bytes_op_read.sum"
        @test m[findfirst(==("dram__bytes_write.sum"), m) + 1] == "dram__bytes_op_write.sum"
        @test after(exec(; metrics = ["dram__bytes_read.sum"]), "--metrics") == "dram__bytes_read.sum"
        @test "dram__bytes_op_read.sum" ∉ COUNTER_SETS[:nvidia][:caches].metrics      # the preset keeps one name
        @test after(exec(; set = (:caches,)), "--metrics") == after(exec(; set = :caches), "--metrics")
        for bad in ((:traffic, :nope), (:traffic, "caches"), (), Symbol[])
            @test_throws ArgumentError exec(; set = bad)
        end
        @test_throws "unknown nvidia counter set :nope" exec(; set = [:caches, :nope])
        amd = hw_counter_command(RocprofV3(), `true`; dir = "o", name = "p", set = (:issue, :l2), timeout_s = nothing).exec
        pmc = amd[(findfirst(==("--pmc"), amd) + 1):(findfirst(==("--output-format"), amd) - 1)]
        @test pmc == unique([COUNTER_SETS[:amd][:issue].metrics; COUNTER_SETS[:amd][:l2].metrics])                # on both vendors' collectors
        @test_throws "unknown amd counter set :caches" hw_counter_command(RocprofV3(), `true`; dir = "o", name = "p", set = (:issue, :caches))
        # the readers keep a combination as one provenance string, named as the command collects it: each preset once,
        # each one the vendor has, in the order given
        @test GPUDiagnostics._counter_provenance(Dict("counter_set" => (:traffic, :caches)))["counter_set"] == "traffic+caches"
        @test GPUDiagnostics._counter_provenance(Dict("counter_set" => :traffic))["counter_set"] == "traffic"
        @test GPUDiagnostics._counter_provenance(Dict("counter_set" => (:traffic, :traffic, :caches)); vendor = :nvidia)["counter_set"] == "traffic+caches"
        @test_throws "unknown nvidia counter set :nope" GPUDiagnostics._counter_provenance(Dict("counter_set" => [:traffic, :nope]); vendor = :nvidia)
        @test_throws "unknown amd counter set :caches" GPUDiagnostics._counter_provenance(Dict("counter_set" => (:issue, :caches)); vendor = :amd)
        @test_throws ArgumentError GPUDiagnostics._counter_provenance(Dict("counter_set" => ("traffic+caches",)))   # several are Symbols
        @test_throws ArgumentError GPUDiagnostics._counter_provenance(Dict("cache_control" => (:all, :none)))   # only counter_set takes several
        # one preset passes its metric vector through as it is (no deduplication), as before several could be given
        @test GPUDiagnostics._preset_metrics(:nvidia, :traffic) === COUNTER_SETS[:nvidia][:traffic].metrics
        @test GPUDiagnostics._preset_metrics(:nvidia, (:traffic, :traffic)) == COUNTER_SETS[:nvidia][:traffic].metrics
        # the :caches preset: L1 load hits per space, L2 sectors from L1 per operation, DRAM bytes per direction
        ca = COUNTER_SETS[:nvidia][:caches]
        @test ca.metrics == ["gpu__time_duration.sum"; GPUDiagnostics._NCU_CACHES] && length(GPUDiagnostics._NCU_CACHES) == 8
        @test all(m -> startswith(m, "l1tex__t_sectors_pipe_lsu_mem_") && endswith(m, "_op_ld_lookup_hit.sum") ||
            startswith(m, "lts__t_sectors_srcunit_tex_op_") || startswith(m, "dram__bytes_"), GPUDiagnostics._NCU_CACHES)
        @test !any(m -> occursin("lookup_miss", m) || occursin("hit_rate", m) || occursin("ltcfabric", m), ca.metrics)   # left out: see the notes
        @test ca.passes == 1 && occursin("6 with :traffic", ca.validated_on[2]) && occursin("cache_traffic", ca.notes) && !haskey(COUNTER_SETS[:amd], :caches)
        @test "--profile-from-start" ∉ exec()
        @test after(exec(; profile_from_start = false), "--profile-from-start") == "off"
        for bad in ((; section_set = "a b"), (; sections = [""]), (; sections = "WarpStateStats"), (; sections = ["a,b"]))
            @test_throws ArgumentError exec(; bad...)
        end
        err = try hw_counter_command(RocprofV3(), `true`; dir = "o", name = "p", sections = ["X"]); nothing catch e; e end
        @test err isa ArgumentError && occursin("RocprofV3 does not accept", err.msg)
        @test_throws ArgumentError hw_counter_command(RocprofV3(), `true`; dir = "o", name = "p", set = :stalls)
        @test "--set" ∉ exec(; section_set = nothing, sections = nothing)   # "not given": the default preset
        # presets: every stall reason, the limiter inputs, the measured pass counts
        @test length(NVIDIA_STALL_REASONS) == 17 && allunique(first.(NVIDIA_STALL_REASONS))
        st = COUNTER_SETS[:nvidia][:stalls]
        @test length(st.metrics) == 18 && all(m -> m == "gpu__time_duration.sum" || startswith(m, "smsp__average_warps_issue_stalled_"), st.metrics)
        @test COUNTER_SETS[:nvidia][:limiter].metrics ⊇ st.metrics && "sm__maximum_warps_per_active_cycle_pct" in COUNTER_SETS[:nvidia][:limiter].metrics
        @test "sm__cycles_elapsed.avg.per_second" in COUNTER_SETS[:nvidia][:limiter].metrics
        @test st.passes == 7 && COUNTER_SETS[:nvidia][:limiter].passes == 11 && COUNTER_SETS[:nvidia][:fp64].passes == 3
        @test occursin("long_scoreboard", st.notes) && occursin("clock_control", COUNTER_SETS[:nvidia][:limiter].notes)
        @test !haskey(COUNTER_SETS[:amd], :stalls)
        # profiler marker and detection
        withenv(PROFILER_ENV => nothing, "CUDA_INJECTION64_PATH" => nothing, "LD_PRELOAD" => nothing,
                "NV_TPS_LAUNCH_TOKEN" => nothing, "NV_NSIGHT_INJECTION_TRANSPORT_TYPE" => nothing) do
            @test profiler_attached() === nothing
            withenv(() -> (@test profiler_attached() == "ncu"), PROFILER_ENV => "ncu")
            withenv(() -> (@test profiler_attached() == "nsight"), "NV_NSIGHT_INJECTION_TRANSPORT_TYPE" => "2")
            withenv(() -> (@test profiler_attached() == "cuda-injection"), "CUDA_INJECTION64_PATH" => "/x/libinj.so")
            withenv(() -> (@test profiler_attached() == "rocprofv3"), "LD_PRELOAD" => "/opt/rocm/lib/librocprofiler-sdk-tool.so")
            p = GPUDiagnostics.PeakProbe(:Float64, 1.0e12, 4, 1024, 256, 100, 1.0e-3, 3, missing, [4], [1024], [1.0e12])
            @test p.under_profiler === nothing && !haskey(diagnostics_dict(p; prefix = "peak_probe_"), "peak_probe_under_profiler")
            q = GPUDiagnostics.PeakProbe(:Float64, 1.0e12, 4, 1024, 256, 100, 1.0e-3, 3, missing, [4], [1024], [1.0e12], "ncu")
            @test diagnostics_dict(q; prefix = "peak_probe_")["peak_probe_under_profiler"] == "ncu"
            @test occursin("UNDER ncu", sprint(show, q))
        end
    end

    @testset "profiling window: one range per device" begin
        b = WindowBackend()
        mark(x) = push!(b.log, x)
        closed() = all(w -> w.open == 0, values(GPUDiagnostics._WINDOWS))
        ranges() = filter(x -> x isa Tuple, b.log)
        # nested: the inner window leaves the range open
        @test hw_counter_window(b) do
            hw_counter_window(() -> mark(:inner), b)
            mark(:outer)
            :r
        end === :r
        @test b.log == [:sync, (:start, 1), :inner, :sync, :outer, :sync, (:stop, 1)] && closed()
        # an inner failure that the outer catches leaves it open; an outer failure closes it
        empty!(b.log)
        @test_throws ErrorException hw_counter_window(b) do
            try
                hw_counter_window(() -> error("inner"), b)
            catch
            end
            mark(:after)
            error("outer")
        end
        @test b.log == [:sync, (:start, 1), :after, (:stop, 1)] && closed()
        # concurrent on one device: open until the last one ends
        empty!(b.log)
        first_in, second_in, first_out = Base.Event(), Base.Event(), Base.Event()
        t1 = @async (hw_counter_window(() -> (notify(first_in); wait(second_in)), b); mark(:first_out); notify(first_out))
        t2 = @async (wait(first_in); hw_counter_window(() -> (notify(second_in); wait(first_out); mark(:late)), b))
        @test _finished(t1, t2)
        @test filter(!=(:sync), b.log) == [(:start, 1), :first_out, :late, (:stop, 1)] && closed()
        # concurrent on two devices: a range each
        empty!(b.log)
        ev = [Base.Event(), Base.Event()]
        ts = map(1:2) do i
            @async (gpu_device!(b, i); hw_counter_window(() -> (notify(ev[i]); wait(ev[3 - i])), b))
        end
        @test _finished(ts...)
        @test sort(ranges()) == [(:start, 1), (:start, 2), (:stop, 1), (:stop, 2)] && closed()
        # `f` selects another device: the range closes on the one it opened on, and the selection stays
        empty!(b.log)
        task = @async (hw_counter_window(() -> gpu_device!(b, 2), b); gpu_device(b))
        @test fetch(task) == 2 && ranges() == [(:start, 1), (:stop, 1)] && closed()
        # a range that does not open leaves no window behind
        empty!(b.log)
        b.fail[] = :start
        @test_throws ErrorException hw_counter_window(() -> mark(:ran), b)
        @test closed() && :ran ∉ b.log
        # nor does one that does not close
        empty!(b.log)
        b.fail[] = :stop
        @test_throws ErrorException hw_counter_window(() -> nothing, b)
        b.fail[] = :none
        @test closed()
        hw_counter_window(() -> nothing, b)
        @test ranges() == [(:start, 1), (:stop, 1), (:start, 1), (:stop, 1)]
        # two tasks open at once: one range
        empty!(b.log)
        both = [Base.Event(), Base.Event()]
        ts = map(i -> (@async hw_counter_window(() -> (notify(both[i]); wait(both[3 - i])), b)), 1:2)
        @test _finished(ts...) && ranges() == [(:start, 1), (:stop, 1)] && closed()
        # a range that is slow to open on one device does not hold up another device
        empty!(b.log)
        b.gates[1] = Base.Event()
        t1 = @async hw_counter_window(() -> nothing, b)
        t2 = @async (gpu_device!(b, 2); hw_counter_window(() -> notify(b.gates[1]), b))
        done = _finished(t1, t2)
        notify(b.gates[1]); delete!(b.gates, 1)   # release t1 if it is still waiting
        @test done && sort(ranges()) == [(:start, 1), (:start, 2), (:stop, 1), (:stop, 2)]
        # another backend type has its own range on the same device number
        empty!(b.log)
        hw_counter_window(() -> hw_counter_window(() -> nothing, OtherWindowBackend(b)), b)
        @test ranges() == [(:start, 1), (:start, 1), (:stop, 1), (:stop, 1)] && closed()
    end

    @testset "multi-kernel collection: per-kernel table and limiter" begin
        f = joinpath(@__DIR__, "fixtures", "ncu", "multikernel_ncu.csv")
        @test kernel_name_stem("gpu_resort_rank_kernel_(CompilerMetadata<A, B>, Int32)") == "resort_rank_kernel"
        @test kernel_name_stem("gpu__fma_chain_kernel_(x)") == "_fma_chain_kernel"
        @test kernel_name_stem("plain") == "plain" && kernel_name_stem("gpu_") == "gpu_"
        @test kernel_name_stem("gpu_foo_(x)") == "foo" && kernel_name_stem("gpu_foo__(x)") == "foo_"
        @test kernel_name_stem("ns::(anonymous namespace)::foo(int)") == "ns::(anonymous namespace)::foo"
        @test kernel_name_stem("ns::(anonymous namespace)::foo<(int)3>(int)") == "ns::(anonymous namespace)::foo<(int)3>"
        @test kernel_name_stem("void foo<bar<(bool)1>, 2>(float*)") == "void foo<bar<(bool)1>, 2>"
        @test kernel_name_stem("X::operator()(int)") == "X::operator()"
        for op in ("<", "<<", ">", ">>", "->", "<=", "<<=")
            @test kernel_name_stem("X::operator$op(int)") == "X::operator$op"
            @test kernel_name_stem("X::operator$op <(int)3>(int)") == "X::operator$op <(int)3>"   # demanglers put the space
        end
        # kernels that differentiate another kernel: grouped by that kernel, from either spelling
        rev_ncu = "rev(CompilerMetadata<DynamicSize, DynamicCheck, void, CartesianIndices<1, Tuple<OneTo<Int64>>>, NDLaunch<Int32>, void>, " *
            "gpu_push_kernel_, ReverseModeSplit<1, 1, 1, 0, 0, _true__false_, FFIABI, 0, 0, 0>, CuDeviceArray<Float32, 1, 1>)"
        @test kernel_group(rev_ncu) == "push_kernel [rev]"
        @test kernel_group("gpu_rev", "Tuple{KernelAbstractions.CompilerMetadata{A, B}, typeof(Mod.gpu_push_kernel!), Val{1}}") == "push_kernel [rev]"
        @test kernel_group("gpu_aug_fwd(CompilerMetadata<A, B>, gpu_push_kernel_, Val<1>)") == "push_kernel [aug]"
        @test kernel_group("gpu_fwd", "Tuple{CompilerMetadata{A}, typeof(gpu_push_kernel!)}") == "push_kernel [fwd]"
        @test kernel_group("gpu_push_kernel_(CompilerMetadata<A>, float *)") == "push_kernel" == kernel_group("gpu_push_kernel!", "Tuple{CompilerMetadata{A}, Int64}")
        @test kernel_group("gpu_rev") == "rev" && kernel_group("gpu_rev(x)") == "rev"   # no second parameter: the stem
        # as kernel_times rows name KernelAbstractions kernels (CUDA.jl, RTX 5090): a leading `#`, the kernel function unqualified
        @test kernel_group("#gpu_rev", "Tuple{CompilerMetadata{A}, typeof(gpu_push_kernel!), CuDeviceVector{Float32, 1}}") == "push_kernel [rev]"
        @test kernel_group("#gpu_push_kernel!", "Tuple{CompilerMetadata{A}, CuDeviceVector{Float32, 1}}") == "push_kernel"
        @test kernel_group("#gpu_rev", "Tuple{CompilerMetadata{A}, typeof(Mod.var\"#gpu_push_kernel!\"), Int}") == "push_kernel [rev]"
        @test kernel_group("rev_active(CompilerMetadata<A>, gpu_push_kernel_, Val<1>)") == "rev_active"
        @test kernel_group("rev_active(CompilerMetadata<A>, gpu_push_kernel_, Val<1>)"; wrappers = (KA_ENZYME_KERNELS..., "rev_active" => "rev")) == "push_kernel [rev]"
        # an ordinary kernel called `rev` or `fwd`: its second argument is not a function, so it keeps its stem
        @test kernel_group("#gpu_rev!", "Tuple{CompilerMetadata{A}, CuDeviceVector{Float32, 1}, Int64}") == "rev"
        @test kernel_group("gpu_fwd(CompilerMetadata<A>, CuDeviceArray<float, 1, 1>)") == "fwd"
        @test kernel_group("gpu_fwd_(CompilerMetadata<A>, float *, int)") == "fwd"
        @test kernel_group("gpu_rev(CompilerMetadata<A>, 3)") == "rev"
        @test kernel_name_stem("gpu_rev(x)", "Tuple{Int}") == "rev"          # the signature is ignored
        @test GPUDiagnostics._second_parameter("f(a<b, c>, g(h, i), j)", '(', ')') == " g(h, i)"
        @test GPUDiagnostics._second_parameter("Tuple{A{B, C}}", '{', '}') === nothing
        @test kernel_name_stem("void apply_operator<(int)3>(float*)") == "void apply_operator<(int)3>"   # not an operator
        @test kernel_name_stem("apply_operator()") == "apply_operator" && kernel_name_stem("gpu_operator()") == "operator"
        @test kernel_name_stem("enable_if<(1<2), void>::type foo(int)") == "enable_if<(1<2), void>::type foo"
        @test kernel_name_stem("a>b(int)") == "a>b"
        @test kernel_name_stem("gpu_größe_kernel_(x)") == "größe_kernel"
        @test length(kernel_name_stem("a"^100_000 * "(x)")) == 100_000
        @test isempty(GPUDiagnostics._top_stalls(Dict("nvidia_stall_long_scoreboard" => 0.0), 3))
        @test_throws ArgumentError hw_counters(f)   # several kernels: hw_counters still wants one
        hs = hw_counter_kernels(f)
        @test length(hs) == 8 && sum(length, hs) == 21 && allunique(h.kernel for h in hs)
        @test all(h -> h.provenance["passes"] == 25, hs)
        @test length(hw_counter_kernels(f; kernel = r"^gpu_scan_tile")) == 5
        @test_throws ArgumentError hw_counter_kernels(f; kernel = "no_such_kernel")
        rank = only(hw_counter_kernels(f; kernel = "gpu_resort_rank_kernel_"))
        d = hw_counter_derived(rank)
        @test d["nvidia_sm_throughput"] ≈ [0.066] && d["nvidia_memory_throughput"] ≈ [0.2905]
        @test d["nvidia_stall_long_scoreboard"] ≈ [65.25] && d["nvidia_theoretical_occupancy"] ≈ [0.4167]
        lim = hw_counter_limiter(rank)
        @test lim.limiter === :latency_bound && lim.top_stall == "long_scoreboard" && occursin("SM 7%, memory 29%", lim.reason)
        @test hw_counter_limiter(rank; low = 0.05).limiter === :mixed
        @test hw_counter_limiter(rank; low = 0.3, bound = 0.3).limiter === :latency_bound
        @test hw_counter_limiter(rank; occupancy_low = 0.5).limiter === :occupancy_limited
        @test_throws ArgumentError hw_counter_limiter(rank; low = 0.7)

        t = hw_counter_by_kernel(f)
        @test [r.group for r in t] == ["resort_rank_kernel", "gather_all_kernel", "scan_tile_kernel", "tail_key_kernel"]
        @test [r.dispatches for r in t] == [1, 2, 17, 1] && length(t[3].kernels) == 5
        @test sum(r.share for r in t) ≈ 1
        @test t[1].share ≈ 0.6932 atol = 1e-4
        @test t[1].time_s ≈ 3.792384e-3
        @test [r.limiter for r in t] == [:latency_bound, :memory_bound, :latency_bound, :latency_bound]
        @test first(t[2].top_stalls) == ("lg_throttle" => t[2].nvidia_stall_lg_throttle)
        @test length(t[1].top_stalls) == 3 && all(p -> first(p) ∉ ("selected", "not_selected"), t[1].top_stalls)
        @test all(r -> keys(r) == keys(t[1]), t)
        @test hw_counter_limiter(t[2]) == (limiter = :memory_bound, dominant = :memory, fraction = t[2].fraction,
            top_stall = "lg_throttle", reason = t[2].limiter_reason)
        @test t[2].fraction == t[2].nvidia_memory_throughput && all(r -> r.dominant === :memory, t)
        # every label, from synthetic inputs (the fixture has no compute-bound or occupancy-limited kernel)
        lim(sm, mem, occ) = hw_counter_limiter((nvidia_sm_throughput = sm, nvidia_memory_throughput = mem, nvidia_active_occupancy = occ))
        @test lim(0.9, 0.2, 0.8).limiter === :compute_bound && lim(0.9, 0.2, 0.8).dominant === :compute
        @test lim(0.1, 0.9, 0.8).limiter === :memory_bound
        @test lim(0.1, 0.2, 0.1).limiter === :occupancy_limited && lim(0.1, 0.2, 0.8).limiter === :latency_bound
        @test lim(0.1, 0.59, 0.8).limiter === :mixed && lim(0.1, 0.59, 0.8).dominant === :memory && lim(0.1, 0.59, 0.8).fraction == 0.59
        @test ismissing(hw_counter_limiter((nvidia_sm_throughput = 0.5,)).dominant)
        @test occursin("occupancy unknown", hw_counter_limiter((nvidia_sm_throughput = 0.1, nvidia_memory_throughput = 0.2)).reason)
        @test ismissing(hw_counter_limiter((nvidia_sm_throughput = NaN, nvidia_memory_throughput = 0.5)).limiter)
        # the SM clock the collection ran at is in the reason: the label depends on it
        @test occursin("of peak at 2.0 GHz (rated 2.66)", hw_counter_limiter((nvidia_sm_throughput = 0.5, nvidia_memory_throughput = 0.5,
            nvidia_elapsed_clock_GHz = 1.998, nvidia_max_clock_GHz = 2.655)).reason)
        @test occursin("of peak at 2.0 GHz", hw_counter_limiter((nvidia_sm_throughput = 0.5, nvidia_memory_throughput = 0.5,
            nvidia_elapsed_clock_GHz = 1.998)).reason)
        mktempdir() do dir
            csv = joinpath(dir, "clock_ncu.csv")
            write(csv, "\"ID\",\"Kernel Name\",\"device__attribute_max_gpu_frequency_khz\",\"sm__cycles_elapsed.avg.per_second\"\n" *
                "\"\",\"\",\"\",\"hz\"\n\"0\",\"k(int)\",\"2655000\",\"1998000000\"\n")
            d = hw_counter_derived(only(hw_counter_kernels(csv)))
            @test d["nvidia_elapsed_clock_GHz"] ≈ [1.998] && d["nvidia_max_clock_GHz"] ≈ [2.655]
            write(csv, replace(read(csv, String), "2655000" => "0"))   # an unreported maximum is not 0 GHz
            @test !haskey(hw_counter_derived(only(hw_counter_kernels(csv))), "nvidia_max_clock_GHz")
        end
        # time weighting: the group mean lies between its kernels' values, weighted by duration
        scan = hw_counter_kernels(f; kernel = r"^gpu_scan_tile")
        v = [x for h in scan for x in hw_counter_derived(h)["nvidia_sm_throughput"]]
        w = [d.duration_s for h in scan for d in h.dispatches]
        @test t[3].nvidia_sm_throughput ≈ sum(v .* w) / sum(w)
        @test length(hw_counter_by_kernel(f; top_stalls = 1)[1].top_stalls) == 1
        @test [r.group for r in hw_counter_by_kernel(f; group = k -> "all")] == ["all"]
        @test hw_counter_by_kernel(f; limiter = (; bound = 0.8))[2].limiter === :mixed
        # a log with only the tool's messages (a collection that has not finished, or failed) says so
        mktempdir() do d
            unfinished = joinpath(d, "step_ncu.csv")
            write(unfinished, "==WARNING== Note: Running with unmodified GPU clocks.\n==PROF== Connected to process 12345 (/usr/bin/julia)\n")
            @test_throws "has no counter table" hw_counter_by_kernel(unfinished)
            @test_throws "has no counter table" hw_counters(unfinished)
            @test_throws "step_ncu.csv has no counter table" hw_counters(d; name = "step")                 # the named collection of a directory too
            write(unfinished, "==ERROR== ERR_NVGPUCTRPERM - The user does not have permission to profile on the target device\n")
            @test_throws "the profiler reported: ==ERROR== ERR_NVGPUCTRPERM" hw_counters(unfinished)       # the tool's own error, not a generic one
            @test_throws "the profiler reported: ==ERROR== ERR_NVGPUCTRPERM" hw_counters(d; name = "step")
            rm(unfinished)
            write(joinpath(d, "junk.csv"), "\"an unterminated quote,1\n2,3\n")                            # an unrelated file does not stop the reader
            cp(f, joinpath(d, "ok_ncu.csv"))
            @test hw_counter_kernels(d; name = "ok")[1].kernel == hw_counter_kernels(f)[1].kernel
            rm(joinpath(d, "ok_ncu.csv")); rm(joinpath(d, "junk.csv"))
            @test_throws "no counter collection at" hw_counters(d)                       # a directory without one
            @test_throws "for the given vendor/name" hw_counters(f; vendor = :amd)      # a file of the other vendor
            cp(f, joinpath(d, "a_ncu.csv")); cp(f, joinpath(d, "b_ncu.csv"))
            @test_throws r"found 2 \(a_ncu\.csv, b_ncu\.csv\)" hw_counters(d; vendor = :nvidia)
        end
        # rocprofv3's agent info alone: the counter table is missing, the agent info is not a broken one
        mktempdir() do d
            cp(joinpath(@__DIR__, "fixtures", "rocprof", "mi350x_agent_info.csv"), joinpath(d, "probe_agent_info.csv"))
            for read in (() -> hw_counters(d; name = "probe"), () -> hw_counter_kernels(d))
                err = try read(); nothing; catch e; e; end
                @test err isa ArgumentError && occursin("no probe_counter_collection.csv", err.msg) && !occursin("has no counter table", err.msg)
            end
        end
        # one reader per kernel: a multi-kernel collection points at the per-kernel readers, with a short list
        err = try hw_counters(f); nothing; catch e; e; end
        @test err isa ArgumentError && occursin("hw_counter_kernels", err.msg) && occursin("hw_counter_by_kernel", err.msg)
        @test length(unique(h.kernel for h in hw_counter_kernels(f))) <= 8 || occursin(r"and \d+ more$", err.msg)
        @test GPUDiagnostics.Tables.istable(t)
        # AMD: shares from real durations, no limiter rules
        a = hw_counter_by_kernel(joinpath(@__DIR__, "fixtures", "rocprof", "sq2_counter_collection.csv"))
        @test all(r -> ismissing(r.limiter) && occursin("NVIDIA only", r.limiter_reason), a)
        @test sum(r.share for r in a) ≈ 1
    end

    @testset "real NVIDIA FP64 collection" begin
        h = hw_counters(joinpath(@__DIR__, "fixtures", "ncu", "fp64_ncu.csv"); slots = 4096 * 32)
        @test length(h) == 2
        @test h["smsp__sass_thread_inst_executed_op_dfma_pred_on.sum"] == [131072, 131072]
        @test hw_counter_derived(h)["fp64_flop_per_slot"] == [2, 2]
        @test [d.duration_s for d in h.dispatches] ≈ [3.136e-6, 3.264e-6]
        @test first(h.dispatches).device["name"] == "NVIDIA test GPU"
        @test first(h.dispatches).device["device__attribute_confidential_computing_mode"] == "No-CC"
        @test all(d -> d.resources["grid_size"] == 4096 && d.resources["grid_blocks"] == 16, h.dispatches)
        # metadata columns of the raw page are not counters: launch attributes → resources, replay passes → provenance.
        # The fixture predates the pipe-fraction metric in the preset, so it is a subset of the preset.
        @test Set(h.counters) ⊆ Set(["gpu__time_duration.sum"; COUNTER_SETS[:nvidia][:fp64].metrics])
        @test "sm__pipe_fp64_cycles_active.avg.pct_of_peak_sustained_active" in COUNTER_SETS[:nvidia][:fp64].metrics
        @test !haskey(hw_counter_derived(h), "nvidia_fp64_pipe_peak_fraction")   # absent from this capture, not zero
        @test all(d -> d.resources["registers"] == 16 && d.resources["launch__registers_per_thread"] == 16 &&
            d.resources["launch__func_cache_config"] == "CachePreferNone" && d.resources["profiler__replayer_passes"] == 3, h.dispatches)
        @test h.provenance["passes"] == 3 && hw_counter_summary(h)["collection_passes"] == 3
        @test hw_counters(joinpath(@__DIR__, "fixtures", "ncu", "fp64_ncu.csv"); provenance = Dict("passes" => 1)).provenance["passes"] == 1
        s = hw_counter_summary(h)
        @test !any(k -> occursin("launch__", k) || occursin("profiler__", k) || occursin("device__", k), keys(s))
        @test s["resources_registers"] == 16 && s["device_name"] == "NVIDIA test GPU" && s["device_architecture"] == "12.0"
        @test first(h.dispatches).device["device__attribute_confidential_computing_mode"] == "No-CC"   # kept on the dispatch
        h.units["smsp__sass_thread_inst_executed_op_dfma_pred_on.sum"] = "Kinst"
        @test hw_counter_derived(h)["insts_per_slot_fp64_fma"] == [1000, 1000]
    end

    @testset "FP32 preset: known-count collections" begin
        # NVIDIA, sm_120 (test/gpu/fp32_probe.jl): per thread 64 FFMA, 66 FADD, 64 FMUL (mix) and 128 FFMA, 1 FADD, 1 FMUL (pair)
        f = joinpath(@__DIR__, "fixtures", "ncu", "fp32_ncu.csv")
        prov = hw_counter_provenance(NsightCompute(); set = :fp32)
        @test COUNTER_SETS[:nvidia][:fp32].passes == 3
        mix, pair = (@test_logs(hw_counters(f; kernel = k, slots = 4096 * 16, provenance = prov)) for k in ("fp32_mix", "fp32_pair"))
        @test Set(mix.counters) == Set(COUNTER_SETS[:nvidia][:fp32].metrics)   # the whole preset, nothing to warn about
        dm, dp = hw_counter_derived(mix), hw_counter_derived(pair)
        @test dm["insts_per_slot_fp32_fma"] == [64] && dm["insts_per_slot_fp32_add"] == [66] && dm["insts_per_slot_fp32_mul"] == [64]
        @test dm["fp32_flop_per_slot"] == [2 * 64 + 66 + 64] && all(==(258), dp["fp32_flop_per_slot"])
        @test all(==(128), dp["insts_per_slot_fp32_fma"]) && length(pair) == 3
        @test all(v -> 0 < v < 1, dp["nvidia_fma_pipe_peak_fraction"]) && !haskey(dm, "fp64_flop_per_slot")
        @test mix.provenance["passes"] == 3 && mix.provenance["counter_set"] == "fp32"
        # AMD, gfx942: 32 FMAs per work-item, 4096 work-items; SQ_INSTS_* are per wave (× 64 / slots)
        fx = joinpath(@__DIR__, "fixtures", "rocprof")
        aprov = hw_counter_provenance(RocprofV3(); set = :fp32)
        a = @test_logs hw_counters(fx; name = "fp32", slots = 4096, provenance = aprov)
        @test Set(a.counters) == Set(COUNTER_SETS[:amd][:fp32].metrics)
        da = hw_counter_derived(a)
        @test all(==(32), da["insts_per_slot_fp32_fma"]) && all(==(0), da["insts_per_slot_fp32_add"]) && all(==(64), da["fp32_flop_per_slot"])
        @test all(==(0), da["amd_insts_per_slot_valu_trans_f32"])
        # the packed trap: two independent chains of 32 FMAs compiled to one v_pk_fma_f32 per iteration; the counter
        # counts it once, so 64 FMAs of work read as 32
        pk = hw_counters(fx; name = "fp32pk", kernel = "pk_two", slots = 4096)
        @test all(==(32), hw_counter_derived(pk)["insts_per_slot_fp32_fma"])
        @test occursin("PACKED instruction counts once", COUNTER_SETS[:amd][:fp32].notes)
        # every kernel of a collection, per work-item: slots = :threads takes each launch's grid size
        hs = hw_counter_kernels(f; slots = :threads, provenance = prov)
        @test [d.slots for h in hs for d in h.dispatches] == fill(4096.0 * 16, 4)
        @test all(h -> all(==(258), hw_counter_derived(h)["fp32_flop_per_slot"]), hs)
        @test !haskey(hw_counter_derived(first(hw_counter_kernels(f))), "fp32_flop_per_slot")   # no slots, no per-slot columns
        t = hw_counter_by_kernel(f; slots = :threads)
        @test Set(r.group for r in t) == Set(["fp32_mix", "fp32_pair"]) && all(r -> r.fp32_flop_per_slot ≈ 258, t)
        @test only(hw_counter_kernels(fx; name = "fp32", slots = :threads)).dispatches[1].slots == 4096
        @test_throws "not :work_items" hw_counter_kernels(f; slots = :work_items)
        @test hw_counters(f; kernel = "fp32_mix", slots = :threads).dispatches[1].slots == 65536
        @test_throws TypeError hw_counter_kernels(f; slots = 4096)   # one number for every kernel: not accepted
        # a group of launches of different sizes: per-slot columns are the group's total over its total slots
        p = hw_counters(f; kernel = "fp32_pair", slots = [1000.0, 2000.0, 65536.0])
        raw = p["smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"]
        @test only(hw_counter_by_kernel([p])).insts_per_slot_fp32_fma ≈ sum(raw) / (1000 + 2000 + 65536)
    end

    @testset "DRAM bytes: :dram (NVIDIA), :dram_read / :dram_write (AMD)" begin
        fx = joinpath(@__DIR__, "fixtures", "rocprof")
        stem(h) = kernel_name_stem(h.kernel)
        # AMD writes, MI300X, 2^26 Float32 (256 MiB) per array: rocprofv3's WRITE_SIZE formula, every write 64 B
        # the collection lacks the preset's GRBM_GUI_ACTIVE (collected with three other counters), and says so
        w = Dict(stem(h) => h for h in @test_logs((:warn, r"1 metric\(s\) of the `dram_write` preset have no value in the collection: GRBM_GUI_ACTIVE\."),
            hw_counter_kernels(fx; name = "dramw", provenance = hw_counter_provenance(RocprofV3(); set = :dram_write))))
        @test Set(keys(w)) == Set(["a_stream", "a_fill", "a_gather"]) && Set(COUNTER_SETS[:amd][:dram_write].metrics) ⊆ Set(w["a_stream"].counters) ∪ ["GRBM_GUI_ACTIVE"]
        @test all(k -> all(==(2^28), hw_counter_derived(w[k])["dram_write_bytes"]), ("a_stream", "a_fill", "a_gather"))
        # 32-byte writes are half the bytes: change two of the stream's 64-byte writes into 32-byte ones
        mktempdir() do d
            cp(joinpath(fx, "dramw_agent_info.csv"), joinpath(d, "dramw_agent_info.csv"))
            lines = readlines(joinpath(fx, "dramw_counter_collection.csv"))
            i = findfirst(l -> occursin("gpu_a_stream_", l) && occursin(",TCC_EA0_WRREQ_64B_sum,", l), lines)
            lines[i] = replace(lines[i], "4194304.000000" => "4194302.000000")
            write(joinpath(d, "dramw_counter_collection.csv"), join(lines, "\n") * "\n")
            b = hw_counter_derived(only(filter(h -> stem(h) == "a_stream", hw_counter_kernels(d; name = "dramw"))))["dram_write_bytes"]
            @test sort(b) == [2^28 - 64, 2^28]
        end
        # AMD reads: the collection has no TCC_BUBBLE_sum, so no read bytes; with a SYNTHETIC TCC_BUBBLE_sum equal to
        # TCC_EA0_RDREQ_sum (every read a 128-byte one) the FETCH_SIZE formula gives the stream's 256 MiB
        r = only(filter(h -> stem(h) == "a_stream", hw_counter_kernels(fx; name = "dramr")))
        @test !haskey(hw_counter_derived(r), "dram_read_bytes")
        mktempdir() do d
            cp(joinpath(fx, "dramr_agent_info.csv"), joinpath(d, "dramr_agent_info.csv"))
            lines = readlines(joinpath(fx, "dramr_counter_collection.csv"))
            bubble = [replace(l, ",TCC_EA0_RDREQ_sum," => ",TCC_BUBBLE_sum,") for l in lines if occursin(",TCC_EA0_RDREQ_sum,", l)]
            write(joinpath(d, "dramr_counter_collection.csv"), join([lines; bubble], "\n") * "\n")
            hs = Dict(stem(h) => h for h in @test_logs((:warn, r"GRBM_GUI_ACTIVE\.") , hw_counter_kernels(d; name = "dramr",
                provenance = hw_counter_provenance(RocprofV3(); set = :dram_read))))
            @test all(v -> isapprox(v, 2^28; rtol = 1e-3), hw_counter_derived(hs["a_stream"])["dram_read_bytes"])
            # half the requests 64-byte ones instead: 64 B fewer per changed request
            h = hs["a_stream"]; req = h["TCC_EA0_RDREQ_sum"]
            lines2 = [occursin(",TCC_BUBBLE_sum,", l) && occursin("gpu_a_stream_", l) ?
                replace(l, r",([0-9.]+),(\d+),(\d+)$" => s -> (m = match(r",([0-9.]+),(\d+),(\d+)$", s);
                    string(",", parse(Float64, m[1]) / 2, ",", m[2], ",", m[3]))) : l for l in [lines; bubble]]
            write(joinpath(d, "dramr_counter_collection.csv"), join(lines2, "\n") * "\n")
            h2 = only(filter(h -> stem(h) == "a_stream", hw_counter_kernels(d; name = "dramr")))
            @test hw_counter_derived(h2)["dram_read_bytes"] ≈ 128 .* req ./ 2 .+ 64 .* req ./ 2
        end
        # the preset as collected, TCC_BUBBLE_sum included: nothing missing, so no warning
        rb = Dict(stem(h) => hw_counter_derived(h)["dram_read_bytes"] ./ 2^20 for h in @test_logs(hw_counter_kernels(fx;
            name = "dramb", provenance = hw_counter_provenance(RocprofV3(); set = :dram_read))))
        @test Set(keys(rb)) == Set(["d_stream", "d_fill", "d_reread"]) && all(v -> length(v) == 2, values(rb))
        @test all(v -> isapprox(v, 256; rtol = 1e-3), rb["d_stream"]) && all(<(0.02), rb["d_fill"])
        @test all(v -> 33 < v < 35, rb["d_reread"])   # an 8 MiB table: what left L2, not the size of the data
        @test !haskey(COUNTER_SETS[:amd], :dram) && !haskey(COUNTER_SETS[:nvidia], :dram_read)
        # NVIDIA: dram__bytes_read / _write in bytes, or under the op_ spelling, or in scaled units
        @test COUNTER_SETS[:nvidia][:dram].metrics == ["gpu__time_duration.sum", "dram__bytes_read.sum", "dram__bytes_write.sum"]
        nf = joinpath(@__DIR__, "fixtures", "caches", "probe_raw_sm90.csv")
        base = Dict(stem(h) => hw_counter_derived(h) for h in hw_counter_kernels(nf))
        @test all(d -> all(!ismissing, d["dram_read_bytes"]), values(base))
        mktempdir() do d
            text = read(nf, String)
            write(joinpath(d, "op_ncu.csv"), replace(text, "dram__bytes_read.sum" => "dram__bytes_op_read.sum",
                "dram__bytes_write.sum" => "dram__bytes_op_write.sum"))
            for h in hw_counter_kernels(joinpath(d, "op_ncu.csv"))
                @test isequal(hw_counter_derived(h)["dram_read_bytes"], base[stem(h)]["dram_read_bytes"])
            end
        end
        # an export in scaled units: a byte column read as Kbyte is scaled back
        h = first(hw_counter_kernels(nf))
        raw = Dict("dram__bytes_read.sum" => 2.5, "dram__bytes_write.sum" => 1.0)
        d = GPUDiagnostics._nvidia_derived(raw, first(h.dispatches), Dict("dram__bytes_read.sum" => "Kbyte", "dram__bytes_write.sum" => "Mbyte"))
        @test d["dram_read_bytes"] == 2500 && d["dram_write_bytes"] == 1e6
        @test_throws ArgumentError GPUDiagnostics._nvidia_derived(raw, first(h.dispatches), Dict("dram__bytes_read.sum" => "Tbyte"))
        # a present but empty preset-name column (another chip's rows) does not hide the op_ spelling's value
        d2 = GPUDiagnostics._nvidia_derived(Dict("dram__bytes_read.sum" => missing, "dram__bytes_op_read.sum" => 7.0), first(h.dispatches), Dict())
        @test d2["dram_read_bytes"] == 7
    end

    @testset "per-instruction counters: Nsight Compute's source page" begin
        fx(f) = joinpath(@__DIR__, "fixtures", "traffic", f)
        ics = hw_counter_instructions(fx("probe_source_sm90.csv"))
        @test [first(split(ic.kernel, '(')) for ic in ics] == ["gpu_traffic_gather_", "gpu_traffic_call_", "traffic_spill"]
        @test all(ic -> ic.ordinals == [1], ics)        # each the first (only) launch of its name
        g, c, sp = ics
        @test (length(g), length(c), length(sp)) == (40, 784, 240) && all(ic -> ic.launches == 1, ics)
        @test g.offsets[1:3] == [0, 16, 32] && all(ic -> issorted(ic.offsets) && allunique(ic.offsets), ics)
        @test g.instructions[1] == "LDC R1, c[0x0][0x28]" && occursin("InstructionCounters(gpu_traffic_gather_: 40 instructions, 1 launch", sprint(show, g))
        # a metric without a value in a kernel has no column there; descriptive metrics are labels, not numbers
        @test haskey(c, "memory_l2_theoretical_sectors_local") && !haskey(g, "memory_l2_theoretical_sectors_local")
        @test Set(keys(g.labels)) == Set(["memory_type", "memory_access_type", "memory_access_size_type"]) && !("memory_type" in g.counters)
        @test_throws KeyError g["no_such_metric"]

        # the kernel-level counters of the same collection, from its raw page: the per-instruction sums reproduce them
        raw = Dict(kernel_name_stem(h.kernel) => h for h in hw_counter_kernels(fx("probe_raw_sm90.csv")))
        total(k, n) = Int(only(raw[k][n]))
        executed(ic) = Int(sum(skipmissing(ic["inst_executed"])))
        for (ic, k) in zip(ics, ("traffic_gather", "traffic_call", "traffic_spill"))
            by_(space, dir) = Int(sum((ic["inst_executed"][i] for i in 1:length(ic) if ic["memory_type"][i] == space && ic["memory_access_type"][i] == dir); init = 0.0))
            @test executed(ic) == total(k, "smsp__inst_executed.sum") == total(k, "inst_executed")
            @test by_("Local", "Load") == total(k, "smsp__sass_inst_executed_op_local_ld.sum") == total(k, "sass__inst_executed_local_loads")
            @test by_("Local", "Store") == total(k, "smsp__sass_inst_executed_op_local_st.sum")
            @test by_("Global", "Load") == total(k, "smsp__sass_inst_executed_op_global_ld.sum")
            @test by_("Global", "Store") == total(k, "smsp__sass_inst_executed_op_global_st.sum")
            @test Int(sum(skipmissing(ic["memory_l2_theoretical_sectors_global"]))) == total(k, "memory_l2_theoretical_sectors_global")
            @test raw[k].provenance["passes"] == 5
        end
        by(ic, space, dir) = Int(sum((ic["inst_executed"][i] for i in 1:length(ic) if ic["memory_type"][i] == space && ic["memory_access_type"][i] == dir); init = 0.0))
        @test (executed(g), executed(c), executed(sp)) == (819_200, 161_792, 2_646_016)                     # smsp__inst_executed.sum
        @test (by(g, "Global", "Load"), by(g, "Global", "Store"), by(g, "Local", "Load")) == (65_536, 32_768, 0)
        @test (by(c, "Local", "Load"), by(c, "Local", "Store"), by(c, "Global", "Load"), by(c, "Global", "Store")) == (2_048, 32_768, 4_096, 2_048)
        @test (by(sp, "Local", "Load"), by(sp, "Local", "Store")) == (765_952, 765_952)

        # the calibration answers: 32768 warps; a unit-stride Float32 access asks for 4 sectors per warp, a gather for about 32
        loads = findall(==("Load"), g["memory_access_type"])
        @test all(==(32_768), g["inst_executed"][loads]) && all(==("32"), g["memory_access_size_type"][loads])
        @test sort(Int.(g["memory_l2_theoretical_sectors_global"][loads])) == [4 * 32_768, 1_048_477]
        @test all(==(4 * 32_768), g["memory_l2_theoretical_sectors_global_ideal"][loads])

        # one entry per launch; `combine` sums the launches of one kernel (counts), labels are not summed
        @test length(hw_counter_instructions(fx("probe_source_sm90.csv"); combine = true)) == 3
        mktempdir() do dir
            twice = joinpath(dir, "twice.csv")
            write(twice, read(fx("probe_source_sm90.csv"), String)^2)
            t = hw_counter_instructions(twice; combine = true)
            @test length(t) == 3 && all(ic -> ic.launches == 2, t) && executed(t[1]) == 2 * 819_200
            @test t[1]["memory_access_size_type"] == g["memory_access_size_type"]
            @test length(hw_counter_instructions(twice)) == 6 && all(ic -> ic.launches == 1, hw_counter_instructions(twice))
            # which launch of its name each entry is: the second copy of a kernel is its second launch; a combined entry holds both
            @test [ic.ordinals for ic in hw_counter_instructions(twice)] == [[1], [1], [1], [2], [2], [2]]
            @test all(ic -> ic.ordinals == [1, 2], t)
            # the join records the launches it took
            @test memory_traffic(instruction_mix(read(fx("gather_sm90.sass"), String), :nvidia), hw_counter_instructions(twice)).ordinals == [1, 2]
        end
        # the raw page is not the source page
        @test_throws ArgumentError hw_counter_instructions(joinpath(@__DIR__, "fixtures", "ncu", "fp64_ncu.csv"))

        # the export command and the preset that collects these metrics
        @test hw_counter_source_command("a.ncu-rep"; output = "a.csv").exec ==
            [GPUDiagnostics._default_executable(NsightCompute()), "--import", "a.ncu-rep", "--page", "source", "--print-source", "sass", "--csv", "--log-file", "a.csv"]
        mktempdir() do dir   # with `name`, the report is found in the collection's directory under either extension
            @test_throws ArgumentError hw_counter_source_command(dir; name = "step", output = "o.csv")
            touch(joinpath(dir, "step.ncu-repz"))
            @test hw_counter_source_command(dir; name = "step", output = "o.csv", executable = "/opt/ncu").exec[1:3] == ["/opt/ncu", "--import", joinpath(dir, "step.ncu-repz")]
            touch(joinpath(dir, "step.ncu-rep"))       # both, left by two versions of the tool: the one written last
            for (new, old) in (("step.ncu-rep", "step.ncu-repz"), ("step.ncu-repz", "step.ncu-rep"))
                touch(joinpath(dir, old))
                for _ in 1:60       # until the file system's clock tells the two apart
                    sleep(0.05); touch(joinpath(dir, new))
                    mtime(joinpath(dir, new)) > mtime(joinpath(dir, old)) && break
                end
                @test hw_counter_source_command(dir; name = "step", output = "o.csv").exec[3] == joinpath(dir, new)
            end
        end
        tr = COUNTER_SETS[:nvidia][:traffic]
        @test "inst_executed" in tr.metrics && "memory_type" in tr.metrics && tr.passes == 5 && occursin("hw_counter_instructions", tr.notes)
        # ncu drops `sass__inst_executed_local_loads` without the hardware counter behind it: the preset asks for that one
        @test "smsp__sass_inst_executed_op_local_ld.sum" in tr.metrics && !("sass__inst_executed_local_loads" in tr.metrics)
        @test !haskey(COUNTER_SETS[:amd], :traffic)

        # The package's own listings of the same kernels, recorded in another process: the same number of
        # instructions, and the same instruction at every offset once the two tools' annotations and branch
        # targets are set aside (operands included, which the join asks of the memory instructions only).
        mixes = map(n -> instruction_mix(read(fx("$(n)_sm90.sass"), String), :nvidia), ("gather", "call", "spill"))
        index(ic) = Dict(o => i for (i, o) in enumerate(ic.offsets))
        for (ic, m) in zip(ics, mixes)
            at = index(ic)
            @test m.total == length(ic)
            @test all(a -> haskey(at, a.offset) && GPUDiagnostics._sass_text_opcode(ic.instructions[at[a.offset]]) == a.opcode, m.accesses)
            @test split(m.code, '\n') == GPUDiagnostics._profile_code(ic.offsets, ic.instructions)
        end
        @test GPUDiagnostics._sass_operand_key("[R1+0x5c], R2.reuse    (*\"SpillRefill\"*) ") == "[R1+0x5c]R2" ==
            GPUDiagnostics._sass_operand_key("[R1+0x5c], R2")
        @test GPUDiagnostics._sass_operand_key("B0, `(.L_x_3)") == GPUDiagnostics._sass_operand_key("B0, 0x100057f2410") == "B0"
        # tagged spills: the executed count on the listing's tagged instructions is the collection's spill counter
        at = index(sp)
        @test Int(sum(sp["inst_executed"][at[a.offset]] for a in mixes[3].accesses if a.spill)) == 1_531_904 == total("traffic_spill", "sass__inst_executed_register_spilling")
        @test all(a -> a.spill, filter(a -> a.space === :local, mixes[3].accesses))
        # a generic load in the device function that was not inlined: local when it ran, one per warp
        at = index(c)
        ran = filter(a -> a.space === :generic && coalesce(c["inst_executed"][at[a.offset]], 0) > 0, mixes[2].accesses)
        callee = only(ran)
        @test startswith(callee.function_name, "julia_traffic_callee") && callee.opcode == "LD.E.64"
        @test c["inst_executed"][at[callee.offset]] == 2_048 && c["memory_type"][at[callee.offset]] == "Local"
        # the exception path is listed and never ran
        @test all(a -> coalesce(c["inst_executed"][at[a.offset]], 0) == 0, filter(a -> is_exception_helper(a.function_name), mixes[2].accesses))
    end

    @testset "measured memory traffic: listing joined with per-instruction counters" begin
        fx(f) = joinpath(@__DIR__, "fixtures", "traffic", f)
        ics = hw_counter_instructions(fx("probe_source_sm90.csv"))
        mix(n) = instruction_mix(read(fx("$(n)_sm90.sass"), String), :nvidia)
        mg, mc, ms = mix("gather"), mix("call"), mix("spill")
        # given the whole collection, the join finds the kernel with this code
        tg, tc, ts = memory_traffic(mg, ics), memory_traffic(mc, ics), memory_traffic(ms, ics)
        @test startswith(tg.kernel, "gpu_traffic_gather_") && startswith(tc.kernel, "gpu_traffic_call_") && startswith(ts.kernel, "traffic_spill")
        @test (tg.executed, tc.executed, ts.executed) == (819_200, 161_792, 2_646_016) && tg.launches == 1 && tg.line_info
        @test length(tg.accesses) == length(mg.accesses) && all(a -> a isa MeasuredAccess, tg.accesses)
        # it refuses a profile of other code, and says why
        @test_throws "the listing has 40 instructions, the profile 240" memory_traffic(mg, ics[3])
        @test_throws "no kernel of the collection has this code" memory_traffic(mg, ics[2:3])
        other_name = InstructionCounters("another_kernel(int)", 1, ics[1].offsets, ics[1].instructions, ics[1].counters, ics[1].values, ics[1].labels)
        @test isempty(other_name.ordinals)            # 0.8.0's constructor: which launch it is, is not known
        @test_throws r"2 kernels of the collection have this code and it does not tell them apart: `gpu_traffic_gather_\(Compiler[^`]*…`, `another_kernel\(int\)`" memory_traffic(mg, [ics[1], other_name])
        @test memory_traffic(mg, [ics[1], other_name]; kernel = "gather").kernel == ics[1].kernel                 # ... a name selects
        @test memory_traffic(mg, [ics[1], other_name]; kernel = r"^another").kernel == "another_kernel(int)"
        @test_throws "matches \"nothing_like_it\"" memory_traffic(mg, ics; kernel = "nothing_like_it")
        # one spelling of a kernel's name in both pages: the source page's `<(int)1, …>` is read as the raw page's `<1, …>`
        @test occursin("CartesianIndices<(int)1,", read(fx("probe_source_sm90.csv"), String)) && !any(ic -> occursin("(int)", ic.kernel), ics)
        @test Set(ic.kernel for ic in ics) == Set(h.kernel for h in hw_counter_kernels(fx("probe_raw_sm90.csv")))
        @test memory_traffic(mg, ics; kernel = "CartesianIndices<(int)1, Tuple").kernel == memory_traffic(mg, ics; kernel = "CartesianIndices<1, Tuple").kernel == ics[1].kernel
        # only the casts seen in captures, and only before a literal; a Regex is matched against the kept spelling
        @test GPUDiagnostics._ncu_plain_name("k(Val<(bool)true, (unsigned int)7, (int)-2>, f(int), (int)x)") == "k(Val<true, (unsigned int)7, -2>, f(int), (int)x)"
        @test memory_traffic(mg, ics; kernel = r"CartesianIndices<1, Tuple").kernel == ics[1].kernel
        @test_throws "has a name that matches" memory_traffic(mg, ics; kernel = r"CartesianIndices<\(int\)1, Tuple")
        # launches of one kernel are joined one by one and summed (the second launch: the same counts, its own ordinal)
        g1 = ics[1]
        second = InstructionCounters(g1.kernel, 1, g1.offsets, g1.instructions, g1.counters, g1.values, g1.labels, [2])
        twice = memory_traffic(mg, [g1, second])
        @test (twice.launches, twice.executed, twice.samples) == (2, 2 * tg.executed, 2 * tg.samples) && twice.memory == map(x -> 2x, tg.memory)
        # the launches joined: the ordinals of the inputs; unknown when one input does not know its own, alone or in a sum
        @test (tg.ordinals, twice.ordinals) == ([1], [1, 2]) && isempty(memory_traffic(mg, [ics[1], other_name]; kernel = r"^another").ordinals)
        unknown = InstructionCounters(g1.kernel, 1, g1.offsets, g1.instructions, g1.counters, g1.values, g1.labels)    # 0.8.0's constructor
        mixed = memory_traffic(mg, [g1, unknown])
        @test mixed.launches == 2 && isempty(mixed.ordinals)
        # the same launch twice is refused; ordinals enter checked: positive, each once, one per launch (or none)
        @test_throws "launch 1 of gpu_traffic_gather_ is given more than once" memory_traffic(mg, [g1, g1])
        for (o, launches) in (([0], 1), ([-1], 1), ([1, 1], 2), ([1], 2), ([1, 2], 1))
            @test_throws ArgumentError InstructionCounters(g1.kernel, launches, g1.offsets, g1.instructions, g1.counters, g1.values, g1.labels, o)
            @test_throws ArgumentError MemoryTraffic(tg.kernel, launches, tg.executed, tg.samples, tg.accesses, tg.memory, tg.unclassified, tg.line_info, o)
        end
        o = [1]
        kept = MemoryTraffic(tg.kernel, 1, tg.executed, tg.samples, tg.accesses, tg.memory, tg.unclassified, tg.line_info, o)
        o[1] = 7
        @test kept.ordinals == [1]                                      # a copy: the caller's vector does not change it
        old = MemoryTraffic(tg.kernel, tg.launches, tg.executed, tg.samples, tg.accesses, tg.memory, tg.unclassified, tg.line_info)
        @test isempty(old.ordinals) && old.memory == tg.memory          # 0.8.0's constructor still builds one
        @test [(a.executed, a.accessed, a.sectors, a.bytes) for a in twice.accesses] == [(2a.executed, 2a.accessed, 2a.sectors, 2a.bytes) for a in tg.accesses]
        # the check is over every instruction: predicate and opcode anywhere, operands on a memory instruction
        why(m) = something(GPUDiagnostics._traffic_mismatch(m, ics[1]), "")
        mem = findfirst(l -> occursin("\tLDG", l), split(mg.code, '\n'))
        @test split(mg.code, '\n')[1] == "0\t\tLDC\tR1c[0x0][0x28]" && count(==('\n'), mg.code) == 39
        @test occursin("where the profile has `LDC R1c[0x0][0x28]` at 0x0", why(edit_code(l -> replace(l, "LDC" => "ULDC"), mg, 1)))    # opcode
        @test occursin("`@P0 LDC", why(edit_code(l -> replace(l, "\t\tLDC" => "\t@P0\tLDC"), mg, 1)))                                # predicate
        @test occursin("LDG", why(edit_code(l -> replace(l, r"R\d+" => "R63"; count = 1), mg, mem)))                               # a memory operand
        other = findfirst(l -> occursin("\tS2R\t", l), split(mg.code, '\n'))
        @test why(edit_code(l -> replace(l, r"R\d+" => "R63"; count = 1), mg, other)) == ""                                       # other operands are not compared
        @test occursin("at 0x10", why(edit_code(l -> replace(l, r"^0\t" => "10\t"), mg, 1)))                                       # offset

        # the join against the kernel-level counters of the same collection (raw page): every class closes
        raw = Dict(kernel_name_stem(h.kernel) => h for h in hw_counter_kernels(fx("probe_raw_sm90.csv")))
        for t in (tg, tc, ts)
            h = raw[kernel_name_stem(t.kernel)]
            total(n) = Int(only(h[n]))
            @test t.executed == total("smsp__inst_executed.sum")
            @test t.memory.spill_load + t.memory.spill_store == total("sass__inst_executed_register_spilling")
            @test (t.memory.local_load, t.memory.local_store) == (total("smsp__sass_inst_executed_op_local_ld.sum"), total("smsp__sass_inst_executed_op_local_st.sum"))
            @test (t.memory.global_load, t.memory.global_store) == (total("smsp__sass_inst_executed_op_global_ld.sum"), total("smsp__sass_inst_executed_op_global_st.sum"))
            @test t.samples == total("smsp__pcsamp_sample_count") && t.unclassified == 0
            # sectors: the per-instruction values the join kept add up to the kernel's
            @test sum(a -> coalesce(a.sectors, 0), t.accesses) == total("memory_l2_theoretical_sectors_global")
            @test sum(a -> coalesce(a.sectors_ideal, 0), t.accesses) == total("memory_l2_theoretical_sectors_global_ideal")
            "memory_l2_theoretical_sectors_local" in h.counters &&
                @test sum(a -> coalesce(a.local_sectors, 0), t.accesses) == total("memory_l2_theoretical_sectors_local")
            # the flat dict carries the same totals; a kernel without a local access has 0 local sectors
            @test t.kernel == h.kernel
            d = diagnostics_dict(t; prefix = "k_")
            @test d["k_traffic_kernel"] == t.kernel && d["k_traffic_launches"] == 1 && d["k_traffic_executed"] == total("smsp__inst_executed.sum")
            @test d["k_traffic_spill_load"] + d["k_traffic_spill_store"] == total("sass__inst_executed_register_spilling")
            @test all(c -> d["k_traffic_" * String(c)] == t.memory[c], GPUDiagnostics.TRAFFIC_CLASSES) && d["k_traffic_unclassified"] == 0
            @test d["k_traffic_sectors_global"] == total("memory_l2_theoretical_sectors_global") &&
                d["k_traffic_sectors_global_ideal"] == total("memory_l2_theoretical_sectors_global_ideal")
            @test d["k_traffic_sectors_local"] == ("memory_l2_theoretical_sectors_local" in h.counters ? total("memory_l2_theoretical_sectors_local") : 0)
            @test (d["k_traffic_sectors_local"] == 0) == (t.memory.local_load + t.memory.local_store + t.memory.local_generic_load + t.memory.local_generic_store == 0)
            @test d["k_traffic_samples"] == t.samples && d["gpudiagnostics_schema"] == GPUDiagnostics.GPUDIAGNOSTICS_SCHEMA
            @test all(v -> v isa Union{Int, Float64, Bool, String}, values(d))
        end

        # gather: global only; the x load asks for 8 times the sectors of a coalesced one
        @test (tg.memory.global_load, tg.memory.global_store, tg.memory.local_load) == (65_536, 32_768, 0)
        x = only(filter(a -> coalesce(a.sectors, 0) > coalesce(a.sectors_ideal, 0), tg.accesses))
        @test (x.executed, x.sectors, x.sectors_ideal, x.thread_executed) == (32_768, 1_048_477, 131_072, 1_048_576)
        row = only(memory_sites(tg; spaces = (:global,)))
        @test row.site == "/example/traffic_probe.jl:24" && row.executed == 98_304 && (row.loads, row.stores) == (65_536, 32_768)
        @test (row.sectors, row.sectors_ideal) == (2 * 131_072 + 1_048_477, 3 * 131_072) && row.share ≈ 98_304 / 819_200
        @test row.bytes == 3 * 1_048_576 * 4 && row.instructions == 3 && ismissing(row.local_sectors)
        @test row.excess == 1_048_477 - 131_072
        none = memory_sites(tg)                                                                                                  # nothing local: no rows, the same columns
        @test isempty(none) && eltype(none) === eltype(memory_sites(tg; spaces = :global)) && isconcretetype(eltype(none))
        @test GPUDiagnostics.Tables.schema(none).names == fieldnames(eltype(none)) && :local_sectors in fieldnames(eltype(none))
        @test fieldtype(eltype(none), :sectors) == fieldtype(eltype(none), :excess) == fieldtype(eltype(none), :samples) == Union{Missing, Int} &&
            fieldtype(eltype(none), :share) == Float64 && fieldtype(eltype(none), :executed) == Int
        @test isequal(memory_sites(tg; spaces = :global), memory_sites(tg; spaces = (:global,)))
        @test row.stack == tg.accesses[1].access.stack && row.stack !== tg.accesses[1].access.stack                              # a copy

        # spill: every local access is a tagged spill, and their executed count is the spill counter
        @test ts.memory.spill_load + ts.memory.spill_store == 1_531_904 == ts.memory.local_load + ts.memory.local_store
        @test (ts.memory.local_load, ts.memory.local_store) == (765_952, 765_952) && ts.memory.local_generic_load == 0
        rows = memory_sites(ts)
        @test sum(r.executed for r in rows) == 1_531_904 && all(r -> r.spills == r.executed, rows)
        @test all(r -> r.local_sectors isa Int, filter(r -> r.executed > 0, rows))

        # call: the aggregate's stores, and the callee's generic load, which went to local memory
        @test (tc.memory.local_load, tc.memory.local_store, tc.memory.spill_load + tc.memory.spill_store) == (2_048, 32_768, 0)
        @test tc.memory.local_generic_load == 2_048 && tc.memory.generic_load == 0
        callee = only(filter(a -> a.access.space === :generic && a.executed > 0, tc.accesses))
        @test callee.space === :local && startswith(callee.access.function_name, "julia_traffic_callee")
        # by measured space the callee's read is a local site; statically it was a generic one
        local_rows = memory_sites(tc; functions = !is_exception_helper)
        @test sum(r.executed for r in local_rows) == 2_048 + 32_768
        # The line table of the callee is wrong in this capture: its frames end in a CUDACore file, not at the
        # callee's own line 41 (an earlier capture of the same function had the right line). The function
        # name is the reliable location of an access in a function that was not inlined.
        read_row = only(filter(r -> r.opcodes == ["LD.E.64"], local_rows))
        @test read_row.loads == 2_048 && read_row.local_sectors == 105_506 && !occursin("traffic_probe.jl", read_row.site)
        @test all(r -> r.executed == 0, memory_sites(tc; spaces = (:generic,)))  # what is left generic never ran
        @test occursin("MemoryTraffic(gpu_traffic_call_: 161792 executed, local 34816", sprint(show, tc))

        # the order of the rows: sectors requested by default, other weights on request
        all_rows(; kw...) = memory_sites(tc; spaces = (:local, :global), functions = !is_exception_helper, kw...)
        lines(rows) = [something(match(r"[^/]+$", r.site)).match for r in rows]
        @test lines(all_rows()) == ["traffic_probe.jl:45", "quirks.jl:49", "traffic_probe.jl:46"]
        @test [coalesce(r.sectors, 0) + coalesce(r.local_sectors, 0) for r in all_rows()] == [24_576 + 262_144, 105_506, 16_384]
        # the callee's read runs as often as line 46's store (once per warp) and asks for six times its sectors:
        # by count the two tie and keep listing order, by sectors the read comes first
        @test lines(all_rows(; by = :executed)) == ["traffic_probe.jl:45", "traffic_probe.jl:46", "quirks.jl:49"]
        @test [r.executed for r in all_rows(; by = :executed)] == [36_864, 2_048, 2_048]
        @test lines(all_rows(; by = r -> r.share)) == lines(all_rows(; by = :executed))                              # any function of a row
        @test lines(all_rows(; by = r -> -coalesce(r.local_sectors, 0)))[1] == "traffic_probe.jl:46"                 # the only site without local sectors
        @test issorted([coalesce(r.bytes, 0) for r in all_rows(; by = :bytes)]; rev = true)
        @test issorted([coalesce(r.samples, 0) for r in all_rows(; by = :samples)]; rev = true)
        @test lines(all_rows(; by = r -> r.site)) == sort!(lines(all_rows()); rev = true)                            # any sortable value
        @test_throws ArgumentError all_rows(; by = :time)
        @test TRAFFIC_ORDERS == (:sectors, :excess, :executed, :bytes, :samples)
        # without sector metrics every named order falls back to the executed count
        bare = InstructionCounters(ics[2].kernel, 1, ics[2].offsets, ics[2].instructions, ["inst_executed"],
            reshape(ics[2]["inst_executed"], :, 1), Dict("memory_type" => ics[2]["memory_type"]))
        tb = memory_traffic(mc, bare)
        @test [r.executed for r in memory_sites(tb; spaces = (:local, :global), functions = !is_exception_helper)] == [36_864, 2_048, 2_048]
        @test all(r -> ismissing(r.sectors) && ismissing(r.bytes) && ismissing(r.samples), memory_sites(tb; spaces = (:local, :global)))
        db = diagnostics_dict(tb)                                    # ... and the dict leaves out what it cannot total
        @test !haskey(db, "traffic_sectors_global") && !haskey(db, "traffic_sectors_local") && !haskey(db, "traffic_samples") && db["traffic_executed"] == tb.executed
        @test ismissing(tb.samples) && all(o -> [r.executed for r in memory_sites(tb; spaces = (:local, :global), functions = !is_exception_helper, by = o)] ==
            [36_864, 2_048, 2_048], TRAFFIC_ORDERS)
    end

    @testset "measured memory traffic: what a profile can and cannot say" begin
        code = [(0x00, "LDG.E R4, [R6]", 10), (0x10, "@P0   STL [R1+0x8], R4", 11), (0x20, "LD.E R5, [R8]", 11), (0x30, "ATOMG.E.ADD.64 R6, [R2], R4", 12),
            (0x40, "LDG.E.64 R8, [R10]", 12), (0x50, "ATOM.E.ADD R9, [R1], R4", 13), (0x60, "EXIT", 13)]
        mix = instruction_mix(sass_listing(code), :nvidia)
        cols = ("inst_executed", "memory_access_size_type", "memory_access_type", "memory_l2_theoretical_sectors_global",
            "memory_l2_theoretical_sectors_global_ideal", "memory_l2_theoretical_sectors_local", "memory_type", "smsp__pcsamp_sample_count",
            "thread_inst_executed_true")
        addr(o) = "0x" * string(0x7000_0000_0000 + o; base = 16)
        row(o, text, cells...) = (addr(o), text, cells...)
        # A launch. The store's predicate was false in every thread; the generic load went to `space`, and the
        # profiler gives it 128 bits where its opcode says 32; the second global load ran in one thread per warp
        # and has no ideal sector count; the generic atomic went to local memory. The numbers are chosen so
        # that each named order of the four sites (lines 10 to 13) is a different permutation.
        launch(space, gs, ls; store = (20, 0)) = [row(0x00, code[1][2], 20, 32, "Load", 100, 80, 0, "Global", 3, 640),
            row(0x10, code[2][2], store[1], "", "", 0, 0, 0, "", 1, store[2]),
            row(0x20, code[3][2], 10, 128, "Load", gs, gs, ls, space, 0, 320),
            row(0x30, code[4][2], 5, 64, "Atomic", 20, 20, 0, "Global", 0, 160),
            row(0x40, code[5][2], 20, 64, "Load", 10, "n/a", 0, "Global", 0, 20),
            row(0x50, code[6][2], 2, 32, "Atomic", 0, 0, 16, "Local", 9, 64),
            row(0x60, code[7][2], 20, "-", "-", 0, 0, 0, "-", 7, 640)]
        mktempdir() do dir
            page(name, blocks; kw...) = source_page(joinpath(dir, name), blocks; kw...)
            read_(name, blocks; kw...) = hw_counter_instructions(page(name, blocks; cols); kw...)
            t = memory_traffic(mix, read_("one.csv", ["k(int)" => launch("Local", 0, 40)]))
            # a predicated instruction that no thread executed accessed nothing: the hardware counters leave it out too
            st = t.accesses[2]
            @test (st.executed, st.accessed, st.thread_executed, st.bytes) == (20, 0, 0, 0) && t.memory.local_store == 0
            @test (t.memory.global_load, t.memory.local_load, t.memory.local_generic_load, t.memory.global_atomic) == (40, 10, 10, 5)
            # PTX has no atomic on a local address: one the profiler labels so has no class and is counted as unclassified
            @test t.executed == 97 && t.samples == 20 && t.unclassified == 2 && !(:local_atomic in TRAFFIC_CLASSES)
            # between a full warp and no thread: no more accesses than threads that took the predicate
            @test memory_traffic(mix, read_("bound.csv", ["k(int)" => launch("Local", 0, 40; store = (100, 32))])).memory.local_store == 32
            # bytes: predicated-on threads × the profiler's width (16 bytes on the `LD.E`, not the opcode's 4), atomics included
            @test [a.bytes for a in t.accesses] == [640 * 4, 0, 320 * 16, 160 * 8, 20 * 8, 64 * 4]
            rows = memory_sites(t; spaces = (:local, :global))
            @test [r.line for r in rows] == [10, 11, 12, 13] && isequal([r.sectors for r in rows], [100, missing, 30, missing])
            r10, r11, r12, r13 = rows
            # the site of the predicated store and the generic load: only the load counts
            @test (r11.executed, r11.loads, r11.stores, r11.instructions, r11.samples, r11.local_sectors) == (10, 10, 0, 2, 1, 40)
            @test (r13.executed, r13.atomics, r13.stores, r13.local_sectors) == (2, 2, 0, 16)
            # the excess is summed over the instructions that have both counts, not as a difference of two sums
            @test (r12.sectors, r12.sectors_ideal, r12.excess) == (30, 20, 0) && r10.excess == 20
            # every named order is its own permutation here
            order(by) = [r.line for r in memory_sites(t; spaces = (:local, :global), by)]
            @test order(:sectors) == [10, 11, 12, 13] && order(:excess) == [10, 12, 11, 13] && order(:executed) == [12, 10, 11, 13]
            @test order(:bytes) == [11, 10, 12, 13] && order(:samples) == [13, 10, 11, 12] && allunique(order.(TRAFFIC_ORDERS))
            @test order(r -> r.share) == order(:executed) && order(r -> -r.line) == [10, 11, 12, 13] && order(r -> r.site) == [13, 12, 11, 10]

            # Launches are joined one by one. A predicate nobody took in one launch and everybody took in
            # another: one access, not the sum of both launches' executions.
            two = read_("pred.csv", ["k(int)" => launch("Local", 0, 40; store = (100, 0)), "k(int)" => launch("Local", 0, 40; store = (1, 32))])
            tp = memory_traffic(mix, two)
            @test length(two) == 2 && tp.launches == 2 && tp.memory.local_store == 1
            @test (tp.accesses[2].executed, tp.accesses[2].accessed, tp.accesses[2].thread_executed) == (101, 1, 32)
            @test tp.accesses[2].samples == 2                    # a sample needs no access: both launches' samples
            @test only(filter(r -> r.line == 11, memory_sites(tp))).stores == 1
            @test tp.memory.global_load == 2 * t.memory.global_load && tp.accesses[1].sectors == 200 && tp.samples == 2 * t.samples
            # A generic load that went to local memory in one launch and to global memory in another is two
            # entries, each with its own launch's counts and sectors.
            mixed = read_("mixed.csv", ["k(int)" => launch("Local", 0, 40), "k(int)" => launch("Global", 80, 0)])
            tm = memory_traffic(mix, mixed)
            both = filter(a -> a.access.offset == 0x20, tm.accesses)
            @test isequal([(a.space, a.executed, a.sectors, a.local_sectors) for a in both], [(:global, 10, 80, missing), (:local, 10, missing, 40)])
            # ... in an order that does not depend on the order of the launches, and neither does the entry that takes a
            # launch which reached the instruction without an access (its executions and its samples)
            unreached = [r[1] == addr(0x20) ? (r[1:5]..., 0, 0, 0, "", 7, 0) : r for r in launch("Local", 0, 40)]
            three = ["k(int)" => launch("Local", 0, 40), "k(int)" => launch("Global", 80, 0), "k(int)" => unreached]
            entries(blocks) = [(a.space, a.executed, a.accessed, a.samples) for a in memory_traffic(mix, read_("three.csv", blocks)).accesses if a.access.offset == 0x20]
            @test entries(three) == entries(three[[3, 2, 1]]) == entries(three[[2, 3, 1]]) == [(:global, 20, 10, 7), (:local, 10, 10, 0)]
            @test entries([three[1], three[1], three[2], three[3]]) == [(:local, 30, 20, 7), (:global, 10, 10, 0)]     # the space with more accesses first
            # A launch in which the load reached both spaces keeps both sector counts; one more launch that reached
            # only the labelled space does not make the other space's sectors unknown.
            twice_local = memory_traffic(mix, read_("twospaces.csv", ["k(int)" => launch("Local", 8, 2), "k(int)" => launch("Local", 0, 3)]))
            @test isequal([(a.space, a.sectors, a.sectors_ideal, a.local_sectors) for a in twice_local.accesses if a.access.offset == 0x20], [(:local, 8, 8, 5)])
            @test (tm.memory.local_generic_load, tm.memory.global_load) == (10, 2 * 40 + 10) && length(tm.accesses) == length(mix.accesses) + 1
            @test only(filter(r -> r.line == 11, memory_sites(tm; spaces = (:local, :global)))).instructions == 2
            # ... also when one launch has no label for it and only its sectors say where it went
            blank = [r[1] == addr(0x20) ? (r[1:8]..., "", r[10:end]...) : r for r in launch("Local", 0, 40)]
            tb = memory_traffic(mix, read_("blank.csv", ["k(int)" => blank, "k(int)" => launch("Global", 80, 0)]))
            @test isequal([(a.space, a.sectors, a.local_sectors) for a in tb.accesses if a.access.offset == 0x20], [(:global, 80, missing), (:local, missing, 40)])
            # A launch that reached the generic load with no thread taking part (no label, no sectors, or none printed)
            # is not a second address space and does not make the other launch's sectors unknown.
            for cell in (0, "n/a")
                idle = [r[1] == addr(0x20) ? (r[1:5]..., 0, 0, cell, "", r[10], 0) : r for r in launch("Local", 0, 40)]
                ti = memory_traffic(mix, read_("idle.csv", ["k(int)" => idle, "k(int)" => launch("Local", 0, 40)]))
                @test [(a.space, a.executed, a.accessed, a.local_sectors) for a in ti.accesses if a.access.offset == 0x20] == [(:local, 20, 10, 40)]
            end
            # a sum is not reported when a launch that ran the instruction lacks the value
            noideal = [r[1] == addr(0x00) ? (r[1:6]..., "n/a", r[8:end]...) : r for r in launch("Local", 0, 40)]
            tn = memory_traffic(mix, read_("noideal.csv", ["k(int)" => noideal, "k(int)" => launch("Local", 0, 40)]))
            @test tn.accesses[1].sectors == 200 && ismissing(tn.accesses[1].sectors_ideal)
            @test ismissing(only(filter(r -> r.line == 10, memory_sites(tn; spaces = (:global,)))).excess)

            # `combine = true` sums in the reader: launches that agree become one entry, the others stay apart
            @test length(read_("mixed.csv", ["k(int)" => launch("Local", 0, 40), "k(int)" => launch("Global", 80, 0)]; combine = true)) == 2
            same = read_("same.csv", ["k(int)" => launch("Local", 0, 40), "k(int)" => launch("Local", 0, 24)]; combine = true)
            @test only(same).launches == 2 && only(same)["memory_l2_theoretical_sectors_local"][3] == 64
            @test_throws "the sum of 2 launches" memory_traffic(mix, same)          # ... and such an entry is not joined
            @test_throws "the sum of 2 launches" memory_traffic(mix, only(same))
            @test memory_traffic(mix, read_("same.csv", ["k(int)" => launch("Local", 0, 40), "k(int)" => launch("Local", 0, 24)])).accesses[3].local_sectors == 64
            other = [r[2] == code[1][2] ? (r[1], "LDG.E R4, [R7]", r[3:end]...) : r for r in launch("Local", 0, 40)]
            @test length(read_("other.csv", ["k(int)" => launch("Local", 0, 40), "k(int)" => other]; combine = true)) == 2
            branch(to) = [(0x00, "BRA 0x7000000000" * to), (0x10, "EXIT")]
            brows(to) = [(addr(0x00), branch(to)[1][2], 5, "-", 160), (addr(0x10), "EXIT", 5, "-", 160)]
            @test length(hw_counter_instructions(page("branch.csv", ["k(int)" => brows("10"), "k(int)" => brows("20")]); combine = true)) == 2

            # without memory_type a generic access is where its sectors are
            nolabel = Tuple(c for c in cols if c != "memory_type")
            strip_(rows) = [(r[1:8]..., r[10:end]...) for r in rows]
            t2 = memory_traffic(mix, hw_counter_instructions(page("nolabel.csv", ["k(int)" => strip_(launch("Local", 0, 40))]; cols = nolabel)))
            @test t2.accesses[3].space === :local && t2.accesses[3].local_sectors == 40 && t2.memory.local_generic_load == 10

            # without the profiler's width the opcode's is used; without any label nothing says what the classes leave out
            nowidth = Tuple(c for c in cols if c != "memory_access_size_type")
            t3 = memory_traffic(mix, hw_counter_instructions(page("nowidth.csv", ["k(int)" => [(r[1:3]..., r[5:end]...) for r in launch("Local", 0, 40)]]; cols = nowidth)))
            @test [a.bytes for a in t3.accesses] == [640 * 4, 0, 320 * 4, 160 * 8, 20 * 8, 64 * 4] && t3.unclassified == 2
            counts_only = hw_counter_instructions(page("counts.csv", ["k(int)" => [(r[1], r[2], r[3], r[11]) for r in launch("Local", 0, 40)]]; cols = ("inst_executed", "thread_inst_executed_true")))
            @test ismissing(memory_traffic(mix, counts_only).unclassified) && memory_traffic(mix, counts_only).memory.generic_load == 10
            # the flat dict writes a sector total only when it is one: not with accesses the classes left out
            # (the local atomic of `t`), and not when nothing says whether every access is classified
            for partial in (t, memory_traffic(mix, counts_only))
                dp = diagnostics_dict(partial)
                @test !any(k -> startswith(k, "traffic_sectors"), keys(dp)) && dp["traffic_executed"] == partial.executed
            end
            @test diagnostics_dict(memory_traffic(mix, counts_only))["traffic_generic_load"] == 10 && !haskey(diagnostics_dict(memory_traffic(mix, counts_only)), "traffic_unclassified")

            # an executed count is needed on every instruction: a partial sum is not a total
            blank_(rows, k) = [i in k ? (r[1], r[2], "n/a", r[4:end]...) : r for (i, r) in enumerate(rows)]
            @test_throws "no executed counts" memory_traffic(mix, read_("none.csv", ["k(int)" => blank_(launch("Local", 0, 40), 1:7)]))
            @test_throws "no executed count for `LD.E R5, [R8]` at 0x20 (1 of 7" memory_traffic(mix, read_("hole.csv", ["k(int)" => blank_(launch("Local", 0, 40), 3)]))
            @test_throws "no executed count for `EXIT`" memory_traffic(mix, read_("exit.csv", ["k(int)" => blank_(launch("Local", 0, 40), 7)]))
            @test_throws "no executed count" memory_traffic(mix, read_("second.csv", ["k(int)" => launch("Local", 0, 40), "k(int)" => blank_(launch("Local", 0, 40), 3)]))
            # samples that were asked for and have no value are missing, not zero
            nosamples = [(r[1:9]..., "n/a", r[11:end]...) for r in launch("Local", 0, 40)]
            @test ismissing(memory_traffic(mix, read_("nosamples.csv", ["k(int)" => nosamples])).samples)
            onehole = [i == 4 ? (r[1:9]..., "n/a", r[11:end]...) : r for (i, r) in enumerate(launch("Local", 0, 40))]
            th = memory_traffic(mix, read_("onehole.csv", ["k(int)" => onehole]))
            @test ismissing(th.samples) && ismissing(th.accesses[4].samples) && th.accesses[1].samples == 3

            # Two specializations with the same shape under two names. When they differ in a constant, the one whose
            # every operand matches the listing is taken; when their code is identical, only a name can choose.
            spec(k) = [(0x00, "LDG.E R4, [R6]"), (0x10, "IADD3 R10, R2, -0x$k, RZ"), (0x20, "EXIT")]
            srows(k) = [(addr(0x00), spec(k)[1][2], 20, "Global", 640), (addr(0x10), spec(k)[2][2], 20 + k, "-", 640), (addr(0x20), "EXIT", 20, "-", 640)]
            specs = hw_counter_instructions(page("specs.csv", ["k(Val<3>)" => srows(3), "k(Val<4>)" => srows(4), "k(Val<4>)" => srows(4)]))
            for k in (3, 4)
                ts = memory_traffic(instruction_mix(sass_listing(spec(k)), :nvidia), specs)
                @test (ts.kernel, ts.launches, ts.executed) == ("k(Val<$k>)", k - 2, (k - 2) * (60 + k))
            end
            # ... also under one name (a kernel compiled twice with another constant): the launches of the listing's code
            renamed = hw_counter_instructions(page("renamed.csv", ["k(int)" => srows(3), "k(int)" => srows(4), "k(int)" => srows(4)]))
            @test memory_traffic(instruction_mix(sass_listing(spec(4)), :nvidia), renamed).launches == 2
            @test memory_traffic(instruction_mix(sass_listing(spec(3)), :nvidia), renamed; kernel = "k(").executed == 63
            # a listing that is neither build is not given the sum of both; one build under another operand is taken
            m5 = instruction_mix(sass_listing(spec(5)), :nvidia)
            @test_throws "none has all its operands and they are 2 different builds" memory_traffic(m5, renamed)
            @test memory_traffic(m5, hw_counter_instructions(page("one_build.csv", ["k(int)" => srows(3), "k(int)" => srows(3)]))).launches == 2
            # the error shows each name where it leaves the one it shares most with
            long = "k(" * "CompilerMetadata<DynamicSize, DynamicCheck, void>, "^3
            @test GPUDiagnostics._where_names_differ(["other(int)", long * "Val<3>)", long * "Val<4>)"]) ==
                ["`other(int)`", "`…ynamicCheck, void>, Val<3>)`", "`…ynamicCheck, void>, Val<4>)`"]
            # ... and falls back to the whole names when two of them would print the same
            tail_ = "CompilerMetadata<DynamicSize, DynamicCheck, void>, "^2
            four = ["k(" * ab * tail_ * e for ab in ("A, ", "B, ") for e in ("Val<1>)", "Val<1>, X)")]
            @test GPUDiagnostics._where_names_differ(four) == ["`$n`" for n in four]
            same_code = hw_counter_instructions(page("samecode.csv", ["k(Val<3>, NamedTuple<a>)" => srows(3), "k(Val<3>, NamedTuple<b>)" => srows(3)]))
            m3 = instruction_mix(sass_listing(spec(3)), :nvidia)
            @test_throws "does not tell them apart: `k(Val<3>, NamedTuple<a>)`, `k(Val<3>, NamedTuple<b>)`. Select one with `kernel`" memory_traffic(m3, same_code)
            @test memory_traffic(m3, same_code; kernel = "NamedTuple<b>").kernel == "k(Val<3>, NamedTuple<b>)"

            # an instruction the profiler labels as a memory access and the classifier does not know is counted, not dropped;
            # its operands are still compared
            exotic = [(0x00, "LDG.E R4, [R6]"), (0x10, "UTMALDG.1D [R2], [R8]"), (0x20, "EXIT")]
            erows(operand) = [(addr(0x00), exotic[1][2], 20, "Global", 640), (addr(0x10), "UTMALDG.1D [R2], [$operand]", 7, "Global", 224), (addr(0x20), exotic[3][2], 20, "-", 640)]
            emix = instruction_mix(sass_listing(exotic), :nvidia)
            te = memory_traffic(emix, hw_counter_instructions(page("exotic.csv", ["k(int)" => erows("R8")])))
            @test te.unclassified == 7 && te.memory.global_load == 20 && occursin("unclassified 7", sprint(show, te))
            @test_throws "UTMALDG" memory_traffic(emix, hw_counter_instructions(page("exotic2.csv", ["k(int)" => erows("R9")])))
            # a listing with a second code section has no loaded offsets there: it does not join
            sections = instruction_mix(sass_listing(exotic[1:1]) * replace(sass_listing([(0x00, "EXIT")]), ".text.k" => ".text.f"), :nvidia)
            @test_throws "more than one code section" memory_traffic(sections, hw_counter_instructions(page("sections.csv",
                ["k(int)" => [(addr(0x00), exotic[1][2], 20, "Global", 640), (addr(0x10), "EXIT", 20, "-", 640)]])))

            # the reader: the tool's messages are skipped, an error is not; rows that would mislead the join are refused
            ok = ["k(int)" => [(addr(0), "LDG.E R4, [R6]", 20, "Global", 640), (addr(16), "EXIT", 20, "-", 640)]]
            good = page("good.csv", ok)
            noisy = joinpath(dir, "noisy.csv")
            write(noisy, "==WARNING== something about the collection\n" * read(good, String) * "==PROF== Report: x.ncu-rep\n")
            @test length(only(hw_counter_instructions(noisy))) == 2
            write(noisy, read(good, String) * "==ERROR== could not export the next launch\n")
            @test_throws "reported an error" hw_counter_instructions(noisy)
            @test_throws "addresses must increase" hw_counter_instructions(page("dup.csv", ["k(int)" => [(addr(0), "LDG.E R4, [R6]", 20, "Global", 640), (addr(0), "NOP", 15, "-", 480)]]))
            @test_throws "not one kernel's code" hw_counter_instructions(page("span.csv", ["k(int)" => [(addr(0), "NOP", 1, "-", 32), ("0xf000000000000000", "NOP", 1, "-", 32)]]))
            for combine in (true, false)
                @test_throws "has no instructions" hw_counter_instructions(page("empty.csv", ["k(int)" => []]); combine)
            end
            write(noisy, read(good, String) * "\"Kernel Name\",\"l(int)\",\n")
            @test_throws "no column header" hw_counter_instructions(noisy)
            @test_throws "without a name" hw_counter_instructions(page("noname.csv", [" " => ok[1][2]]))
            @test_throws "appears twice" hw_counter_instructions(page("twice.csv", ok; cols = ("inst_executed", "inst_executed", "memory_type")))
            @test_throws "a column without a name" hw_counter_instructions(page("noname2.csv", ok; cols = ("inst_executed", "", "memory_type")))
            @test_throws "without its text" hw_counter_instructions(page("notext.csv", ["k(int)" => [(addr(0), " ", 20, "Global", 640)]]))
            @test_throws "no metric column" hw_counter_instructions(page("bare.csv", ["k(int)" => [(addr(0), "NOP")]]; cols = ()))
        end
    end
end
