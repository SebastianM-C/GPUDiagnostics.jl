# Real-hardware tests: the conformance suite plus the vendor paths the CPU tests cannot reach.
# Not part of `Pkg.test` (no GPU in CI); run by hand on a box with a GPU:
#
#     GPUDIAGNOSTICS_GPU=cuda julia --project=test/gpu -e 'using Pkg; Pkg.resolve(); Pkg.instantiate(); include("test/gpu/runtests.jl")'
#     GPUDIAGNOSTICS_GPU=rocm …
#
# The hardware-counter section runs `counter_probe.jl` under the vendor's collector when that tool
# is found; it is skipped (not failed) otherwise. `GPUDIAGNOSTICS_COUNTER_TOOL=/path/to/ncu|rocprofv3`
# names the tool (by default it is looked for as `hw_counter_status` does, off PATH too), and the counter
# sections skip when `hw_counter_permission` finds the collection refused; `GPUDIAGNOSTICS_COUNTER_DEVICE=N` qualifies the AMD counter
# names (`SQ_WAVES:device=N`), mandatory when rocprofv3 also enumerates an integrated GPU. On RDNA
# the performance level must be STABLE_STD first (see the hardware-counter guide), or the GRBM
# cycle counters read zero and the section fails on purpose.
#
# `Pkg.resolve()` first: the env dev-tracks the package, and a manifest resolved before a dependency
# was added to Project.toml is not refreshed by `instantiate` alone. Julia 1.10 ignores `[sources]`,
# so there `Pkg.develop(path = pwd())` replaces `Pkg.resolve()` (in a scratch copy of the tree: it
# writes the path into test/gpu/Project.toml).
# One vendor per process (loading both vendor packages is not the point). The kernel under
# test is a small KA kernel with a hot loop, so the resource report, the native / IR mix and
# the FP64 issue floor all have something to say.

using Test, KernelAbstractions, Adapt
using GPUDiagnostics
include(joinpath(@__DIR__, "..", "conformance.jl"))

const VENDOR = lowercase(get(ENV, "GPUDIAGNOSTICS_GPU", ""))
VENDOR in ("cuda", "rocm") || error("set GPUDIAGNOSTICS_GPU=cuda or rocm")
if VENDOR == "cuda"
    using CUDA
    const backend = CUDABackend()
    const isa_vendor = :nvidia
    const cross_target = "sm_90"
    const alt_cross_target = "sm_80"       # when the device itself is the cross target
else
    using AMDGPU
    const backend = ROCBackend()
    const isa_vendor = :amd
    const cross_target = "gfx942"
    const alt_cross_target = "gfx90a"      # when the device itself is gfx942 (an MI300X)
end

# Whether the counter sections collect: the collector must be found (`GPUDIAGNOSTICS_COUNTER_TOOL`, or what
# hw_counter_status finds, off PATH included) and not refused. One that is found and refused (counters restricted to
# admins) skips them; a check that could not tell (`missing`) runs them, so a collection that fails for another
# reason still fails.
const COUNTER_EXE = get(ENV, "GPUDIAGNOSTICS_COUNTER_TOOL", nothing)
const COUNTER_ACCESS = let st = hw_counter_status(backend; executable = COUNTER_EXE)
    if st.available
        q = haskey(ENV, "GPUDIAGNOSTICS_COUNTER_DEVICE") ? ":device=" * ENV["GPUDIAGNOSTICS_COUNTER_DEVICE"] : ""
        kw = VENDOR == "rocm" && !isempty(q) ? (; metrics = ["SQ_WAVES" * q]) : (;)
        st = hw_counter_permission(backend; executable = COUNTER_EXE, kw...)
    end
    @info "hardware counters" st.executable st.permitted st.detail searched = st.searched
    st
end
counters_refused() = COUNTER_ACCESS.permitted === false

@kernel function gpudiag_probe_kernel!(out, @Const(x), n_iters)
    i = @index(Global, Linear)
    @inbounds begin
        a = x[i]; b = 0.5 * a
        for _ in 1:n_iters
            a = fma(a, 0.999, 1.0e-3); b = fma(b, a, 1.0e-4)
        end
        out[i] = a + sqrt(abs(b))
    end
end

# A 64-element tuple read at a run-time index: a private array in local memory / scratch.
@kernel function gpudiag_private_kernel!(out, @Const(x), @Const(idx), n_iters)
    i = @index(Global, Linear)
    @inbounds begin
        t = ntuple(k -> x[i] * k, Val(64))
        s = zero(eltype(out))
        for j in 1:n_iters
            s += t[((idx[i] + j) & 63) + 1]      # GPUDIAG_PRIVATE_READ
        end
        out[i] = s
    end
end
const PRIVATE_READ_LINE = findfirst(l -> occursin("GPUDIAG_PRIVATE_" * "READ", l), readlines(@__FILE__))

@testset "GPUDiagnostics on $(gpu_name(backend)) ($(gpu_arch(backend)))" begin
    n = 2^16
    x = Adapt.adapt(backend, rand(Float64, n))
    out = Adapt.adapt(backend, zeros(Float64, n))
    launch() = (gpudiag_probe_kernel!(backend, 256)(out, x, Int32(100); ndrange = n); KernelAbstractions.synchronize(backend))
    cks = compiled_kernels(launch, backend; pattern = r"gpudiag_probe_kernel")   # first compile, recorded
    @test length(cks) == 1
    ck = only(cks)
    @testset "recording" begin
        again = compiled_kernels(launch, backend)      # already compiled: recorded from the cached lookup
        @test length(again) == 1 && only(again).name == ck.name && only(again).kernel.fun === ck.kernel.fun
        @test isempty(compiled_kernels(() -> nothing, backend))
        @test ck.workgroup_size == 256
        both = compiled_kernels(backend) do            # two signatures in one block, each once
            launch(); launch()
            gpudiag_probe_kernel!(backend, 128)(out, x, Int32(100); ndrange = n)
            KernelAbstractions.synchronize(backend)
        end
        @test length(both) == 2 && sort([k.workgroup_size for k in both]) == [128, 256]
        @test length(kernel_resources(launch, backend; pattern = r"gpudiag_probe_kernel")) == 1
        spawned = compiled_kernels(backend) do         # a task spawned (and awaited) inside f is recorded
            wait(Threads.@spawn launch())
        end
        @test length(spawned) == 1
        # one entry per kernel and device: the record carries the context / device it was linked for
        VENDOR == "cuda" ? (@test ck.kernel.ctx === CUDA.context()) : (@test ck.kernel.dev == AMDGPU.device())
    end

    conformance(backend; kernel = ck, launch)

    @testset "device API" begin
        @test capabilities(backend) ⊇ [:devices, :device_props, :events, :telemetry, :peak_flops, :fp64,
            :kernel_inventory, :resources, :occupancy, :native_mix, :ir_mix]
        @test gpu_device_count(backend) ≥ 1 && gpu_sm_count(backend) > 0 && gpu_max_threads_per_sm(backend) > 0
        @test 0 < thread_fill_occupancy(backend, n) < 1000
        m = gpu_memory_info(backend)
        @test m.total > m.free > 0 && m.used ≥ 0
        @test gpu_power(backend) > 0
        u = gpu_utilization(backend)
        @test 0 ≤ u.compute ≤ 1 && 0 ≤ u.memory ≤ 1
    end

    @testset "events + LaunchTimer" begin
        timer = LaunchTimer()
        lane = launch_lane(timer, backend)
        for _ in 1:5
            e0 = launch_tick(timer, backend)
            gpudiag_probe_kernel!(backend, 256)(out, x, Int32(1000); ndrange = n)
            launch_tock!(timer, lane, backend, e0)
        end
        lt = launch_times(timer)
        @test length(only(values(lt))) == 5 && all(>(0), only(values(lt)))
    end

    @testset "measured peak" begin
        pr = peak_flops_probe(backend; trials = 2, target_seconds = 0.05)
        p64 = pr.flops
        p32 = measure_peak_flops(backend, Float32; trials = 2, target_seconds = 0.05)
        @test 1e9 < p64 < 1e15 && 1e9 < p32 < 1e16
        @test !ismissing(pr.capacity) && pr.n_threads % pr.capacity == 0    # whole resident waves
        @test length(pr.sweep_flops) == 9 && p64 ≥ maximum(pr.sweep_flops)
        g64 = measure_gemm_flops(backend; n = 2048, trials = 2)
        @test 1e9 < g64 < 1e16
        @info "measured peaks" fp64_TFLOPs = round(p64 / 1e12; digits = 2) fp32_TFLOPs = round(p32 / 1e12; digits = 2) gemm64_TFLOPs = round(g64 / 1e12; digits = 2) chains = pr.chains n_threads = pr.n_threads
        show(stdout, MIME"text/plain"(), pr); println()
    end

    @testset "resource report" begin
        r = kernel_resources(backend, ck)
        @test r isa KernelResources && r.block_size == 256
        @test !ismissing(r.registers) && r.registers > 0
        @test !ismissing(r.local_mem_bytes) && !ismissing(r.shared_mem_bytes)
        @test r.occupancy isa KernelOccupancy && 0 < r.occupancy.fraction ≤ 1
        VENDOR == "rocm" && @test ismissing(r.const_mem_bytes)     # HIP has no CONST_SIZE_BYTES attribute
        VENDOR == "cuda" && @test !ismissing(r.const_mem_bytes)
        @test !isempty(r.isa)
        txt = sprint(show, MIME"text/plain"(), r)
        @test occursin("registers", txt) && occursin("warps per SM", txt)
        @info "kernel_resources" report = txt
    end

    @testset "instruction mix: native, IR, cross-compiled, FP64 floor" begin
        m = kernel_instruction_mix(backend, ck)
        @test m.vendor === isa_vendor && m.native && m.coverage ≥ 0.98 && m.total > 0
        @test m.hot_loop !== nothing && m.hot_loop.counts.fp64_fma ≥ 2      # the two fmas of the loop
        @test m.ir !== nothing && m.ir.total > 0
        VENDOR == "cuda" ? (@test ismissing(m.registers)) : (@test m.registers isa Int)
        irm = kernel_ir_mix(backend, ck)
        @test irm.counts == m.ir.counts
        fl = fp64_issue_floor(m; n_slots = n * 100, peak_fp64_flops = 1e12, kernel_time_s = 1e-3)
        @test fl.floor_s > 0 && !ismissing(fl.fp64_issue_fraction)
        ct = m.target == cross_target ? alt_cross_target : cross_target   # a real cross-compile, not the device itself
        mx = kernel_instruction_mix(backend, ck; target = ct, ir = false)
        @test !mx.native && mx.target == ct && mx.total > 0 && mx.coverage ≥ 0.98
        # the cross-compile keeps the recorded kernel's own options, only the architecture changes
        ext = Base.get_extension(GPUDiagnostics, VENDOR == "cuda" ? :GPUDiagnosticsCUDAExt : :GPUDiagnosticsAMDGPUExt)
        cj, _ = ext._mix_job(ck, ct)
        rj = ck.kernel.job
        @test rj.config.target.maxthreads == 256 && cj.config.target.maxthreads == 256   # KA's static workgroup
        @test cj.config.target.minthreads == rj.config.target.minthreads
        @test cj.config.name == rj.config.name && cj.config.always_inline == rj.config.always_inline
        if VENDOR == "cuda"
            @test cj.config.target.fastmath == rj.config.target.fastmath && cj.config.target.maxregs == rj.config.target.maxregs
            @test cj.config.params.sm != rj.config.params.sm
        else
            @test cj.config.target.dev_isa == ct
        end
        @info "instruction mix" native_total = m.total hot_loop = m.hot_loop.total confidence = m.hot_loop_confidence cross_total = mx.total unclassified = m.unclassified_opcodes
    end

    @testset "memory traffic by cause: private array, source line, alloca" begin
        idx = Adapt.adapt(backend, rand(Int32(0):Int32(63), n))
        outp = Adapt.adapt(backend, zeros(Float32, n)); xp = Adapt.adapt(backend, rand(Float32, n))
        launch_private() = (gpudiag_private_kernel!(backend, 256)(outp, xp, idx, 8; ndrange = n); KernelAbstractions.synchronize(backend))
        pck = only(compiled_kernels(launch_private, backend; pattern = r"gpudiag_private_kernel"))
        m = kernel_instruction_mix(backend, pck)
        @test m.line_info                                       # the default debug level's line tables reach the listing
        @test m.hot_loop !== nothing && m.hot_loop.memory.local_load > 0
        @test m.memory.spill_load == 0 && m.memory.local_store > 0
        hot = memory_sites(m; hot_loop = true)
        @test !isempty(hot) && hot[1].line == PRIVATE_READ_LINE && endswith(hot[1].file, "runtests.jl")
        a = only(filter(a -> :dynamic_index in a.reasons, m.ir.allocas))
        @test a.bytes == 64 * 4 && GPUDiagnostics._alloca_site(a).line == PRIVATE_READ_LINE
        r = kernel_resources(backend, pck)
        VENDOR == "cuda" && @test r.isa["stack_frame_bytes"] >= 256 && r.isa["spill_store_bytes"] == 0
        VENDOR == "rocm" && @test r.isa["scratch_bytes"] >= 256 && r.isa["vgpr_spill_count"] == 0
        # the same kernel cross-compiled keeps its line tables
        ct = m.target == cross_target ? alt_cross_target : cross_target
        mx = kernel_instruction_mix(backend, pck; target = ct, ir = false)
        @test mx.hot_loop.memory.local_load > 0
        # ... on the local accesses themselves, in the loop: the read is still filed under its line
        hx = memory_sites(mx; hot_loop = true)
        @test !isempty(hx) && hx[1].line == PRIVATE_READ_LINE
        @info "memory traffic" sites = memory_sites(m) alloca = a
    end

    @testset "probes: launch overhead, host snapshot, warm-up" begin
        o = measure_launch_overhead(backend; n = 100)
        @test o.device_s > 0 && o.enqueue_s > 0 && o.roundtrip_s > o.enqueue_s && o.queue_depth ≥ 1
        h = host_snapshot(backend)
        @test h.backend == string(nameof(typeof(backend))) && !ismissing(h.gpu_runtime) && !ismissing(h.gpu_package)
        VENDOR == "cuda" && @test !ismissing(h.gpu_driver) && !ismissing(h.gpu_kernel_module)   # in-tree amdgpu has no sysfs version
        @test !isempty(diagnostics_dict(h; prefix = "host_")["host_gpu_runtime"])
        @info "probes" launch_overhead = sprint(show, o) host = sprint(show, h) versions = (h.gpu_driver, h.gpu_runtime, h.gpu_kernel_module, h.gpu_package)
        timer = LaunchTimer()
        lane = launch_lane(timer, backend)
        for _ in 1:3
            e0 = launch_tick(timer, backend)
            gpudiag_probe_kernel!(backend, 256)(out, x, Int32(1000); ndrange = n)
            launch_tock!(timer, lane, backend, e0)
        end
        @test length(launch_times(timer; skip_first = true)[gpu_device(backend)]) == 2 && first_launch_s(timer)[gpu_device(backend)] > 0
        @test occursin("median_s", sprint(show, MIME"text/plain"(), timer))
    end

    @testset "multi-device (skipped with one device)" begin
        nd = gpu_device_count(backend)
        if nd < 2
            @info "multi-device section skipped: $nd device visible"
        else
            d0 = gpu_device(backend)
            # gpu_device! round trip, one LaunchTimer lane per device, sampler rows for both
            timer = LaunchTimer()
            outs = Dict{Int, Any}()
            for d in 1:2
                @test gpu_device!(backend, d) in 1:nd
                @test gpu_device(backend) == d
                outs[d] = Adapt.adapt(backend, zeros(Float64, n))
                xd = Adapt.adapt(backend, rand(Float64, n))
                lane = launch_lane(timer, backend)
                @test lane == d
                for _ in 1:2
                    e0 = launch_tick(timer, backend)
                    gpudiag_probe_kernel!(backend, 256)(outs[d], xd, Int32(100); ndrange = n)
                    launch_tock!(timer, lane, backend, e0)
                end
                KernelAbstractions.synchronize(backend)
                @test gpu_name(backend) isa AbstractString && gpu_memory_info(backend).total > 0
            end
            lt = launch_times(timer)
            @test sort!(collect(keys(lt))) == [1, 2] && all(v -> length(v) == 2 && all(>(0), v), values(lt))
            @test collect(keys(diagnostics_dict(timer)["devices"])) == [1, 2] || diagnostics_dict(timer)["devices"] == [1, 2]
            # the same kernel launched on two devices: one recorded entry per device, each queried there
            per_dev = compiled_kernels(backend; pattern = r"gpudiag_probe_kernel") do
                for d in 1:2
                    gpu_device!(backend, d)
                    gpudiag_probe_kernel!(backend, 256)(outs[d], outs[d], Int32(1); ndrange = n)
                    KernelAbstractions.synchronize(backend)
                end
            end
            @test length(per_dev) == 2 && per_dev[1].kernel.fun !== per_dev[2].kernel.fun
            @test all(k -> kernel_resources(backend, k).occupancy isa KernelOccupancy, per_dev)
            gpu_device!(backend, d0)
            _, telem2 = with_gpu_sampler(backend, 0.2; devices = 1:2, counters = :none) do
                t_end = time() + 6
                while time() < t_end
                    gpudiag_probe_kernel!(backend, 256)(out, x, Int32(20_000); ndrange = n)
                    KernelAbstractions.synchronize(backend)
                end
            end
            @test telem2.ticks ≥ 2 && sort!(unique(Int.(telem2[:device]))) == [1, 2]
            @test gpu_sample(backend, 2).power_W > 0 && gpu_sample(backend, 1).power_W > 0
            @info "multi-device" devices = nd lanes = Dict(k => length(v) for (k, v) in lt) sampler_rows = length(telem2) names = [(gpu_device!(backend, d); gpu_name(backend)) for d in 1:2]
            gpu_device!(backend, d0)
        end
    end

    @testset "telemetry sampler" begin
        s = gpu_sample(backend)
        @test s.power_W > 0 && 0 ≤ s.compute_util ≤ 1 && s.vram_used_B > 0
        # #3 columns: clocks, temperature, power limit, throttle bitmask (NaN where the vendor has none)
        # amdgpu's hwmon reports 0 Hz for a clock in its deepest idle state, so the clocks are checked for presence, not for being nonzero
        # a cloud MI300X VF has no edge sensor (no hwmon temp1_input) → temperature_C is NaN there while hotspot_C is present
        @test s.sm_clock_MHz >= 0 && s.mem_clock_MHz >= 0 && (isnan(s.temperature_C) || 0 < s.temperature_C < 120) && s.power_limit_W > 0
        @test 0 < s.temperature_C < 120 || 0 < s.hotspot_C < 120
        if VENDOR == "cuda"
            @test isfinite(s.throttle_reasons) && isinteger(s.throttle_reasons) && throttle_reasons(s.throttle_reasons) isa Vector{Symbol}
        else
            @test isnan(s.throttle_reasons) && isfinite(s.hotspot_C)
        end
        @info "gpu_sample" sample = s decoded_throttle = throttle_reasons(s.throttle_reasons)
        # The child needs a few seconds to start (it loads CUDA.jl for NVML on NVIDIA), so the
        # workload must outlast that: launch until ~8 s of wall time have passed.
        result, telem = with_gpu_sampler(backend, 0.2; counters = :none) do
            t_end = time() + 8
            while time() < t_end
                gpudiag_probe_kernel!(backend, 256)(out, x, Int32(20_000); ndrange = n)
                KernelAbstractions.synchronize(backend)
            end
            :done
        end
        @test result === :done
        @test telem.ticks ≥ 2 && !ismissing(telem.first_sample_s) && haskey(telem, :power_W)
        st = gpu_telemetry_stats(telem)
        @test st["samples"] == telem.ticks && haskey(st, "power_W_mean")
        @test haskey(st, "sm_clock_MHz_busy_median") && haskey(st, "power_capped_fraction") && 0 ≤ st["power_capped_fraction"] ≤ 1
        dd = diagnostics_dict(telem; prefix = "sampler_")
        @test dd["sampler_ticks"] == telem.ticks && haskey(dd, "sampler_sm_clock_MHz_busy_median")
        @test occursin("ticks", sprint(show, MIME"text/plain"(), telem))
        @info "clocks" sm_clock_busy_median = st["sm_clock_MHz_busy_median"] power_capped_fraction = st["power_capped_fraction"] temperature_peak = get(st, "temperature_C_peak", NaN)
        @info "telemetry" ticks = telem.ticks first_sample_s = telem.first_sample_s power_W_mean = st["power_W_mean"] starved = telem.starved
    end

    @testset "hardware counters (skipped without the collector)" begin
        @test supports(backend, :hw_counters)
        collector = GPUDiagnostics.backend_counter_collector(backend)
        @test collector isa (VENDOR == "cuda" ? NsightCompute : RocprofV3)
        if VENDOR == "rocm"   # the rocprofv3 next to the HIP library AMDGPU loaded, else PATH
            ext = Base.get_extension(GPUDiagnostics, :GPUDiagnosticsAMDGPUExt)
            libhip = ext._loaded_libhip()
            @info "rocprofv3 default" executable = collector.executable libhip
            collector.executable === nothing || @test isfile(collector.executable) &&
                dirname(dirname(collector.executable)) == dirname(dirname(realpath(libhip)))
        end
        # The collector is a system tool, not a dependency: the default above, PATH, or GPUDIAGNOSTICS_COUNTER_TOOL.
        # Discovery says nothing about permission; that is only known once a collection ran.
        exe = get(ENV, "GPUDIAGNOSTICS_COUNTER_TOOL", nothing)
        st = hw_counter_status(backend; executable = exe)
        @test ismissing(st.permitted)
        if !st.available || counters_refused()
            @info "hardware counters: collector not found or refused, skipping the collection" tool = st.tool COUNTER_ACCESS.detail
        else
            dir = mktempdir()
            name = "probe"
            # counter_probe.jl: 3 launches × 4096 work-items × 32 FP64 FMAs each; the first launch carries the JIT.
            probe = joinpath(@__DIR__, "counter_probe.jl")
            # The workload inherits ENV, GPUDIAGNOSTICS_GPU included; `addenv` would copy all of it into a Cmd this file prints.
            workload = `$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) $probe`
            slots = 4096 * 32
            if VENDOR == "cuda"
                cmd = hw_counter_command(backend, workload; set = :fp64, dir, name, executable = exe,
                    kernel = "counter_probe", launch_skip = 1, launch_count = 2)
            else
                # Two counters every AMD architecture exposes, so the section says the same thing on
                # CDNA and RDNA; the presets are validated separately against fixtures.
                q = haskey(ENV, "GPUDIAGNOSTICS_COUNTER_DEVICE") ? ":device=" * ENV["GPUDIAGNOSTICS_COUNTER_DEVICE"] : ""
                cmd = hw_counter_command(backend, workload; metrics = ["GRBM_GUI_ACTIVE" * q, "SQ_WAVES" * q],
                    dir, name, executable = exe, kernel = "counter_probe")
            end
            log = joinpath(dir, "collector.log")
            ok = success(pipeline(ignorestatus(cmd); stdout = log, stderr = log))
            if !ok   # the signature lines first (permission, capacity, crash), then the tail
                # ncu writes its own ==PROF== / ==ERROR== lines into `--log-file`, i.e. into the CSV, not to stderr
                csv = joinpath(dir, name * "_ncu.csv")
                lines = vcat(isfile(csv) ? filter(startswith("=="), readlines(csv)) : String[], readlines(log))
                sig = filter(l -> occursin(r"ERR_|==ERROR==|exceeds the capabilities|caught signal|denied|failed"i, l), lines)
                @error "collector failed" cmd
                foreach(l -> println(stderr, "  | ", l), unique(vcat(sig, lines[max(1, end - 12):end])))
            end
            @test ok
            hc = hw_counters(dir; name, kernel = "counter_probe", slots)
            @info "hardware counters" tool = hc.tool dispatches = length(hc) counters = hc.counters
            @test startswith(hc.kernel, "gpu_counter_probe_")
            @test all(d -> d.resources["grid_size"] == 4096 && d.resources["workgroup_size"] == 256, hc.dispatches)
            @test all(d -> !ismissing(d.duration_s) && 0 < d.duration_s < 1, hc.dispatches)
            if VENDOR == "cuda"
                @test length(hc) == 2   # launch_skip = 1, launch_count = 2
                @test hc["smsp__sass_thread_inst_executed_op_dfma_pred_on.sum"] == [slots, slots]   # one DFMA per slot, exactly
                @test all(==(0), hc["smsp__sass_thread_inst_executed_op_dadd_pred_on.sum"])
                @test hw_counter_derived(hc)["fp64_flop_per_slot"] == [2, 2]
                @test !any(c -> startswith(c, "launch__") || startswith(c, "profiler__"), hc.counters)
                @test haskey(hc.provenance, "passes") && hc.provenance["passes"] ≥ 1
                @info "ncu" passes = hc.provenance["passes"] device = first(hc.dispatches).device["name"] registers = first(hc.dispatches).resources["registers"]
            else
                @test length(hc) == 3
                d = first(hc.dispatches)
                @test !ismissing(d.device["wave_size"]) && d.device["n_cu"] > 0
                waves = 4096 ÷ d.device["wave_size"]
                # Per dispatch, not a median: one glitched SQ_WAVES dispatch in three has been seen on gfx1100.
                @test count(==(waves), skipmissing(hc["SQ_WAVES"])) ≥ 2
                @test all(x -> !ismissing(x) && x > 0, hc["GRBM_GUI_ACTIVE"])   # zero on RDNA = performance level not STABLE_STD
                @info "AMD SQ layout" architecture = d.device["architecture"] wave_size = d.device["wave_size"] sq_cycle_unit = d.device["sq_cycle_unit"] sq_instances = d.device["sq_instances"] waves = hc["SQ_WAVES"]
            end
            dd = diagnostics_dict(hc; prefix = "hw_")
            @test dd["gpudiagnostics_schema"] == GPUDIAGNOSTICS_SCHEMA && dd["hw_dispatches"] == length(hc)
            @test all(k -> k == "gpudiagnostics_schema" || startswith(k, "hw_"), keys(dd))
            @test occursin("dispatches", sprint(show, hc))

            # The :fp32 preset on known counts (fp32_probe.jl). AMD: CDNA only (gfx908, gfx90a, gfx94x, gfx95x; the
            # FP32 counters are unchecked on RDNA and GCN), and not yet run on AMD hardware at all.
            if VENDOR == "cuda" || occursin(r"^gfx9(08|0a|4\d|5\d)", string(first(hc.dispatches).device["architecture"]))
                @testset ":fp32 preset on known counts" begin
                    fname = "fp32"
                    wl = `$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) $(joinpath(@__DIR__, "fp32_probe.jl"))`
                    kw = VENDOR == "cuda" ? (; launch_skip = 2, launch_count = 4) : (;)
                    flog = joinpath(dir, fname * ".log")
                    # the preset's counters, device-qualified on AMD when GPUDIAGNOSTICS_COUNTER_DEVICE says so
                    sel = VENDOR == "cuda" || isempty(q) ? (; set = :fp32) : (; metrics = [m * q for m in COUNTER_SETS[:amd][:fp32].metrics])
                    okf = success(pipeline(ignorestatus(hw_counter_command(backend, wl; sel..., dir, name = fname,
                        executable = exe, kernel = "fp32_", kw...)); stdout = flog, stderr = flog))
                    okf || foreach(l -> println(stderr, "  | ", l), readlines(flog)[max(1, end - 15):end])
                    @test okf
                    prov = hw_counter_provenance(backend; set = :fp32)
                    @test Set(kernel_name_stem(h.kernel) for h in hw_counter_kernels(dir; name = fname, provenance = prov)) ==
                        Set(["fp32_mix", "fp32_pair"])
                    per(h, k) = unique(round.(hw_counter_derived(h)[k]; digits = 6))
                    mix, pair = (hw_counters(dir; name = fname, kernel = k, slots = 4096 * 16, provenance = prov)
                        for k in ("fp32_mix", "fp32_pair"))
                    @test per(mix, "insts_per_slot_fp32_fma") == [64] && per(mix, "insts_per_slot_fp32_add") == [66] &&
                        per(mix, "insts_per_slot_fp32_mul") == [64] && per(mix, "fp32_flop_per_slot") == [258]
                    @test per(pair, "insts_per_slot_fp32_add") == [1] && per(pair, "insts_per_slot_fp32_mul") == [1]
                    if VENDOR == "cuda"
                        @test per(pair, "insts_per_slot_fp32_fma") == [128]
                        f = hw_counter_derived(mix)["nvidia_fma_pipe_peak_fraction"]
                        @test all(v -> 0 < v <= 1, f)
                        @info ":fp32" passes = get(mix.provenance, "passes", missing) fma_pipe = f
                    else   # packed: one v_pk_fma_f32 per iteration counts once
                        @test per(pair, "insts_per_slot_fp32_fma") in ([64], [128])
                        @info ":fp32" pair_fma_per_slot = per(pair, "insts_per_slot_fp32_fma")
                    end
                end
            end

            if VENDOR == "cuda"
                @testset "profiling window, stall / limiter presets, section set" begin
                    # window_probe.jl: 5 warm-up steps, then 2 fma + 1 copy launch inside hw_counter_window, 1 step after.
                    function collect_window(wname; script = "window_probe.jl", kw...)
                        wl = `$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) $(joinpath(@__DIR__, script))`
                        c = hw_counter_command(backend, wl; dir, name = wname, executable = exe, profile_from_start = false, kw...)
                        out = joinpath(dir, wname * ".log")
                        okw = success(pipeline(ignorestatus(c); stdout = out, stderr = out))
                        okw || foreach(l -> println(stderr, "  | ", l), readlines(out)[max(1, end - 15):end])
                        return okw, read(out, String)
                    end
                    okw, logw = collect_window("window_limiter"; set = :limiter)
                    @test okw
                    @test occursin("profiler_attached=ncu", logw)
                    @test occursin("profiler_attached_without_marker=nsight", logw)
                    hs = hw_counter_kernels(dir; name = "window_limiter")
                    @test sort([kernel_name_stem(h.kernel) for h in hs]) == ["window_copy", "window_fma"]
                    @test sort([length(h) for h in hs]) == [1, 2]   # the window only: no warm-up, nothing after
                    t = hw_counter_by_kernel(dir; name = "window_limiter")
                    @test sum(r.share for r in t) ≈ 1
                    @test all(r -> !ismissing(r.nvidia_sm_throughput) && !ismissing(r.limiter), t)
                    stalls = [k for k in keys(t[1]) if startswith(String(k), "nvidia_stall_")]
                    @info "limiter preset" passes = get(first(hs).provenance, "passes", missing) stall_reasons = length(stalls) rows = [(r.group, r.share, r.limiter, r.limiter_reason) for r in t]
                    @test gpu_arch(backend) in ("8.0", "12.0") ? length(stalls) == length(NVIDIA_STALL_REASONS) : !isempty(stalls)
                    # nvidia_max_clock_GHz is the rated clock, which a consumer part exceeds (RTX 5090: 2.8-3.0 GHz
                    # against 2.66): bound the measured clock by NVML's maximum SM clock; short launches read a few % high
                    nvml_max_GHz = CUDA.NVML.max_clock_info(CUDA.NVML.Device(CUDA.uuid(CUDA.device()))).sm / 1000
                    @test all(r -> 0 < r.nvidia_elapsed_clock_GHz <= 1.05 * nvml_max_GHz && r.nvidia_max_clock_GHz > 0, t)
                    @test occursin("probe_under_profiler=ncu", logw)
                    copyrow = t[findfirst(r -> r.group == "window_copy", t)]
                    # Only the side: a 4 MiB copy is :latency_bound on an A100 (35 to 37 % of peak) and :mixed on an RTX PRO 6000.
                    @test copyrow.dominant === :memory
                    okw, _ = collect_window("window_known"; set = :limiter, script = "limiter_probe.jl")
                    @test okw
                    known = Dict(r.group => r for r in hw_counter_by_kernel(dir; name = "window_known"))
                    for (k, r) in known
                        @info "known-answer kernel" kernel = k limiter = r.limiter dominant = r.dominant fraction = r.fraction sm = r.nvidia_sm_throughput memory = r.nvidia_memory_throughput dram = r.nvidia_dram_throughput occupancy = r.nvidia_active_occupancy theoretical = r.nvidia_theoretical_occupancy top = r.top_stalls
                    end
                    @test known["cal_compute"].dominant === :compute && known["cal_memory"].dominant === :memory
                    if gpu_arch(backend) == "8.0"   # the exact labels were only seen on an A100
                        @test known["cal_compute"].limiter === :compute_bound
                        @test known["cal_memory"].limiter === :memory_bound
                        @test known["cal_latency"].limiter === :latency_bound
                        @test known["cal_occupancy"].limiter === :occupancy_limited   # one block: 8 warps on one SM
                    end
                    okw, _ = collect_window("window_stalls"; set = :stalls)
                    @test okw
                    @info "stalls preset" passes = get(first(hw_counter_kernels(dir; name = "window_stalls")).provenance, "passes", missing)
                    okw, _ = collect_window("window_sections"; section_set = :detailed, sections = ["WarpStateStats", "SchedulerStats"])
                    @test okw
                    hd = hw_counter_kernels(dir; name = "window_sections")
                    @test sum(length, hd) == 3
                    td = hw_counter_by_kernel(dir; name = "window_sections")
                    @test all(r -> !ismissing(r.limiter), td)
                    @info "section set" passes = get(first(hd).provenance, "passes", missing) counters = length(first(hd).counters)
                end
            end
        end
    end

    # A separate file: `@cuda` must not be expanded on the ROCm side.
    VENDOR == "cuda" && include(joinpath(@__DIR__, "cuda_register_cap.jl"))
    VENDOR == "cuda" && include(joinpath(@__DIR__, "cuda_traffic.jl"))
    VENDOR == "cuda" && include(joinpath(@__DIR__, "cuda_caches.jl"))
    VENDOR == "cuda" && include(joinpath(@__DIR__, "cuda_launches.jl"))
    VENDOR == "rocm" && include(joinpath(@__DIR__, "rocm_launches.jl"))   # ran on an MI350X before the last two edits of the file
end
