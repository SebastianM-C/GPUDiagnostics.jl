# CUDA-only section of runtests.jl (uses its `backend`): where the block size of a resource report
# comes from, and the launch records of compiled_kernels(f, backend; launches = true). Every
# expected block size is known before the run: a static workgroup, an explicit @cuda launch, and
# for dynamic kernels the size CUDA.jl's KernelAbstractions backend computes for the launch.
using Base.Cartesian: @nexprs
using KernelAbstractions: @kernel, @index, @Const
const CUPTI = CUDA.CUPTI

@kernel function gpudiag_light!(out, @Const(x))
    I = @index(Global, Linear)
    @inbounds out[I] = 2.0f0 * x[I]
end
@kernel function gpudiag_heavy!(out, @Const(x))    # 64 live accumulators: more registers per thread
    I = @index(Global, Linear)
    n = length(x)
    @nexprs 64 k -> a_k = 0.0f0
    for j in 1:8
        @inbounds v = x[mod1(I + j, n)]
        @nexprs 64 k -> a_k = fma(a_k, v, Float32(k))
    end
    s = 0.0f0
    @nexprs 64 k -> s = fma(a_k, a_k, s)
    @inbounds out[I] = s
end
function gpudiag_plain(out, x)
    i = (blockIdx().x - Int32(1)) * blockDim().x + threadIdx().x
    i <= length(out) && (@inbounds out[i] = 3.0f0 * x[i])
    return
end
gpudiag_same_a(out) = (@inbounds out[threadIdx().x] = 1.0f0; nothing)
gpudiag_same_b(out) = (@inbounds out[threadIdx().x] = 2.0f0; nothing)
struct GPUDiagTestError <: Exception end
function gpudiag_spin(out, cycles)
    t0 = clock(UInt64)
    while clock(UInt64) - t0 < cycles
    end
    @inbounds out[1] = 1.0f0
    return
end
gpudiag_noop_callback(::Ptr{Cvoid}, ::UInt32, ::UInt32, ::Ptr{Cvoid}) = nothing

@testset "block size source and launch records" begin
    @test supports(backend, :launch_records) && !LAUNCHES_DEFAULT
    xl = CUDA.rand(Float32, 10^7); ol = similar(xl)
    views(sh) = (reshape(view(ol, 1:prod(sh)), sh), reshape(view(xl, 1:prod(sh)), sh))
    sync() = KernelAbstractions.synchronize(backend)

    @testset "static, launched, suggested" begin
        ck = only(compiled_kernels(() -> (gpudiag_light!(backend, 128)(ol, xl; ndrange = 10^6); sync()), backend))
        r = kernel_resources(backend, ck)
        @test (r.block_size, r.block_size_source) == (128, :static)
        cks = compiled_kernels(backend; launches = true) do
            @cuda threads = 384 blocks = cld(10^6, 384) gpudiag_plain(ol, xl)
            sync()
        end
        ck = only(cks)
        @test ck.recording.status === :recorded && length(ck.launches) == 1 && only(ck.launches).block == (384, 1, 1)
        r = kernel_resources(backend, ck)
        @test (r.block_size, r.block_size_source) == (384, :launched) && r.launched_block_sizes == [384 => 1]
        dyn = only(compiled_kernels(() -> (gpudiag_light!(backend)(ol, xl; ndrange = 10^6); sync()), backend))
        rs = kernel_resources(backend, dyn)
        @test rs.block_size_source === :suggested && rs.block_size == CUDA.launch_configuration(dyn.kernel.fun).threads
        @test occursin("not a launch", sprint(show, MIME"text/plain"(), rs))
        @info "kernel_resources sources" launched = r.block_size suggested = rs.block_size
    end

    @testset "prediction from an ndrange equals the recorded launch" begin
        shapes = [(10^7,), (10^6,), (5000,), (1000,), (100,), (37,), (1,),
            (1000, 1000), (7, 5000), (5000, 7), (3, 100), (1, 100_000),
            (96, 96, 96), (100, 100, 100), (3, 3, 10^5), (4, 4, 4), (1000, 1, 3),
            (16, 16, 16, 16), (2, 2, 2, 1000)]
        # the prediction with the version gate bypassed (the extension's tuning, here in the test), so that a
        # KernelAbstractions release outside the checked range is swept too; the hook must agree with it
        # when the installed version is inside the range
        checked = GPUDiagnostics._ka_geometry_checked()
        sweep(b, ck, sh) = CUDA.context!(ck.kernel.ctx) do
            GPUDiagnostics._ka_launch_block_size(b, ck, sh,
                n -> CUDA.CUDACore.CUDAKernels.launch_threads(ck.kernel.fun, b.prefer_blocks, n, typemax(Int)); checked = true)
        end
        mismatches = []
        hook_disagrees = []
        differs_from_suggested = 0
        cases = 0
        for kern in (gpudiag_light!, gpudiag_heavy!), pb in (false, true)
            b = CUDABackend(prefer_blocks = pb)
            for sh in shapes
                o, i = views(sh)
                kern(b)(o, i; ndrange = sh); sync()          # compiled outside the recording
                ck = only(compiled_kernels(() -> (kern(b)(o, i; ndrange = sh); sync()), b; launches = true))
                launched = prod(only(ck.launches).block)
                predicted = sweep(b, ck, sh)
                predicted == launched || push!(mismatches, (nameof(kern), pb, sh, predicted, launched))
                hook = GPUDiagnostics.backend_predicted_block_size(b, ck, sh)
                hook == (checked ? predicted : nothing) || push!(hook_disagrees, (nameof(kern), pb, sh, hook, predicted))
                differs_from_suggested += launched != CUDA.launch_configuration(ck.kernel.fun).threads
                cases += 1
            end
        end
        @test isempty(mismatches)
        @test isempty(hook_disagrees)
        @info "ndrange prediction" cases mismatches differs_from_suggested kernelabstractions = pkgversion(KernelAbstractions)
        # a separate failure for a KernelAbstractions version the prediction was not checked against
        checked || @error "KernelAbstractions $(pkgversion(KernelAbstractions)) is outside GPUDiagnostics._KA_GEOMETRY_CHECKED " *
            "$(GPUDiagnostics._KA_GEOMETRY_CHECKED): once the sweep above passes with it, extend the range"
        @test checked
        # through kernel_resources, and its refusals
        o, i = views((100, 100, 100))
        ck = only(compiled_kernels(() -> (gpudiag_light!(backend)(o, i; ndrange = (100, 100, 100)); sync()), backend; launches = true))
        if checked
            r = kernel_resources(backend, ck; ndrange = (100, 100, 100))
            @test r.block_size_source === :predicted && r.block_size == prod(only(ck.launches).block)
            @test_throws ArgumentError kernel_resources(backend, ck; ndrange = (10, 10))          # another dimension count
            @test_throws ArgumentError kernel_resources(backend, ck; ndrange = (3, 3, 10^5))      # a linear launch
            plain = only(compiled_kernels(() -> (@cuda threads = 32 gpudiag_plain(ol, xl); sync()), backend))
            @test_throws ArgumentError kernel_resources(backend, plain; ndrange = 32)              # not a KA kernel
        end
        @test kernel_resources(backend, ck).block_size_source === :launched
    end

    @testset "records join to the launched function, not to its name" begin
        n = 2^20
        x32, o32 = CUDA.rand(Float32, n), CUDA.zeros(Float32, n)
        x64, o64 = CUDA.rand(Float64, n), CUDA.zeros(Float64, n)
        cks = compiled_kernels(backend; launches = true) do
            for _ in 1:3; gpudiag_light!(backend)(o32, x32; ndrange = n); end
            for _ in 1:2; gpudiag_light!(CUDABackend(always_inline = true))(o32, x32; ndrange = n ÷ 2); end
            gpudiag_light!(CUDABackend(fastmath = true))(o32, x32; ndrange = n ÷ 4)
            for _ in 1:4; @cuda threads = 32 name = "gpudiag_same" gpudiag_same_a(o32); end
            for _ in 1:5; @cuda threads = 64 name = "gpudiag_same" gpudiag_same_b(o32); end
            wait(Threads.@spawn begin                       # another task, its own stream
                for _ in 1:7; gpudiag_light!(backend)(o64, x64; ndrange = n ÷ 8); end
                sync()
            end)
            A = CUDA.rand(Float32, 256, 256); A * A          # cuBLAS: a function no entry holds
            sync()
        end
        rec = first(cks).recording
        @test rec.status === :recorded && all(ck -> ck.recording === rec, cks)
        # Each entry is picked by what was compiled (function, options, argument types), not through the
        # join, and holds exactly the launches made with it: their count, and a block and grid that cover
        # its own ndrange. Swapping the launches of two functions of one name fails this.
        cfg(ck) = ck.kernel.job.config
        light(ck) = occursin("gpudiag_light", ck.name)
        pick(p) = only(filter(p, cks))
        expected = [
            (pick(ck -> light(ck) && occursin("Float32", ck.signature) && !cfg(ck).always_inline && !cfg(ck).target.fastmath), 3, n),
            (pick(ck -> light(ck) && cfg(ck).always_inline), 2, n ÷ 2),
            (pick(ck -> light(ck) && cfg(ck).target.fastmath), 1, n ÷ 4),
            (pick(ck -> light(ck) && occursin("Float64", ck.signature)), 7, n ÷ 8),
            (pick(ck -> typeof(ck.kernel).parameters[1] === typeof(gpudiag_same_a)), 4, 32),
            (pick(ck -> typeof(ck.kernel).parameters[1] === typeof(gpudiag_same_b)), 5, 64)]
        covers(l, items) = (t = prod(l.grid) * prod(l.block); t - prod(l.block) < items <= t)
        for (ck, count, items) in expected
            @test length(ck.launches) == count && all(l -> covers(l, items), ck.launches)
        end
        fname(i) = GPUDiagnostics.backend_kernel_function(expected[i][1].kernel).name
        @test fname(1) == fname(2) == fname(3) && fname(5) == fname(6)   # one name for several functions
        @test !isempty(rec.unmatched) && rec.launches == sum(ck -> length(ck.launches), cks) + length(rec.unmatched)
        ls = [l for ck in cks for l in ck.launches]
        @test all(l -> l.duration_s > 0 && 0 <= l.start_s && l.start_s + l.duration_s <= rec.wall_s, ls)
        @test all(l -> l.device == gpu_device(backend), ls) && length(unique(l.stream for l in ls)) >= 2
        @test occursin("launches", sprint(show, first(cks))) && occursin("recorded", sprint(show, rec))
        @info "launch records" kernels = length(cks) launches = rec.launches unmatched = unique(first.(rec.unmatched)) wall_s = rec.wall_s
    end

    @testset "failure paths: refused start, an f that throws, CUDA.@profile, nesting, code_sass" begin
        launch() = (gpudiag_light!(backend)(ol, xl; ndrange = 10^6); sync())
        recorded() = (ck = only(compiled_kernels(launch, backend; launches = true));
            ck.recording.status === :recorded && length(ck.launches) == 1 && ck.recording.launches == 1)
        @test recorded()
        # (a) CUPTI refuses to start: another callback subscriber holds the single slot
        sub = Ref{CUPTI.CUpti_SubscriberHandle}(C_NULL)
        CUPTI.cuptiSubscribe(sub, @cfunction(gpudiag_noop_callback, Cvoid, (Ptr{Cvoid}, UInt32, UInt32, Ptr{Cvoid})), C_NULL)
        ck = try
            only(@test_logs (:warn, r"not recorded") match_mode = :any compiled_kernels(launch, backend; launches = true))
        finally
            CUPTI.cuptiUnsubscribe(sub[])
        end
        @test ck.launches === nothing && ck.recording.reason === :cupti_in_use && occursin("did not start", ck.recording.detail)
        @test recorded()                                    # a second recording works
        # (b) an exception of f propagates unchanged, and the next recording works
        thrown = GPUDiagTestError()
        caught = try
            compiled_kernels(() -> (launch(); throw(thrown)), backend; launches = true)
        catch err
            err
        end
        @test caught === thrown
        @test recorded()
        # (c) inside CUDA.@profile: the recording steps aside, the profile keeps its records
        local inner
        res = CUDA.@profile begin
            inner = only(@test_logs (:warn, r"not recorded") match_mode = :any compiled_kernels(launch, backend; launches = true))
        end
        @test inner.recording.reason === :cupti_in_use && inner.launches === nothing
        @test count(s -> occursin("gpudiag_light", s), res.device.name) >= 1
        @test recorded()
        # (d) nested: the inner call steps aside, the outer one records
        local nested
        outer = compiled_kernels(backend; launches = true) do
            launch()
            nested = @test_logs (:warn, r"not recorded") match_mode = :any compiled_kernels(launch, backend; launches = true)
        end
        @test only(nested).recording.reason === :nested && first(outer).recording.status === :recorded
        @test recorded()
        # (e) code inside the block that subscribes to CUPTI itself throws there
        caught = try
            compiled_kernels(backend; launches = true) do
                launch()
                CUDA.code_sass(devnull, gpudiag_plain, Tuple{CuDeviceVector{Float32, 1}, CuDeviceVector{Float32, 1}})
            end
        catch err
            err
        end
        @test caught isa CUPTI.CUPTIError && caught.code == CUPTI.CUPTI_ERROR_MULTIPLE_SUBSCRIBERS_NOT_SUPPORTED
        @test recorded()
        # (f) f throws while its kernel still runs (about 0.3 s): the recording waits for it before the
        # flush returns the buffers, the exception propagates unchanged, the next recording works
        hz = CUDA.attribute(CUDA.device(), CUDA.DEVICE_ATTRIBUTE_CLOCK_RATE) * 1000
        spin = CUDA.zeros(Float32, 1)
        @cuda gpudiag_spin(spin, UInt64(1000)); CUDA.synchronize()
        thrown = GPUDiagTestError()
        caught = try
            compiled_kernels(backend; launches = true) do
                @cuda gpudiag_spin(spin, UInt64(round(0.3 * hz)))
                throw(thrown)
            end
        catch err
            err
        end
        @test caught === thrown
        @test CUDA.isdone(CUDA.stream())                    # the recording waited for the kernel, not this test
        @test recorded()
        # (g) CUDA.@profile inside f, on the same task: CUDA.jl's lock is reentrant, so the profile runs; it
        # registers its own buffer callbacks and takes the kernel records, and the recording finds
        # launches without records
        local prof
        ck = only(@test_logs (:warn, r"not recorded") match_mode = :any compiled_kernels(backend; launches = true) do
            launch()
            prof = CUDA.@profile launch()
        end)
        @test ck.recording.status === :not_recorded && ck.recording.reason === :records_missing
        @test occursin("not handed back to it: another CUPTI client took", ck.recording.detail)
        @test count(s -> occursin("gpudiag_light", s), prof.device.name) >= 1
        @info "CUDA.@profile inside a recording, same task" ck.recording.detail profile_kernels = length(prof.device.name)
        @test recorded()
        # (h) CUDA.@profile on another task while the recording runs: it waits for CUDA.jl's lock until the
        # recording ends (an f that waited for it would never finish)
        started = Threads.Atomic{Bool}(false)
        local other, waiting
        ck = only(compiled_kernels(backend; launches = true) do
            launch()
            other = Threads.@spawn (started[] = true; CUDA.@profile launch())
            t0 = time()
            while !started[] && time() - t0 < 10; yield(); end
            sleep(0.5)
            waiting = !istaskdone(other)
        end)
        res = fetch(other)
        @test waiting && ck.recording.status === :recorded && ck.recording.launches == 1
        @test count(s -> occursin("gpudiag_light", s), res.device.name) >= 1
        # After (g) and this step, the profile can leave one of CUDA.jl's buffers with CUPTI: its callback
        # handed one out for driver API records of this thread while the profile ran, and its flush did not
        # take it back (on all three cards of this change; not after this step alone). The next recording
        # flushes it out at its start, unread, and records into its own buffers: no run may fail here.
        next_ck = only(compiled_kernels(launch, backend; launches = true))
        @test next_ck.recording.status === :recorded && length(next_ck.launches) == 1 && next_ck.recording.launches == 1
        @info "the recording after a CUDA.@profile on another task" next_ck.recording.status next_ck.recording.detail
        @test recorded()
        # and a profile after these recordings still gets its own records
        later = CUDA.@profile launch()
        @test count(s -> occursin("gpudiag_light", s), later.device.name) >= 1
        # (i) the guard forced to step aside: f runs once, no exception, and nothing more is asked of the backend
        ext = Base.get_extension(GPUDiagnostics, :GPUDiagnosticsCUDAExt)
        ran = Ref(0)
        ext._TEST_STEP_ASIDE[] = (:cupti_unavailable, "forced by the hardware suite")
        ck = try
            only(@test_logs (:warn, r"not recorded \(cupti_unavailable\)") match_mode = :any compiled_kernels(
                () -> (ran[] += 1; launch()), backend; launches = true))
        finally
            ext._TEST_STEP_ASIDE[] = nothing
        end
        @test ran[] == 1 && ck.launches === nothing && ck.recording.reason === :cupti_unavailable
        @test recorded()
        # (j) a failed stop: the buffers are left, and no recording starts again in that process (a
        # subprocess, as the state lasts for the process)
        probe = joinpath(@__DIR__, "teardown_probe.jl")
        out = read(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) $probe`, String)
        @test occursin("first=not_recorded:teardown_failed", out) && occursin("second=not_recorded:teardown_failed", out)
        @test occursin("earlier recording of this process failed to stop", out) && occursin("busy=true", out)
        @test occursin("ran=2", out)
        @info "teardown probe" out
        @test recorded()
        # (k) CUDA.@sample and CUDA.@metrics refuse a held lock, so inside f they throw in the caller's code;
        # checked where this process may read the performance counters
        for (what, run) in (("sample PCs", () -> CUDA.@sample launch()), ("collect hardware metrics", () -> CUDA.@metrics launch()))
            usable = try
                run(); true
            catch err
                @info "CUDA.@sample / CUDA.@metrics not usable here: skipped" err
                false
            end
            usable || continue
            caught = try
                compiled_kernels(run, backend; launches = true); nothing
            catch err
                err
            end
            @test caught isa ErrorException && occursin("Cannot $what while another profiling session is active", caught.msg)
            @test recorded()
        end
    end

    @testset "process-wide: another task's launches during the block" begin
        x2, o2 = CUDA.rand(Float32, 10^6), CUDA.zeros(Float32, 10^6)
        launch() = (gpudiag_light!(backend)(ol, xl; ndrange = 10^6); sync())
        launch()
        go, done = Channel{Nothing}(1), Channel{Nothing}(1)
        other = Threads.@spawn begin                         # started outside f: its lookups are not f's
            take!(go)
            for _ in 1:3; @cuda threads = 384 blocks = cld(10^6, 384) gpudiag_plain(o2, x2); end
            for _ in 1:2; gpudiag_light!(backend)(o2, x2; ndrange = 10^6); end
            CUDA.synchronize()
            put!(done, nothing)
        end
        cks = compiled_kernels(backend; launches = true) do
            launch()
            put!(go, nothing); take!(done)
        end
        wait(other)
        light = only(ck for ck in cks if occursin("gpudiag_light", ck.name))
        rec = light.recording
        @test rec.status === :recorded && !any(ck -> occursin("gpudiag_plain", ck.name), cks)
        @test length(light.launches) == 3 && length(unique(l.stream for l in light.launches)) == 2   # attributed by function
        @test count(p -> occursin("gpudiag_plain", p.first), rec.unmatched) == 3                     # no entry: unmatched
        @test rec.launches == 6
    end

    @testset "kernel_times(f, backend): code the caller does not own" begin
        # the guard forced to step aside: f runs once, then the reason is thrown
        ext = Base.get_extension(GPUDiagnostics, :GPUDiagnosticsCUDAExt)
        ran = Ref(0)
        ext._TEST_STEP_ASIDE[] = (:cupti_unavailable, "forced by the hardware suite")
        e = try
            kernel_times(() -> (ran[] += 1; gpudiag_light!(backend)(ol, xl; ndrange = 10^6); sync()), backend)
        catch err
            err
        finally
            ext._TEST_STEP_ASIDE[] = nothing
        end
        @test ran[] == 1 && e isa ArgumentError && occursin("cupti_unavailable", e.msg)
        A = CUDA.rand(Float32, 512, 512); A * A; sync()
        gemm() = (A * A; sync())
        @test isempty(compiled_kernels(gemm, backend; launches = true))   # no kernel looked up: nothing to reach
        kt = kernel_times(gemm, backend)
        @test kt.launches >= 1 && !isempty(kt.rows) && all(r -> !r.matched, kt.rows) && 0 < kt.busy_s <= kt.wall_s
        kp = kernel_times(() -> (gpudiag_light!(backend)(ol, xl; ndrange = 10^6); gemm()), backend; pattern = r"no such kernel")
        @test kp.launches == kt.launches + 1 && !any(r -> r.matched, kp.rows)
        @info "kernel_times of a cuBLAS call" table = sprint(show, MIME"text/plain"(), kt)
    end

    @testset "the first recording of a session times f alone" begin
        probe = joinpath(@__DIR__, "first_recording_probe.jl")
        out = read(`$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) $probe`, String)
        rows = [(parse(Float64, m[2]), parse(Float64, m[3]), parse(Float64, m[4]))
            for m in eachmatch(r"recording (\d): wall_s=(\S+) busy_s=(\S+) outside_s=(\S+)", out)]
        @test length(rows) == 2
        # 20 launches of about 5 ms each; the first recording once counted 130 to 250 ms of the package's own
        # first-call compilation after f as time outside any kernel. wall - busy is the outside time before the
        # clamp: never negative, and at most 5 % of the busy time (0.2 to 2.2 ms of about 100 ms in the runs
        # for this change, on three cards)
        @test all(r -> r[2] > 0.05 && 0 <= r[1] - r[2] < 0.05 * r[2] && r[3] ≈ r[1] - r[2], rows)
        @info "first and second recording of a session (s)" first = rows[1] second = rows[2]
    end

    @testset "the package's own functions inside a recorded block" begin
        ck = only(compiled_kernels(() -> (gpudiag_light!(backend, 256)(ol, xl; ndrange = 10^6); sync()), backend))
        launch() = gpudiag_light!(backend, 256)(ol, xl; ndrange = 10^6)
        timer = LaunchTimer()
        cks = compiled_kernels(backend; launches = true, pattern = r"gpudiag_light") do
            m = kernel_instruction_mix(backend, ck; ir = false)          # compiles and runs nvdisasm
            r = kernel_resources(backend, ck)                              # attributes and ptxas
            hw_counter_window(launch, backend)                             # cuProfilerStart / Stop
            lane = launch_lane(timer, backend)
            for _ in 1:3
                e0 = launch_tick(timer, backend); launch(); launch_tock!(timer, lane, backend, e0)
            end
            v, telem = with_gpu_sampler(backend, 0.2; counters = :none) do  # a child process with NVML
                launch(); sync(); :sampled
            end
            @test m.total > 0 && r.registers > 0 && v === :sampled
        end
        @test only(cks).recording.status === :recorded && length(only(cks).launches) == 5
        @test length(only(values(launch_times(timer)))) == 3
    end

    @testset "kernel_times against LaunchTimer" begin
        timer = LaunchTimer()
        heavy() = gpudiag_heavy!(backend)(ol, xl; ndrange = 10^7)
        heavy(); sync()
        cks = compiled_kernels(backend; launches = true) do
            lane = launch_lane(timer, backend)
            for _ in 1:20
                e0 = launch_tick(timer, backend); heavy(); launch_tock!(timer, lane, backend, e0)
            end
            A = CUDA.rand(Float32, 256, 256); A * A                     # cuBLAS and cuRAND: rows that are not entries
            sync()
        end
        kt = kernel_times(cks)
        r = only(filter(r -> occursin("gpudiag_heavy", r.name), kt.rows))
        ev = GPUDiagnostics.Statistics.median(only(values(launch_times(timer))))
        # an event pair brackets the kernel plus the gap after the start event: a few µs more
        @test r.launches == 20 && 0.9 * ev <= r.median_s <= 1.01 * ev
        @test any(r -> !r.matched, kt.rows) && sum(r.launches for r in kt.rows) == kt.launches
        @test kt.overlap_s >= 0 && kt.busy_s <= kt.kernel_s + 1.0e-9 && 0 < kt.busy_s <= kt.wall_s && kt.outside_s >= 0
        @test occursin("shared", sprint(show, MIME"text/plain"(), kt)) && kernel_times(vcat(cks, cks)).rows == kt.rows
        @info "kernel_times" table = sprint(show, MIME"text/plain"(), kt) launch_timer_median_us = ev * 1e6
    end

    if gpu_device_count(backend) >= 2
        @testset "two devices" begin
            d0 = gpu_device(backend)
            data = Dict{Int, Any}()
            for d in 1:2
                gpu_device!(backend, d)
                data[d] = (CUDA.rand(Float32, 10^5), CUDA.zeros(Float32, 10^5))
            end
            gpu_device!(backend, d0)
            cks = compiled_kernels(backend; launches = true, pattern = r"gpudiag_light") do
                for d in 1:2
                    gpu_device!(backend, d)
                    x, o = data[d]
                    for _ in 1:d; gpudiag_light!(backend)(o, x; ndrange = length(o)); end
                end
            end
            gpu_device!(backend, d0)
            @test length(cks) == 2 && first(cks).recording.status === :recorded
            for ck in cks
                d = Int(CUDA.deviceid(CUDA.device(ck.kernel.ctx))) + 1
                @test length(ck.launches) == d && all(l -> l.device == d, ck.launches)
            end
        end
    end

    @testset "the same launches under Nsight Compute (skipped without it)" begin
        exe = get(ENV, "GPUDIAGNOSTICS_COUNTER_TOOL", nothing)
        st = hw_counter_status(backend; executable = exe)
        probe = joinpath(@__DIR__, "launch_probe.jl")
        workload = `$(Base.julia_cmd()) --startup-file=no --project=$(dirname(Base.active_project())) $probe`
        plain = read(workload, String)                       # unprofiled: recorded
        @test occursin("recording=recorded", plain)
        recorded_sizes = parse.(Int, split(match(r"block_sizes=([\d,]+)", plain)[1], ","))
        @test length(recorded_sizes) == 5
        if !st.available
            @info "Nsight Compute not found: cross-process block-size check skipped"
        else
            dir = mktempdir()
            cmd = hw_counter_command(backend, workload; set = :issue, dir, name = "launch_probe", executable = exe,
                profile_from_start = false)
            log = joinpath(dir, "launch_probe.log")
            @test success(pipeline(ignorestatus(cmd); stdout = log, stderr = log))
            out = read(log, String)
            @test occursin("recording=not_recorded reason=profiler_attached", out)
            ds = sort!([d for h in hw_counter_kernels(dir; name = "launch_probe") for d in h.dispatches]; by = d -> d.id)
            profiled_sizes = [d.resources["workgroup_size"] for d in ds]
            @test profiled_sizes == recorded_sizes
            @info "block sizes: recorded unprofiled vs Nsight Compute" recorded_sizes profiled_sizes
        end
    end
end
