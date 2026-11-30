# Backend conformance: every feature a backend declares through `supports` has working entry
# points of the documented shape, and every feature it does not declare fails with
# `BackendUnsupported` — never a `MethodError`, never a vendor-named string. Runs on the CPU
# backend and on a vendor-less backend in the regular tests; the same function runs against a
# real vendor backend (with a compiled kernel of that backend passed as `kernel`) in GPU CI.

using GPUDiagnostics, Test
using GPUDiagnostics: FEATURES

"""
    conformance(backend; kernel = nothing, launch = nothing, peak_threads = 2^12)

Check `backend` against its declared capabilities. `kernel` is a `CompiledKernel` of this
backend for the `:resources` / `:native_mix` / `:ir_mix` shape checks (skipped when `nothing`;
the *unsupported* checks run regardless with a placeholder kernel). `launch` is a function that
launches at least one kernel on `backend`, for the `:launch_records` check that needs a real
record (skipped when `nothing`). `peak_threads` sizes the FP64 probe.
"""
function conformance(backend; kernel = nothing, launch = nothing, peak_threads = 2^12)
    caps = capabilities(backend)
    placeholder = CompiledKernel("k", "sig", 256, nothing)
    has(f) = f in caps

    @testset "conformance: $(nameof(typeof(backend)))" begin
        @test caps ⊆ collect(FEATURES)
        @test all(f -> supports(backend, f) == supports(backend, Val(f)), FEATURES)
        @test all(f -> has(f) == supports(backend, f), FEATURES)

        @testset ":devices" begin
            if has(:devices)
                n = gpu_device_count(backend)
                @test n isa Int && n ≥ 1
                d = gpu_device(backend)
                @test d isa Int && 1 ≤ d ≤ n
                @test gpu_device!(backend, d) == d
                @test gpu_name(backend) isa AbstractString
                @test gpu_arch(backend) isa AbstractString
            else
                for f in (gpu_device_count, gpu_device, gpu_name, gpu_arch)
                    @test_throws BackendUnsupported f(backend)
                end
                @test_throws BackendUnsupported gpu_device!(backend, 1)
            end
        end

        @testset ":device_props" begin
            if has(:device_props)
                @test gpu_sm_count(backend) isa Union{Missing, Int}
                @test gpu_max_threads_per_sm(backend) isa Union{Missing, Int}
                m = gpu_memory_info(backend)
                @test all(k -> hasproperty(m, k), (:total, :free, :used))
                @test thread_fill_occupancy(backend, 1024) isa Union{Missing, Float64}
            else
                for f in (gpu_sm_count, gpu_max_threads_per_sm, gpu_memory_info)
                    @test_throws BackendUnsupported f(backend)
                end
                @test_throws BackendUnsupported thread_fill_occupancy(backend, 1024)
            end
        end

        @testset ":events" begin
            if has(:events)
                e0 = gpu_event(backend)
                e1 = gpu_event(backend)
                @test gpu_elapsed(e0, e1) isa Float64 && gpu_elapsed(e0, e1) ≥ 0
                timer = LaunchTimer()
                lane = launch_lane(timer, backend)
                t0 = launch_tick(timer, backend)
                launch_tock!(timer, lane, backend, t0)
                lt = launch_times(timer)
                @test length(lt) == 1 && length(only(values(lt))) == 1
            else
                @test_throws BackendUnsupported gpu_event(backend)
            end
        end

        @testset ":telemetry" begin
            if has(:telemetry)
                @test gpu_power(backend) isa Union{Missing, Float64}
                u = gpu_utilization(backend)
                @test hasproperty(u, :compute) && hasproperty(u, :memory)
                s = gpu_sample(backend, gpu_device(backend))
                @test all(k -> hasproperty(s, k), (:power_W, :compute_util, :mem_util, :vram_used_B))
                src = gpu_sampler_sources(backend, [gpu_device(backend)], :none)
                @test hasproperty(src, :specs) && hasproperty(src, :packages) && length(src.specs) == 1
            else
                @test_throws BackendUnsupported gpu_power(backend)
                @test_throws BackendUnsupported gpu_utilization(backend)
                @test_throws BackendUnsupported gpu_sampler_sources(backend, [1], :auto)
                @test_throws BackendUnsupported gpu_sample(backend, 1)
            end
            has(:telemetry_counters) && @test has(:telemetry)   # counters ride in the sample
        end

        @testset ":peak_flops / :fp64" begin
            if has(:peak_flops)
                p = measure_peak_flops(backend, Float32; n_threads = peak_threads, trials = 1, target_seconds = 0.01)
                @test p isa Float64 && p > 0
                if has(:fp64)
                    p64 = measure_peak_flops(backend, Float64; n_threads = peak_threads, trials = 1, target_seconds = 0.01)
                    @test p64 isa Float64 && p64 > 0
                else
                    @test_throws BackendUnsupported measure_peak_flops(backend, Float64)
                end
            else
                @test_throws BackendUnsupported measure_peak_flops(backend)
            end
        end

        @testset ":kernel_inventory" begin
            if has(:kernel_inventory)
                ks = compiled_kernels(() -> nothing, backend)
                @test ks isa Vector{<:CompiledKernel} && isempty(ks)     # nothing ran, nothing recorded
                @test compiled_kernels(() -> nothing, backend; pattern = r"no such kernel \d{9}") |> isempty
            else
                @test_throws BackendUnsupported compiled_kernels(() -> nothing, backend)
            end
        end

        @testset ":launch_records" begin
            if has(:launch_records)
                @test has(:kernel_inventory)
                ks = compiled_kernels(() -> nothing, backend; launches = true)
                @test ks isa Vector{<:CompiledKernel} && isempty(ks)
                t = kernel_times(() -> nothing, backend)         # a block that looked up nothing still has its table
                @test t isa KernelTimes && t.status === :recorded && t.wall_s > 0
                @test t.launches == 0 && t.busy_s == 0 && t.kernel_s == 0 && isempty(t.rows)   # and launched nothing
                if launch !== nothing                            # a real record, joined to its kernel
                    ks = compiled_kernels(launch, backend; launches = true)
                    @test !isempty(ks) && first(ks).recording.status === :recorded
                    @test sum(k -> length(k.launches), ks) >= 1 && first(ks).recording.launches >= 1
                    tl = kernel_times(launch, backend)
                    @test tl.launches >= 1 && any(r -> r.matched, tl.rows) && 0 <= tl.busy_s <= tl.wall_s
                end
            else
                ran = Ref(false)
                @test_throws BackendUnsupported compiled_kernels(() -> (ran[] = true), backend; launches = true)
                @test_throws BackendUnsupported kernel_times(() -> (ran[] = true), backend)
                @test !ran[]                                     # refused before f runs
            end
        end

        @testset ":resources / :occupancy" begin
            if has(:resources)
                has(:occupancy) && @test has(:resources)
                if kernel !== nothing
                    r = kernel_resources(backend, kernel)
                    @test r isa KernelResources
                    @test has(:occupancy) ? (r.occupancy isa Union{Missing, KernelOccupancy}) : ismissing(r.occupancy)
                end
            else
                @test !has(:occupancy)
                @test_throws BackendUnsupported kernel_resources(backend, placeholder)
            end
        end

        @testset ":hw_counters" begin
            if has(:hw_counters)
                collector = GPUDiagnostics.backend_counter_collector(backend)
                @test collector isa HWCounterCollector
                st = hw_counter_status(backend)
                @test st isa HWCounterAvailability && st.tool in (:ncu, :rocprofv3)
                @test ismissing(st.permitted)
                @test hw_counter_command(backend, `true`; dir = "out", name = "probe").exec ==
                    hw_counter_command(collector, `true`; dir = "out", name = "probe").exec
            else
                @test !hw_counters_available(backend)
                @test_throws BackendUnsupported hw_counter_command(backend, `true`; dir = "out", name = "probe")
            end
        end

        @testset ":counter_window" begin
            if has(:counter_window)
                @test has(:hw_counters)
                @test hw_counter_window(() -> 42, backend) == 42   # no profiler attached: a no-op range
                # Here only that nesting and failure return cleanly: test/hw_counters.jl checks the range itself on a
                # fake backend, and test/gpu/window_probe.jl a nested window under the collector.
                @test hw_counter_window(() -> hw_counter_window(() -> 7, backend), backend) == 7
                @test_throws ErrorException hw_counter_window(() -> error("x"), backend)
                @test all(w -> w.open == 0, values(GPUDiagnostics._WINDOWS))
            else
                @test_throws BackendUnsupported hw_counter_window(() -> 42, backend)
            end
        end

        @testset ":native_mix" begin
            if has(:native_mix)
                if kernel !== nothing
                    m = kernel_instruction_mix(backend, kernel; ir = false)
                    @test hasproperty(m, :counts) && hasproperty(m, :hot_loop) && m.coverage isa Float64
                end
            else
                @test_throws BackendUnsupported kernel_instruction_mix(backend, placeholder)
            end
        end

        @testset ":ir_mix" begin
            if has(:ir_mix)
                if kernel !== nothing
                    m = kernel_ir_mix(backend, kernel)
                    @test hasproperty(m, :counts) && m.total isa Int
                end
            else
                @test_throws BackendUnsupported kernel_ir_mix(backend, placeholder)
            end
        end
    end
    return caps
end
