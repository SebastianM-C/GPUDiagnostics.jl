using GPUDiagnostics
using GPUDiagnostics: _fma_chain_reference, _fma_chain_kernel!, _PEAK_CHAINS, _pairsum
using GPUDiagnostics: _static_workgroup_size, _parse_amdgpu_kernel_info, backend_wrap_kernel, _parse_ptxas_verbose
using GPUDiagnostics: _classify, _parse_machine_code, _natural_loops, FP64_CLASSES, _ir_counts, IR_FP64_CLASSES
import KernelAbstractions as KA
using KernelAbstractions: CPU, Backend, @kernel, @index
using Test
using Aqua
import LLVM     # parses the IR fixtures; loads no extension (those also need CUDA/AMDGPU and GPUCompiler)

# A KA backend with no vendor extension — exercises the "load CUDA.jl or AMDGPU.jl" fallbacks.
struct NoVendorBackend <: Backend end
include("conformance.jl")

# A dynamic KernelAbstractions kernel, for the launch-geometry prediction on the CPU backend.
@kernel function cpu_geo!(out)
    I = @index(Global, Linear)
    @inbounds out[I] = 1
end

# Stand-in for the LLVM.jl surface `GPUDiagnostics._ir_counts` uses (see the IR walker testset).
module FakeLLVM
    module API
        @enum Opcode LLVMFAdd LLVMFSub LLVMFMul LLVMFDiv LLVMFRem LLVMFNeg LLVMFCmp LLVMSIToFP LLVMUIToFP LLVMFPToSI LLVMFPToUI LLVMFPExt LLVMFPTrunc LLVMCall LLVMAdd LLVMSub LLVMMul LLVMUDiv LLVMSDiv LLVMURem LLVMSRem LLVMShl LLVMLShr LLVMAShr LLVMAnd LLVMOr LLVMXor LLVMICmp LLVMTrunc LLVMZExt LLVMSExt LLVMSelect LLVMLoad LLVMStore LLVMAtomicRMW LLVMAtomicCmpXchg LLVMBr LLVMSwitch LLVMRet LLVMUnreachable LLVMIndirectBr LLVMInvoke LLVMPHI LLVMGetElementPtr
        LLVMCanValueUseFastMathFlags(i) = Int(getfield(i, :op) in (LLVMFAdd, LLVMFSub, LLVMFMul, LLVMFDiv))
    end
    abstract type LLVMType end
    abstract type FloatingPointType <: LLVMType end   # LLVM.jl ≥ 10 type names
    struct DoubleType <: FloatingPointType end
    struct FloatType <: FloatingPointType end
    struct HalfType <: FloatingPointType end
    struct BFloatType <: FloatingPointType end
    struct IntType <: LLVMType end
    struct VectorType <: LLVMType; el::LLVMType; end
    Base.eltype(t::VectorType) = t.el
    struct Val; type::LLVMType; end
    struct Function; name::String; decl::Bool; blocks::Vector; end
    Function(name, decl) = Function(name, decl, [])
    struct Inst; op::API.Opcode; type::LLVMType; ops::Vector; callee::Union{Function, Nothing}; contract::Bool; end
    Inst(op, type, ops, callee = nothing; contract = false) = Inst(op, type, ops, callee, contract)
    fast_math(i::Inst) = (; contract = i.contract)
    struct Block; insts::Vector{Inst}; end
    struct Module; fns::Vector{Function}; end
    functions(m::Module) = m.fns
    isdeclaration(f::Function) = f.decl
    name(f::Function) = f.name
    blocks(f::Function) = f.blocks
    instructions(b::Block) = b.insts
    opcode(i::Inst) = i.op
    value_type(i::Inst) = i.type
    value_type(v::Val) = v.type
    operands(i::Inst) = i.ops
    arguments(i::Inst) = i.ops
    called_operand(i::Inst) = i.callee
end

@testset "GPUDiagnostics" begin
    @testset "Aqua" begin
        Aqua.test_all(GPUDiagnostics)
    end

    @testset "capabilities: trait, BackendUnsupported, conformance" begin
        @test FEATURES isa Tuple && allunique(FEATURES) && all(f -> f isa Symbol, FEATURES)
        @test capabilities(CPU()) == [:devices, :events, :peak_flops, :fp64, :kernel_inventory]
        @test isempty(capabilities(NoVendorBackend()))
        @test supports(CPU(), :events) && !supports(CPU(), :telemetry) && !supports(CPU(), :no_such_feature)
        e = try gpu_power(CPU()); catch err; err; end
        @test e isa BackendUnsupported && e.feature == :telemetry && e.entry == :gpu_power && e.backend === CPU()
        msg = sprint(showerror, e)
        @test occursin("gpu_power: CPU does not support :telemetry", msg) && !occursin("load", msg)
        # a known vendor backend type with nothing declared ⇒ the message names the package
        struct CUDABackend <: Backend end
        msg2 = sprint(showerror, BackendUnsupported(CUDABackend(), :telemetry, :gpu_power))
        @test occursin("load CUDA.jl to enable its extension", msg2)
        msg3 = sprint(showerror, BackendUnsupported(CPU(), :bogus, :f))
        @test occursin("not a GPUDiagnostics feature", msg3)
        conformance(CPU())
        conformance(NoVendorBackend())
    end

    @testset "device API: CPU fallbacks + vendor-less errors" begin
        @test gpu_device_count(CPU()) == 1
        @test gpu_device(CPU()) == 1
        @test gpu_device!(CPU(), 1) == 1
        @test gpu_name(CPU()) == "CPU"
        @test gpu_arch(CPU()) == "cpu"
        for f in (gpu_device_count, gpu_device, gpu_name, gpu_power, gpu_utilization,
                gpu_memory_info, gpu_sm_count, gpu_max_threads_per_sm, gpu_arch)
            @test_throws BackendUnsupported f(NoVendorBackend())
        end
        @test_throws BackendUnsupported gpu_device!(NoVendorBackend(), 1)
        @test_throws BackendUnsupported gpu_event(NoVendorBackend())
        @test_throws BackendUnsupported thread_fill_occupancy(CPU(), 1024)   # no SM count on the host
    end

    @testset "device events + LaunchTimer (CPU backend = host clock)" begin
        e0 = gpu_event(CPU()); sleep(0.01); e1 = gpu_event(CPU())
        @test 0.005 < gpu_elapsed(e0, e1) < 5.0
        @test isempty(launch_times(LaunchTimer()))
        # `nothing` timer: every hook is a no-op
        @test launch_lane(nothing, CPU()) == 0
        @test launch_tick(nothing, CPU()) === nothing
        @test launch_tock!(nothing, 0, CPU(), nothing) === nothing
        # a loop instrumented the documented way, from two tasks on the same "device"
        t = LaunchTimer()
        @sync for _ in 1:2
            Threads.@spawn begin
                lane = launch_lane(t, CPU())
                for _ in 1:3
                    e = launch_tick(t, CPU())
                    sleep(0.002)
                    launch_tock!(t, lane, CPU(), e)
                end
            end
        end
        lt = launch_times(t)
        @test collect(keys(lt)) == [1]
        @test length(lt[1]) == 6 && all(>=(0.001), lt[1])
    end

    @testset "telemetry: sources, gpu_sample, child protocol, with_gpu_sampler, stats" begin
        # vendor-less / CPU: capability errors are clear, with_gpu_sampler degrades to unsampled
        @test_throws BackendUnsupported gpu_sampler_sources(NoVendorBackend(), [1], :auto)
        @test_throws BackendUnsupported gpu_sample(NoVendorBackend(), 1)
        @test_throws BackendUnsupported gpu_sampler_sources(CPU(), [1], :auto)
        @test_throws ArgumentError with_gpu_sampler(() -> 1, CPU(), 0.1; counters = :bogus)
        @test_throws ArgumentError with_gpu_sampler(() -> 1, CPU(), 0.0)
        @test_throws ArgumentError gpu_sample(CPU(), 1; counters = :sometimes)
        r, telem = @test_logs (:warn, r"GPU telemetry unavailable") with_gpu_sampler(() -> 42, CPU(), 0.1)
        @test r == 42 && telem isa GPUTelemetry && telem.ticks == 0 && length(telem) == 0
        @test telem.columns == [:t_rel_s, :device] && telem.trace === nothing && !telem.starved && ismissing(telem.first_sample_s)
        @test isempty(gpu_telemetry_stats(telem))
        @test_throws ArgumentError with_gpu_sampler(() -> throw(ArgumentError("boom")), NoVendorBackend(), 0.1)

        # sources: spec parsing, the built-in kinds, nan for what a device does not expose
        @test_throws ErrorException sampler_source("nosuch:1", :auto)
        @test_throws ArgumentError sampler_source("sysfs:1:only", :auto)
        s1 = sampler_source("synthetic:1", :auto)
        @test s1 isa SamplerSource && GPUDiagnostics.device_id(s1) == 1 && GPUDiagnostics.close!(s1) === nothing
        nt = GPUDiagnostics.sample!(s1)
        @test nt.power_W == 100 && nt.compute_util == 0.9 && nt.sm_occupancy == 0.3 && nt.fp64_util == 0.8
        @test nt.sm_clock_MHz == 1800 && nt.mem_clock_MHz == 1200 && nt.temperature_C == 70 && nt.hotspot_C == 85
        @test nt.power_limit_W == 100 && nt.throttle_reasons == 36 && isinteger(nt.throttle_reasons)
        @test !haskey(GPUDiagnostics.sample!(sampler_source("synthetic:2", :none)), :sm_util)
        nt2 = GPUDiagnostics.sample!(sampler_source("synthetic:2", :auto))
        @test isnan(nt2.mem_util) && isnan(nt2.hotspot_C) && nt2.throttle_reasons == 0 && nt2.sm_clock_MHz == 300
        base_cols = (:power_W, :compute_util, :mem_util, :vram_used_B, :sm_clock_MHz, :mem_clock_MHz,
            :temperature_C, :hotspot_C, :power_limit_W, :throttle_reasons)
        @test keys(GPUDiagnostics.sample!(sampler_source("synthetic:2", :none))) == base_cols
        d = mktempdir()
        write(joinpath(d, "p"), "150000000\n"); write(joinpath(d, "b"), "75\n"); write(joinpath(d, "v"), "2048\n")
        # the old 5-field spec still parses: the new columns are nan
        sy = sampler_source("sysfs:3:$d/p:$d/b:-:$d/v", :auto)
        @test sy isa GPUDiagnostics.SysfsSource && GPUDiagnostics.device_id(sy) == 3
        nt = GPUDiagnostics.sample!(sy)
        @test keys(nt) == base_cols
        @test nt.power_W == 150 && nt.compute_util == 0.75 && isnan(nt.mem_util) && nt.vram_used_B == 2048
        @test isnan(nt.sm_clock_MHz) && isnan(nt.mem_clock_MHz) && isnan(nt.temperature_C) && isnan(nt.hotspot_C)
        @test isnan(nt.power_limit_W) && isnan(nt.throttle_reasons)
        # the 10-field spec: hwmon Hz / millidegree / µW files, `-` for an absent one
        write(joinpath(d, "f1"), "1850000000\n"); write(joinpath(d, "f2"), "1124000000\n")
        write(joinpath(d, "t1"), "61000\n"); write(joinpath(d, "cap"), "300000000\n")
        sy10 = sampler_source("sysfs:4:$d/p:$d/b:-:$d/v:$d/f1:$d/f2:$d/t1:-:$d/cap", :none)
        nt = GPUDiagnostics.sample!(sy10)
        @test nt.sm_clock_MHz == 1850 && nt.mem_clock_MHz == 1124 && nt.temperature_C == 61 && isnan(nt.hotspot_C)
        @test nt.power_limit_W == 300 && isnan(nt.throttle_reasons) && nt.power_W == 150
        # a partial extension (7 fields) and too many fields
        @test GPUDiagnostics.sample!(sampler_source("sysfs:4:$d/p:$d/b:-:$d/v:$d/f1:-", :none)).sm_clock_MHz == 1850
        @test_throws ArgumentError sampler_source("sysfs:4:$d/p:$d/b:-:$d/v:-:-:-:-:-:-:-", :none)
        rm(joinpath(d, "b"))
        @test isnan(GPUDiagnostics.sample!(sy).compute_util) && GPUDiagnostics.sample!(sy).power_W == 150   # transient read failure → nan, row survives

        # the throttle bitmask decoder (NVML nvmlClocksEventReason* bits)
        @test throttle_reasons(NaN) == Symbol[] && throttle_reasons(0) == Symbol[] && throttle_reasons(0.0) == Symbol[]
        @test throttle_reasons(36.0) == [:sw_power_cap, :sw_thermal_slowdown]
        @test throttle_reasons(0x1) == [:gpu_idle] && throttle_reasons(0x8 | 0x40 | 0x80) == [:hw_slowdown, :hw_thermal_slowdown, :hw_power_brake_slowdown]
        @test throttle_reasons(0x2 | 0x10 | 0x100 | 0x200 | 0x400) == [:applications_clocks_setting, :sync_boost, :display_clock_setting, :board_limit, :reliability]
        @test throttle_reasons(0x800) == [:bit_11] && throttle_reasons(0x4 | 0x1000) == [:sw_power_cap, :bit_12]
        @test length(THROTTLE_REASON_BITS) == 11 && all(b -> count_ones(b[1]) == 1, THROTTLE_REASON_BITS)
        @test_throws ArgumentError throttle_reasons(1.5)
        @test_throws ArgumentError throttle_reasons(-1)

        # gpu_sample in-process through the source cache: give the CPU backend synthetic devices
        GPUDiagnostics.gpu_sampler_sources(::CPU, ids::AbstractVector{<:Integer}, counters::Symbol) =
            (specs = ["synthetic:$i" for i in ids], packages = Base.PkgId[])
        @test gpu_sample(CPU(), 1).sm_util == 0.9 && gpu_sample(CPU()).power_W == 100
        @test !haskey(gpu_sample(CPU(), 2; counters = :none), :sm_util) && gpu_sample(CPU(), 2).power_W == 150

        # the child's argument protocol, command line and formatting
        o = GPUDiagnostics._parse_child_args(["--dt=0.25", "--ppid=12", "--stop=/tmp/x", "--counters=none", "synthetic:1", "synthetic:2"])
        @test o.dt == 0.25 && o.ppid == 12 && o.stopfile == "/tmp/x" && o.counters == :none && o.specs == ["synthetic:1", "synthetic:2"]
        @test GPUDiagnostics._parse_child_args(["--stop=/x"]).counters == :auto
        @test_throws ArgumentError GPUDiagnostics._parse_child_args(["--dt=1"])
        @test_throws ArgumentError GPUDiagnostics._parse_child_args(["--stop=/x", "--dt=0"])
        @test_throws ArgumentError GPUDiagnostics._parse_child_args(["--stop=/x", "--counters=foo"])
        cmd = GPUDiagnostics.telemetry_child_cmd(Base.PkgId[], 0.5, "/tmp/s", :auto, ["synthetic:1"])
        cs = string(cmd)
        @test occursin("--threads=1", cs) && occursin("telemetry_child_main", cs) && occursin("--counters=auto", cs) && occursin("--stop=/tmp/s", cs)
        @test occursin(string(Base.PkgId(GPUDiagnostics).uuid), cs)
        @test any(e -> startswith(e, "JULIA_LOAD_PATH="), cmd.env)
        @test GPUDiagnostics._fmt_value(NaN) == "nan" && GPUDiagnostics._fmt_value(2048.0) == "2048"
        @test GPUDiagnostics._fmt_value(0.93088) == "0.93088" && GPUDiagnostics._fmt_value(1.5e15) == "1.5e15"
        @test GPUDiagnostics._fmt_value(0.123456789) == "0.123457" && GPUDiagnostics._fmt_value(-0.5) == "-0.5"
        @test GPUDiagnostics._fixed(1788879414.9264, 3) == "1788879414.926" && GPUDiagnostics._fixed(2.9996, 3) == "3.000" && GPUDiagnostics._fixed(0.0, 2) == "0.00"
        @test GPUDiagnostics._parent_alive(getpid()) && GPUDiagnostics._parent_alive(0)
        Sys.islinux() && @test !GPUDiagnostics._parent_alive(2^22 - 1)
        @test !GPUDiagnostics._starved(6.4, 4.3, 5, 0.5)     # 4.3 s startup + full-rate ticks over a 6.4 s window
        @test GPUDiagnostics._starved(20.0, 4.0, 3, 0.5)     # ticks missing over the sampled part
        @test !GPUDiagnostics._starved(3.0, 0.5, 1, 0.5)     # too short a window to judge

        # THE REAL CHILD: a separate julia process sampling two synthetic devices
        trace = tempname() * ".tsv"
        t = @elapsed r, telem = with_gpu_sampler(CPU(), 0.1; devices = 1:2, tracefile = trace) do
            sleep(4); :done
        end
        @test r == :done && telem.trace == trace && isfile(trace) && telem.counters == :auto
        @test telem.columns == [:t_rel_s, :device, base_cols..., :sm_util, :sm_occupancy, :fp64_util]
        @test telem.ticks >= 5 && length(telem) == 2 * telem.ticks && size(telem.samples) == (2 * telem.ticks, 15)
        @test 0 < telem.first_sample_s < 4 && !telem.starved && telem.window >= 4 && t < 12
        @test all(∈((1.0, 2.0)), telem[:device]) && all(∈((100.0, 150.0)), telem[:power_W])
        @test count(isnan, telem[:mem_util]) == telem.ticks && count(isnan, telem[:fp64_util]) == telem.ticks
        @test all(∈((36.0, 0.0)), telem[:throttle_reasons]) && count(isnan, telem[:hotspot_C]) == telem.ticks
        @test all(∈((1800.0, 300.0)), telem[:sm_clock_MHz]) && all(==(1200.0), telem[:mem_clock_MHz])
        @test throttle_reasons(maximum(telem[:throttle_reasons])) == [:sw_power_cap, :sw_thermal_slowdown]
        @test_throws KeyError telem[:nope]
        @test haskey(telem, :sm_util) && !haskey(telem, :nope) && keys(telem) == telem.columns
        @test occursin("rows", sprint(show, telem))
        @test startswith(readline(trace), "# epoch_s\tdevice\tpower_W\tcompute_util\tmem_util\tvram_used_B\tsm_clock_MHz\tmem_clock_MHz\ttemperature_C\thotspot_C\tpower_limit_W\tthrottle_reasons\tsm_util")
        @test length(split(readlines(trace)[2], '\t')) == 15
        @test split(readlines(trace)[2], '\t')[12] == "36"   # the bitmask travels as a plain integer
        st = gpu_telemetry_stats(telem)
        @test st["samples"] == telem.ticks && st["busy_samples"] == telem.ticks
        @test st["power_W_mean"] ≈ 125 && st["power_W_peak"] == 150 && st["power_W_busy_mean"] == 100
        @test st["compute_util_mean"] ≈ 0.5 && st["compute_util_peak"] == 0.9
        @test st["sm_occupancy_busy_mean"] ≈ 0.3 && st["sm_occupancy_mean"] ≈ 0.2 && st["sm_occupancy_peak"] == 0.3
        @test st["fp64_util_mean"] ≈ 0.8 && st["fp64_util_busy_mean"] ≈ 0.8 && st["mem_util_mean"] ≈ 0.5
        @test st["vram_used_B_peak"] == 2000 && st["vram_used_B_mean"] == 1500
        @test st["power_W_busy_median"] == 100 && st["sm_clock_MHz_busy_median"] == 1800 && st["throttle_reasons_busy_median"] == 36
        @test st["temperature_C_mean"] ≈ 55 && st["temperature_C_busy_mean"] == 70 && st["hotspot_C_peak"] == 85
        @test st["power_limit_W_mean"] ≈ 125 && st["hotspot_C_busy_median"] == 85
        @test st["power_capped_fraction"] == 1.0   # busy device 1 sits exactly at its 100 W limit
        # power_capped_fraction / busy median on a handcrafted table: 2 of 3 busy rows at the cap, the
        # idle row and the nan-limit row do not count; no power_limit_W column ⇒ no stat
        hc(cols, m) = GPUTelemetry(cols, m, size(m, 1), 1.0, 5.0, 0.1, false, nothing, :none)
        ht = hc([:t_rel_s, :device, :power_W, :compute_util, :power_limit_W],
            [0 1 290.0 0.9 300; 1 1 300 0.9 300; 2 1 200 0.9 300; 3 1 299 0.1 300; 4 1 300 0.9 NaN])
        hs = gpu_telemetry_stats(ht)
        @test hs["power_capped_fraction"] ≈ 2 / 3 && hs["busy_samples"] == 4
        @test hs["power_W_busy_median"] == 295 && hs["power_W_busy_mean"] == 272.5   # median of 290, 300, 200, 300 (even count)
        @test hs["power_limit_W_busy_median"] == 300 && !haskey(hs, "power_W_median")
        @test !haskey(gpu_telemetry_stats(hc([:t_rel_s, :device, :power_W, :compute_util], [0 1 290.0 0.9])), "power_capped_fraction")
        @test !haskey(st, "t_rel_s_mean") && !haskey(st, "device_mean")
        st2 = gpu_telemetry_stats(telem; busy_column = :sm_occupancy, busy_threshold = 0.05)
        @test st2["busy_samples"] == length(telem) && st2["power_W_busy_mean"] ≈ 125 && st2["power_W_busy_median"] ≈ 125
        @test st2["power_capped_fraction"] == 1.0
        st3 = gpu_telemetry_stats(telem; busy_column = :absent)
        @test st3["busy_samples"] == 0 && !haskey(st3, "power_W_busy_median") && !haskey(st3, "power_capped_fraction")
        rm(trace; force = true)
        # counters = :none ⇒ base columns only; no tracefile ⇒ temp trace removed
        r, telem = with_gpu_sampler(CPU(), 0.1; counters = :none) do
            sleep(3); 1
        end
        @test r == 1 && telem.columns == [:t_rel_s, :device, base_cols...]
        @test telem.ticks >= 3 && telem.counters == :none && telem.trace === nothing

        # trace parser + plausibility gate on a handcrafted file
        f = tempname(); t0 = time() - 10
        open(f, "w") do io
            println(io, "$(t0 + 0.5)\t1\t1\t1\t1\t1")                        # before the header → ignored
            println(io, "# epoch_s\tdevice\tpower_W\tcompute_util\tmem_util\tvram_used_B\tsm_occupancy")
            println(io, "# a comment the child left")
            println(io, "$(t0 + 1)\t1\t100\t0.9\tnan\t1000\t0.3")             # good, nan kept
            println(io, "$(t0 + 1)\t2\t150\t0.1\t0.5\t2000\t0.1")             # good
            println(io, "torn\trow")                                           # torn
            println(io, "$(t0 + 2)\t1\t100\t7.0\t0.5\t1000\t0.3")             # util out of range
            println(io, "$(t0 + 2)\t1\t100\t0.9\t0.5\t3.0e20\t0.3")           # glued VRAM+epoch
            println(io, "$(t0 + 2)\t1\t9000\t0.9\t0.5\t1000\t0.3")            # 9 kW
            println(io, "$(t0 + 2)\t0\t100\t0.9\t0.5\t1000\t0.3")             # device 0
            println(io, "$(t0 - 100)\t1\t100\t0.9\t0.5\t1000\t0.3")           # outside the window
            println(io, "$(t0 + 3)\t1\t100\t0.9\t0.5\t1000\t1.5")             # occupancy > 1
            println(io, "$(t0 + 3)\t1\t100\t0.9\t0.5\t1000")                  # short row
            println(io, "$(t0 + 3)\t1\t100\t0.9\t0.5\t1000\t0.25")            # good
        end
        cols, rows = GPUDiagnostics._parse_trace(f, t0)
        @test cols == [:t_rel_s, :device, :power_W, :compute_util, :mem_util, :vram_used_B, :sm_occupancy]
        @test length(rows) == 3 && rows[1][1] ≈ 1 && rows[3][1] ≈ 3 && isnan(rows[1][5]) && rows[2][2] == 2
        @test GPUDiagnostics._parse_trace(tempname(), t0) == ([:t_rel_s, :device], Vector{Float64}[])
        rm(f)
        # plausibility gates of the new columns
        pr(cols, vals) = GPUDiagnostics._plausible_row(cols, vals)
        newcols = [:t_rel_s, :device, :sm_clock_MHz, :mem_clock_MHz, :temperature_C, :hotspot_C, :power_limit_W, :throttle_reasons]
        @test pr(newcols, [0.0, 1, 1800, 1200, 70, 85, 300, 36]) && pr(newcols, [0.0, 1, NaN, NaN, NaN, NaN, NaN, NaN])
        @test !pr(newcols, [0.0, 1, 25000, 1200, 70, 85, 300, 36]) && !pr(newcols, [0.0, 1, 1800, -1, 70, 85, 300, 36])
        @test !pr(newcols, [0.0, 1, 1800, 1200, 250, 85, 300, 36]) && !pr(newcols, [0.0, 1, 1800, 1200, 70, -60, 300, 36])
        @test !pr(newcols, [0.0, 1, 1800, 1200, 70, 85, 9000, 36]) && !pr(newcols, [0.0, 1, 1800, 1200, 70, 85, 300, 36.5])
        @test !pr(newcols, [0.0, 1, 1800, 1200, 70, 85, 300, -1])

        # a child whose sources cannot be opened exits without rows ⇒ warning, empty telemetry, no trace left
        Base.delete_method(only(methods(GPUDiagnostics.gpu_sampler_sources, (CPU, AbstractVector{<:Integer}, Symbol))))
        GPUDiagnostics.gpu_sampler_sources(::CPU, ids::AbstractVector{<:Integer}, counters::Symbol) =
            (specs = ["bogus:$i" for i in ids], packages = Base.PkgId[])
        trace2 = tempname() * ".tsv"
        r, telem = @test_logs (:warn, r"produced no samples") match_mode = :any with_gpu_sampler(CPU(), 0.1; tracefile = trace2) do
            sleep(2.5); 7
        end
        @test r == 7 && telem.ticks == 0 && !isfile(trace2) && !isfile(trace2 * ".stderr") && telem.window >= 2.5
        Base.delete_method(only(methods(GPUDiagnostics.gpu_sampler_sources, (CPU, AbstractVector{<:Integer}, Symbol))))
        @test_throws BackendUnsupported gpu_sampler_sources(CPU(), [1], :auto)
        empty!(GPUDiagnostics._SOURCE_CACHE)
    end

    @testset "measured FP64 peak: FMA-chain probe (CPU backend) + host peakflops" begin
        n = 64
        out = zeros(n); seed = Float64.(0:(n - 1))
        for C in (1, 4, 8, 16)
            _fma_chain_kernel!(CPU(), 16)(out, seed, Int32(1000), Val(C); ndrange = n)
            @test all(i -> isapprox(out[i], _fma_chain_reference(seed[i], 1000; chains = C); rtol = 1.0e-12), 1:n)
        end
        @test _PEAK_CHAINS == (4, 8, 16)
        @test _pairsum((1.0, 2.0, 3.0, 4.0, 5.0)) == (1.0 + 2.0) + ((3.0 + 4.0) + 5.0)
        p = measure_peak_flops(CPU(); n_threads = 4096, trials = 2, target_seconds = 0.02)
        p32 = measure_peak_flops(CPU(), Float32; n_threads = 4096, trials = 2, target_seconds = 0.02)
        @test p32 isa Float64 && p32 > 0
        out32 = zeros(Float32, n); seed32 = Float32.(0:(n - 1))
        _fma_chain_kernel!(CPU(), 16)(out32, seed32, Int32(1000), Val(8); ndrange = n)
        @test all(i -> isapprox(out32[i], _fma_chain_reference(seed32[i], 1000); rtol = 1.0e-5), 1:n)
        # the full record: geometry sweep, winner, capacity (missing on the CPU backend)
        pr = peak_flops_probe(CPU(); chains = (4, 8), n_threads = (2048, 4096), trials = 2, target_seconds = 0.02)
        @test pr isa PeakProbe && Float64(pr) == pr.flops > 0
        @test pr.eltype == :Float64 && pr.chains in (4, 8) && pr.n_threads in (2048, 4096)
        @test pr.sweep_chains == [4, 4, 8, 8] && pr.sweep_n_threads == [2048, 4096, 2048, 4096]
        @test length(pr.sweep_flops) == 4 && pr.flops ≥ maximum(pr.sweep_flops)
        @test ismissing(pr.capacity) && pr.trials == 2 && pr.workgroup == 256 && pr.best_s > 0
        # :auto on a backend without device props falls back to the fixed launch size
        pa = peak_flops_probe(CPU(); chains = 4, trials = 1, target_seconds = 0.01)
        @test pa.sweep_n_threads == [GPUDiagnostics._PEAK_THREADS_FALLBACK] && pa.chains == 4
        d = diagnostics_dict(pr; prefix = "peak_probe_")
        @test d["peak_probe_flops"] == pr.flops && d["peak_probe_chains"] == pr.chains
        @test d["peak_probe_eltype"] == "Float64" && d["peak_probe_sweep_flops"] == pr.sweep_flops
        @test !haskey(d, "peak_probe_capacity") && d["gpudiagnostics_schema"] == GPUDIAGNOSTICS_SCHEMA
        @test occursin("TFLOP/s", sprint(show, pr)) && occursin("←", sprint(show, MIME"text/plain"(), pr))
        # GEMM reference on the host BLAS
        g = measure_gemm_flops(CPU(); n = 128, trials = 2)
        @test g isa Float64 && g > 1.0e7
        @test_throws ArgumentError measure_gemm_flops(CPU(); n = 0)
        # a backend without :fp64 can still probe Float32
        struct NoFP64Backend <: Backend end
        GPUDiagnostics.supports(::NoFP64Backend, ::Val{:peak_flops}) = true
        e64 = try measure_peak_flops(NoFP64Backend()); catch err; err; end
        @test e64 isa BackendUnsupported && e64.feature == :fp64
        eg = try measure_gemm_flops(NoFP64Backend()); catch err; err; end
        @test eg isa BackendUnsupported && eg.feature == :fp64
        @test isfinite(p) && p > 1.0e7
        @test_throws ArgumentError measure_peak_flops(CPU(); trials = 0)
        @test_throws ArgumentError peak_flops_probe(CPU(); chains = 0)
        @test_throws ArgumentError peak_flops_probe(CPU(); n_threads = 0)
    end

    @testset "compile-time resource report" begin
        # CPU backend compiles nothing; vendor-less backends error
        ran = Ref(0)
        @test compiled_kernels(() -> ran[] += 1, CPU()) == CompiledKernel[] && ran[] == 1   # f runs, nothing recorded
        @test isempty(compiled_kernels(() -> nothing, CPU(); pattern = r"anything"))
        @test kernel_resources(() -> nothing, CPU(); pattern = r"anything") == []
        @test_throws BackendUnsupported kernel_resources(CPU(), CompiledKernel("k", "sig", 256, nothing))
        @test_throws BackendUnsupported compiled_kernels(() -> ran[] += 1, NoVendorBackend())
        @test ran[] == 1                                # an unsupported backend does not run f

        # static workgroup size from a KA kernel signature (what mkcontext + StaticSize produce)
        CI1 = CartesianIndices{1, Tuple{Base.OneTo{Int}}}
        # KA 0.10 appended type parameters (CompilerMetadata: Launch, Subgroups; NDRange: Mapping); fill them with Nothing
        concrete(T, ps...) = T{ps..., ntuple(_ -> Nothing, length(Base.unwrap_unionall(T).parameters) - length(ps))...}
        ctx(W) = concrete(KA.CompilerMetadata, KA.NDIteration.DynamicSize, KA.NDIteration.DynamicCheck, Nothing, CI1,
            concrete(KA.NDIteration.NDRange, 1, KA.NDIteration.DynamicSize, W, CI1, Nothing))
        @test _static_workgroup_size(Tuple{ctx(KA.NDIteration.StaticSize{(256,)}), Int}) == 256
        @test _static_workgroup_size(Tuple{ctx(KA.NDIteration.StaticSize{(16, 16)}), Int}) == 256
        @test _static_workgroup_size(Tuple{ctx(KA.NDIteration.DynamicSize), Int}) === nothing
        @test _static_workgroup_size(Tuple{Int, Float64}) === nothing
        @test _static_workgroup_size(Tuple{}) === nothing

        # CompiledKernel from a vendor-shaped kernel object K{F, TT}: name + signature + workgroup
        struct FakeKernel{F, TT}
            f::F
        end
        closure = let x = 1; i -> x + i; end
        fk = FakeKernel{typeof(closure), Tuple{ctx(KA.NDIteration.StaticSize{(128,)}), typeof(closure), Int}}(closure)
        ck = backend_wrap_kernel(fk)
        @test ck isa CompiledKernel && ck.workgroup_size == 128 && ck.kernel === fk
        @test ck.name == string(nameof(typeof(closure)))
        @test occursin("StaticSize{(128,)}", ck.signature)
        @test occursin("workgroup_size = 128", sprint(show, ck))

        # AMD ISA dump parser: the LLVM "; Kernel info:" comment block + the code-object metadata
        asm = """
        ; -- End function
        \t.amdhsa_next_free_vgpr 123
        ; Kernel info:
        ; codeLenInByte = 42124
        ; TotalNumSgprs: 107
        ; NumVgprs: 123
        ; ScratchSize: 584
        ; LDSByteSize: 65536 bytes/workgroup (compile time only)
        ; Occupancy: 10
        \t.amdgpu_metadata
        ---
        amdhsa.kernels:
          - .group_segment_fixed_size: 65536
            .kernarg_segment_size: 1016
            .max_flat_workgroup_size: 1024
            .private_segment_fixed_size: 584
            .sgpr_count:     107
            .sgpr_spill_count: 83
            .vgpr_count:     123
            .vgpr_spill_count: 0
            .wavefront_size: 32
        \t.end_amdgpu_metadata
        """
        info = _parse_amdgpu_kernel_info(asm)
        @test info["vgpr_count"] == 123 && info["sgpr_count"] == 107
        @test info["sgpr_spill_count"] == 83 && info["vgpr_spill_count"] == 0
        @test info["scratch_bytes"] == 584 && info["lds_bytes"] == 65536
        @test info["occupancy_waves_per_simd"] == 10 && info["code_bytes"] == 42124
        @test info["max_flat_workgroup_size"] == 1024 && info["wavefront_size"] == 32
        @test info["kernarg_bytes"] == 1016 && !haskey(info, "agpr_count")
        @test isempty(_parse_amdgpu_kernel_info("s_endpgm\n"))

        # ptxas --verbose parser: entry-function frame/spill split + out-of-line functions
        log = """
        ptxas info    : 256 bytes gmem
        ptxas info    : Compiling entry function '_Z23gpu__forindices_global_16CompilerMetadata' for 'sm_120a'
        ptxas info    : Function properties for _Z23gpu__forindices_global_16CompilerMetadata
            1712 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
        ptxas info    : Used 128 registers, used 0 barriers, 1712 bytes cumulative stack size
        ptxas info    : Compile time = 93.809 ms
        ptxas info    : Function properties for gpu_report_exception
            0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
        ptxas info    : Function properties for julia_GPUCubicSpline_15704
            0 bytes stack frame, 0 bytes spill stores, 8 bytes spill loads
        ptxas info    : Function properties for julia__140_15713
            0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
        """
        pi = _parse_ptxas_verbose(log)
        @test pi["stack_frame_bytes"] == 1712 && pi["spill_store_bytes"] == 0 && pi["spill_load_bytes"] == 0
        @test pi["ptxas_registers"] == 128 && pi["cumulative_stack_bytes"] == 1712
        @test pi["ptxas_functions"] == ["gpu_report_exception", "julia_GPUCubicSpline_15704", "julia__140_15713"]
        @test !haskey(pi, "ptxas_entry")
        # the functions assembled out of line: device functions and the exception path, separately
        @test pi["callee_spill_store_bytes"] == 0 && pi["callee_spill_load_bytes"] == 8
        @test pi["exception_helper_spill_store_bytes"] == 0 && pi["exception_helper_spill_load_bytes"] == 0
        @test pi["callee_stack_frame_bytes_max"] == 0
        pc = _parse_ptxas_verbose("""
        ptxas info    : Compiling entry function '_Z1k' for 'sm_89'
        ptxas info    : Function properties for _Z1k
            184 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
        ptxas info    : Used 32 registers, used 0 barriers, 184 bytes cumulative stack size
        ptxas info    : Function properties for julia_spilling_callee_2703
            64 bytes stack frame, 336 bytes spill stores, 344 bytes spill loads
        ptxas info    : Function properties for gpu_report_exception
            96 bytes stack frame, 24 bytes spill stores, 32 bytes spill loads
        ptxas info    : Function properties for julia_throw_boundserror_1537
            0 bytes stack frame, 4 bytes spill stores, 0 bytes spill loads
        """)
        @test (pc["stack_frame_bytes"], pc["spill_store_bytes"], pc["spill_load_bytes"]) == (184, 8, 8)   # the entry function's, as before
        @test (pc["callee_spill_store_bytes"], pc["callee_spill_load_bytes"]) == (336, 344)
        @test (pc["exception_helper_spill_store_bytes"], pc["exception_helper_spill_load_bytes"]) == (28, 32)
        @test pc["callee_stack_frame_bytes_max"] == 64       # among the device functions: the helper's 96 B frame is not one
        # a second entry in the log is another kernel: only the first one's figures are read
        two = _parse_ptxas_verbose("""
        ptxas info    : Compiling entry function 'b' for 'sm_89'
        ptxas info    : Function properties for b
            16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
        ptxas info    : Used 4 registers, used 0 barriers
        ptxas info    : Compiling entry function 'a' for 'sm_89'
        ptxas info    : Function properties for a
            32 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
        ptxas info    : Used 8 registers, used 0 barriers
        """)
        @test (two["stack_frame_bytes"], two["ptxas_registers"]) == (16, 4)
        # ... and with several entries, which of them calls a device function is not known: no callee keys
        @test !haskey(two, "ptxas_functions") && !haskey(two, "callee_spill_store_bytes")
        between = _parse_ptxas_verbose("""
        ptxas info    : Compiling entry function 'unrelated' for 'sm_89'
        ptxas info    : Function properties for unrelated
            0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
        ptxas info    : Function properties for helper
            64 bytes stack frame, 8 bytes spill stores, 8 bytes spill loads
        ptxas info    : Compiling entry function 'caller' for 'sm_89'
        ptxas info    : Function properties for caller
            16 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
        """)
        @test between["stack_frame_bytes"] == 0 && !haskey(between, "callee_stack_frame_bytes_max") && !haskey(between, "ptxas_functions")
        # a function named without its figures (a log cut short): no callee totals, not zeros
        cut = _parse_ptxas_verbose("""
        ptxas info    : Compiling entry function 'k' for 'sm_89'
        ptxas info    : Function properties for k
            0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
        ptxas info    : Used 8 registers, used 0 barriers
        ptxas info    : Function properties for callee
        """)
        @test cut["ptxas_functions"] == ["callee"] && cut["spill_store_bytes"] == 0 && !haskey(cut, "callee_spill_store_bytes")
        @test isempty(_parse_ptxas_verbose("ptxas fatal   : Unresolved extern function\n"))
        # CUDA 13 ptxas may leave the cumulative stack off the register line
        p0 = _parse_ptxas_verbose("ptxas info    : Compiling entry function '_Z1k' for 'sm_120a'\nptxas info    : Function properties for _Z1k\n    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads\nptxas info    : Used 10 registers, used 0 barriers\n")
        @test p0["ptxas_registers"] == 10 && !haskey(p0, "cumulative_stack_bytes")
        @test p0["callee_spill_store_bytes"] == 0 && p0["exception_helper_spill_load_bytes"] == 0   # no callees: zeros, not absent
        # comment-only dumps (no metadata) still yield the figures; CDNA's AGPR line is picked up
        info2 = _parse_amdgpu_kernel_info("; NumSgprs: 40\n; NumVgprs: 64\n; NumAgprs: 8\n; TotalNumVgprs: 72\n; ScratchSize: 0\n; Occupancy: 8\n")
        @test info2["sgpr_count"] == 40 && info2["agpr_count"] == 8 && info2["total_vgpr_count"] == 72 && info2["scratch_bytes"] == 0

        # kernel_resources arithmetic on a fake GPU backend: occupancy = active warps / capacity
        struct FakeGPU <: Backend end
        for f in (:kernel_inventory, :resources, :occupancy)
            @eval GPUDiagnostics.supports(::FakeGPU, ::Val{$(QuoteNode(f))}) = true
        end
        GPUDiagnostics.backend_record_kernels(f, ::FakeGPU) = (f(); [ck])
        GPUDiagnostics.backend_kernel_attributes(::FakeGPU, k::FakeKernel) =
            (; registers = 123, local_mem_bytes = 584, shared_mem_bytes = 65536, const_mem_bytes = -1, max_threads_per_block = 1024)
        GPUDiagnostics.backend_kernel_occupancy(::FakeGPU, k::FakeKernel, block_size::Int) =
            (; active_blocks_per_sm = min(65536 ÷ 65536, 2048 ÷ block_size), warp_size = 32, max_threads_per_sm = 2048, shared_mem_per_sm = 65536)
        GPUDiagnostics.backend_kernel_isa_info(::FakeGPU, c::CompiledKernel{<:FakeKernel}) = Dict{String, Any}("vgpr_count" => 123)
        @test length(compiled_kernels(() -> nothing, FakeGPU())) == 1
        @test length(compiled_kernels(() -> nothing, FakeGPU(); pattern = "StaticSize")) == 1
        @test isempty(compiled_kernels(() -> nothing, FakeGPU(); pattern = r"no such kernel"))
        @test only(kernel_resources(() -> nothing, FakeGPU(); pattern = "StaticSize")).registers == 123
        r = kernel_resources(FakeGPU(), ck)
        @test r.block_size == 128                      # defaults to the static workgroup size
        @test r.registers == 123 && r.local_mem_bytes == 584 && r.shared_mem_bytes == 65536
        @test ismissing(r.const_mem_bytes) && r.max_threads_per_block == 1024   # HIP's −1 ⇒ missing
        @test r isa KernelResources && r.occupancy isa KernelOccupancy
        @test r.occupancy.active_blocks_per_sm == 1 && r.occupancy.warp_size == 32 && r.occupancy.max_warps_per_sm == 64
        @test r.occupancy.active_warps_per_sm == 4 && r.occupancy.fraction ≈ 4 / 64
        txt = sprint(show, MIME"text/plain"(), r)
        @test occursin("registers", txt) && occursin("4/64 warps per SM", txt) && occursin("const_mem_bytes       — (not reported)", txt)
        @test occursin("vgpr_count = 123", txt) && occursin("KernelResources(", sprint(show, r))
        @test r.isa["vgpr_count"] == 123 && r.name == ck.name && r.signature == ck.signature
        r2 = kernel_resources(FakeGPU(), ck; block_size = 1024)
        @test r2.occupancy.active_warps_per_sm == 32 && r2.occupancy.fraction ≈ 0.5
        @test_throws ArgumentError kernel_resources(FakeGPU(), ck; block_size = 0)
        struct FakeNoOccGPU <: Backend end
        GPUDiagnostics.supports(::FakeNoOccGPU, ::Val{:resources}) = true
        GPUDiagnostics.backend_kernel_attributes(::FakeNoOccGPU, k::FakeKernel) =
            (; registers = missing, local_mem_bytes = 0, shared_mem_bytes = 0, const_mem_bytes = missing, max_threads_per_block = 1024)
        r3 = kernel_resources(FakeNoOccGPU(), ck)      # no :occupancy capability ⇒ the hook is never called
        @test ismissing(r3.registers) && ismissing(r3.const_mem_bytes) && ismissing(r3.occupancy)
        @test occursin("no occupancy calculator", sprint(show, MIME"text/plain"(), r3))
        # :occupancy declared but the runtime reports no capacity ⇒ missing too
        struct FakeZeroCapGPU <: Backend end
        GPUDiagnostics.supports(::FakeZeroCapGPU, ::Val{:resources}) = true
        GPUDiagnostics.supports(::FakeZeroCapGPU, ::Val{:occupancy}) = true
        GPUDiagnostics.backend_kernel_attributes(::FakeZeroCapGPU, k::FakeKernel) =
            (; registers = 1, local_mem_bytes = 0, shared_mem_bytes = 0, const_mem_bytes = 0, max_threads_per_block = 1024)
        GPUDiagnostics.backend_kernel_occupancy(::FakeZeroCapGPU, k::FakeKernel, block_size::Int) =
            (; active_blocks_per_sm = 0, warp_size = 32, max_threads_per_sm = 0, shared_mem_per_sm = 0)
        @test ismissing(kernel_resources(FakeZeroCapGPU(), ck).occupancy)
        @test length(kernel_resources(() -> nothing, FakeGPU(); pattern = "StaticSize")) == 1

        # where the block size comes from
        @test r.block_size_source === :static && isempty(r.launched_block_sizes) && r2.block_size_source === :given
        @test occursin("(static)", sprint(show, r)) && occursin("the static workgroup size", txt)
        choose = GPUDiagnostics._choose_block_size
        @test choose((;)) == (256, :assumed)
        @test choose((; suggested = 768)) == (768, :suggested)
        @test choose((; launched = 384, suggested = 768)) == (384, :launched)
        @test choose((; predicted = 700, launched = 384, suggested = 768)) == (700, :predicted)
        @test choose((; static = 128, predicted = 700, launched = 384)) == (128, :static)
        @test choose((; given = 64, static = 128)) == (64, :given)
        @test choose((; given = nothing, static = nothing, launched = nothing, suggested = Returns(nothing))) == (256, :assumed)
        called = Ref(false)                                   # later candidates are not computed
        @test choose((; static = 128, suggested = () -> (called[] = true; 768))) == (128, :static) && !called[]
        @test [s for s in BLOCK_SIZE_SOURCES] == [:given, :static, :predicted, :launched, :suggested, :assumed]
        launch(b) = KernelLaunch(b, (10, 1, 1), 0.0, 1.0e-6, 1, 1)
        sizes = GPUDiagnostics._launched_block_sizes
        @test sizes([launch((768, 1, 1)), launch((96, 8, 1)), launch((1024, 1, 1)), launch((128, 1, 1))]) ==
            [768 => 2, 1024 => 1, 128 => 1]                   # most launches first, ties to the larger
        @test isempty(sizes(KernelLaunch[]))
        # a dynamic kernel: launched, suggested, predicted, assumed
        dk = FakeKernel{typeof(closure), Tuple{ctx(KA.NDIteration.DynamicSize), typeof(closure), Int}}(closure)
        dck = backend_wrap_kernel(dk)
        @test dck.workgroup_size === nothing && dck.launches === nothing && dck.recording === nothing
        @test kernel_resources(FakeGPU(), dck).block_size_source === :assumed     # no suggestion hook
        @test kernel_resources(FakeGPU(), dck; ndrange = 1000).block_size_source === :assumed   # nor a prediction
        GPUDiagnostics.backend_suggested_block_size(::FakeGPU, k::FakeKernel) = 640
        rs = kernel_resources(FakeGPU(), dck)
        @test (rs.block_size, rs.block_size_source) == (640, :suggested) && occursin("not a launch", sprint(show, MIME"text/plain"(), rs))
        @test kernel_resources(FakeNoOccGPU(), dck).block_size_source === :assumed   # no :occupancy: the hook is not asked
        rec = LaunchRecording(:recorded, nothing, "", 1.0, 3, Pair{String, KernelLaunch}[], 3.0e-6, 3.0e-6)
        lck = CompiledKernel(dck.name, dck.signature, nothing, dk, [launch((384, 1, 1)), launch((384, 1, 1)), launch((512, 1, 1))], rec)
        rl = kernel_resources(FakeGPU(), lck)
        @test (rl.block_size, rl.block_size_source) == (384, :launched) && rl.launched_block_sizes == [384 => 2, 512 => 1]
        @test occursin("384 ×2, 512 ×1", sprint(show, MIME"text/plain"(), rl)) && occursin("3 launches", sprint(show, lck))
        dl = diagnostics_dict(rl; prefix = "kernel_")
        @test dl["kernel_block_size_source"] == "launched" && dl["kernel_launched_block_sizes"] == [384, 512] &&
            dl["kernel_launched_block_size_launches"] == [2, 1]
        @test !haskey(diagnostics_dict(rs), "launched_block_sizes") && diagnostics_dict(rs)["block_size_source"] == "suggested"
        rg = kernel_resources(FakeGPU(), lck; block_size = 128)          # given, and the launches still listed
        @test rg.block_size_source === :given && rg.launched_block_sizes == [384 => 2, 512 => 1]
        GPUDiagnostics.backend_predicted_block_size(::FakeGPU, c::CompiledKernel{<:FakeKernel}, nd::Tuple) = prod(nd) < 768 ? prod(nd) : 768
        rp = kernel_resources(FakeGPU(), lck; ndrange = (10, 10))
        @test (rp.block_size, rp.block_size_source) == (100, :predicted)
        @test kernel_resources(FakeGPU(), lck; ndrange = 5000).block_size == 768
        @test kernel_resources(FakeGPU(), ck; ndrange = 5000).block_size_source === :static   # static wins
        @test_throws ArgumentError kernel_resources(FakeGPU(), lck; ndrange = (10, 0))
        @test_throws ArgumentError kernel_resources(FakeGPU(), lck; ndrange = 2.5)
        @test_throws ArgumentError kernel_resources(FakeGPU(), lck; block_size = -1)
        # the launch-geometry prediction: what it refuses, and a static size answered without the backend
        geo = GPUDiagnostics._ka_launch_block_size
        never(n) = error("the tuning is not asked for a static size")
        sk = CompiledKernel("k", "sig", 128, FakeKernel{typeof(sin), Tuple{ctx(KA.NDIteration.StaticSize{(128,)}), Int}}(sin))
        @test geo(CPU(), sk, (1000,), never; checked = true) == 128
        @test_throws ArgumentError geo(CPU(), sk, (10, 10), never; checked = true)     # compiled for one dimension
        notka = CompiledKernel("k", "sig", nothing, FakeKernel{typeof(sin), Tuple{Int}}(sin))
        @test_throws ArgumentError geo(CPU(), notka, (1000,), never; checked = true)   # not a KernelAbstractions kernel
        @test_throws ArgumentError geo(CPU(), dck, (1000,), never; checked = true)     # a closure that carries state
        # an unchecked KernelAbstractions version: no prediction, and the kernel's layout is not read, so
        # nothing throws for a layout reason (an invalid ndrange still throws, in kernel_resources)
        dyn1 = CompiledKernel("k", "sig", nothing, FakeKernel{typeof(sin), Tuple{ctx(KA.NDIteration.DynamicSize), Int}}(sin))
        @test all(c -> geo(CPU(), c..., never; checked = false) === nothing,
            ((dyn1, (1000,)), (sk, (1000,)), (sk, (10, 10)), (notka, (1000,)), (dck, (1000,))))
        # the gate: exact released versions of KernelAbstractions and of the vendor package, nothing in between
        pc = GPUDiagnostics._prediction_checked
        @test pc(:CUDA, v"6.5.1", v"0.10.9") && pc(:CUDA, v"6.6.0", v"0.10.9") && pc(:CUDA, v"6.5.1", v"0.10.7") && pc(:CUDA, v"6.5.1", v"0.10.8")
        @test pc(:AMDGPU, v"2.12.0", v"0.10.7") && pc(:AMDGPU, v"2.13.1", v"0.10.9")
        @test !pc(:CUDA, v"6.5.1", v"0.10.9-rc1") && !pc(:CUDA, v"6.5.1", v"0.10.10") && !pc(:CUDA, v"6.5.1", v"0.10.6")
        @test !pc(:CUDA, v"6.5.2", v"0.10.9") && !pc(:CUDA, v"6.5.1-DEV", v"0.10.9") && !pc(:AMDGPU, v"2.13.0", v"0.10.9")
        @test !pc(:Metal, v"1.0.0", v"0.10.9") && !pc(:CUDA, v"6.5.1", nothing) && !pc(:CUDA, nothing, v"0.10.9")
        # every invalid ndrange is an ArgumentError, whatever the version and next to block_size
        @test_throws ArgumentError kernel_resources(FakeGPU(), lck; ndrange = big(2)^70)
        @test_throws ArgumentError kernel_resources(FakeGPU(), lck; ndrange = (2, big(2)^70), block_size = 64)
        @test_throws ArgumentError kernel_resources(FakeGPU(), lck; ndrange = (10, 0), block_size = 64)
        @test_throws ArgumentError kernel_resources(FakeGPU(), lck; ndrange = 2.5, block_size = 64)
        @test (@test_logs (:warn, r"the ndrange was not used, the block size is assumed") kernel_resources(FakeNoOccGPU(), dck; ndrange = 1000)).block_size_source === :assumed
        @test_logs kernel_resources(FakeGPU(), ck; ndrange = 5000)                      # used or overruled by a static size: no warning
        # the real dynamic path, with a stand-in for the backend's tuning: KernelAbstractions' launch
        # functions on its CPU backend, which re-partitions the tuned threads with its own workgroup rule
        function cpu_geo_kernel(nd; static = false)
            obj = cpu_geo!(CPU())
            static && (obj = KA.Kernel{typeof(CPU()), KA.NDIteration.DynamicSize, KA.NDIteration.StaticSize{nd}, typeof(obj.f)}(CPU(), obj.f))
            sized = KA.sizes_only(obj)
            r, wgs, iterspace, _ = KA.launch_config(sized, nd, nothing)
            mode = KA.select_launch(sized, wgs, iterspace)
            c = KA.mkcontext(obj, r, iterspace, mode; subgroups = KA.kernel_subgroups(obj))
            TT = Tuple{typeof(c), Vector{Int}}
            return CompiledKernel("gpu_cpu_geo!", string(TT), nothing, FakeKernel{typeof(obj.f), TT}(obj.f)), mode
        end
        asked = Int[]
        tune(n) = (push!(asked, n); min(n, 768))
        if pkgversion(KA) in GPUDiagnostics._KA_GEOMETRY_CHECKED
            for nd in ((100,), (7, 5000), (100, 100, 100))
                ckd, mode = cpu_geo_kernel(nd)
                @test geo(CPU(), ckd, nd, tune; checked = true) == prod(KA.launch_workgroupsize(CPU(), mode, min(prod(nd), 768), nd))
            end
            @test asked == [100, 35_000, 1_000_000]                   # the tuning is asked with the ndrange's size
            @test geo(CPU(), first(cpu_geo_kernel((100,))), (100,), tune; checked = true) == 100
            @test geo(CPU(), first(cpu_geo_kernel((100,))), (100,), Returns(nothing); checked = true) === nothing   # no tuning answer
            @test_throws ArgumentError geo(CPU(), first(cpu_geo_kernel((100,))), (10, 10), tune; checked = true)  # another specialization
            # a kernel built with a static ndrange: KernelAbstractions refuses another range, as an ArgumentError
            ckst = first(cpu_geo_kernel((128,); static = true))
            @test_throws ArgumentError geo(CPU(), ckst, (64,), tune; checked = true)
        else
            @test geo(CPU(), first(cpu_geo_kernel((100,))), (100,), tune; checked = false) === nothing && isempty(asked)
        end
        # 0.8 constructors keep working
        old = KernelResources("k", "sig", 256, 24, 0, 0, missing, 1024, missing, Dict{String, Any}())
        @test old.block_size_source === :given && old.launched_block_sizes == Pair{Int, Int}[]
        @test CompiledKernel("k", "sig", 256, nothing).launches === nothing
        typed = CompiledKernel{Symbol}("k", "sig", 256, :kern)
        @test typed isa CompiledKernel{Symbol} && typed.kernel === :kern && typed.launches === nothing && typed.recording === nothing
        @test occursin("not recorded: cupti_in_use", sprint(show, CompiledKernel("k", "sig", nothing, nothing, nothing,
            LaunchRecording(:not_recorded, :cupti_in_use, "x", 0.0, 0, Pair{String, KernelLaunch}[], missing, missing))))
        @test occursin("block 384×1×1", sprint(show, launch((384, 1, 1))))
        @test occursin("not recorded", sprint(show, LaunchRecording(:not_recorded, :nested, "", 0.0, 0, Pair{String, KernelLaunch}[], missing, missing)))
    end

    @testset "launch records: the join and its checks, on synthetic records" begin
        row(corr, name, start, stop; block = (256, 1, 1)) = GPUDiagnostics._RecordRow((UInt32(corr), name, 1, 7, block, (4, 1, 1), Int64(start), Int64(stop)))
        fns = [(; handle = UInt64(0x10), name = "k1"), (; handle = UInt64(0x20), name = "k2"), (; handle = UInt64(0x50), name = "k5")]
        kernels = [CompiledKernel(fn.name, "sig", nothing, fn.handle) for fn in fns]
        cbs(ps...) = Tuple{UInt32, UInt64}[(UInt32(c), UInt64(h)) for (c, h) in ps]
        # a 10 µs block: k1 twice, k2 once, a library function (handle 0x90, which no entry holds), a
        # record without a callback (a graph launch), a kernel launched before the block, and the record
        # of a launch outside the window (another task's, while the recording stopped)
        good() = (; value = kernels, ran = true, reason = nothing, detail = "", wall_s = 1.0e-5, block_ns = Int64(10_000),
            records = [row(2, "k1", 3000, 5000; block = (128, 1, 1)), row(1, "k1", 1000, 2000), row(3, "k2", 2500, 2600),
                row(4, "libk", 4000, 4100), row(99, "graph", 4500, 4600), row(100, "k1", -500, -100), row(200, "k1", 9000, 12_000)],
            callbacks = cbs(1 => 0x10, 2 => 0x10, 3 => 0x20, 4 => 0x90), ncallbacks = 4, excluded = UInt32[200], dropped = 0, unreturned = 0)
        with(cap; kw...) = merge(cap, values(kw))
        addrec(cap, rs...) = with(cap; records = vcat(cap.records, rs...))
        addcb(cap, ps...) = with(cap; callbacks = vcat(cap.callbacks, cbs(ps...)), ncallbacks = cap.ncallbacks + length(ps))
        assemble(cap, f = fns) = GPUDiagnostics._assemble_launches(cap.value, f, cap)
        ks, rec = assemble(good())
        @test rec.status === :recorded && rec.reason === nothing && all(k -> k.recording === rec, ks)
        @test [length(k.launches) for k in ks] == [2, 1, 0]          # k5 compiled, never launched: recorded, empty
        l1, l2 = ks[1].launches                                       # in start order
        @test l1.start_s ≈ 1.0e-6 && l1.duration_s ≈ 1.0e-6 && l2.block == (128, 1, 1) && l1.stream == 7 && l1.device == 1
        @test first.(rec.unmatched) == ["libk", "graph"]              # named by their records
        @test rec.wall_s == 1.0e-5 && rec.launches == 4                # the launch callbacks; the graph launch has none
        # intervals (µs): k1 1-2 and 3-5, k2 2.5-2.6, libk 4-4.1, graph 4.5-4.6: busy 1-2, 2.5-2.6, 3-5
        @test rec.busy_s ≈ 3.1e-6 && rec.kernel_s ≈ 3.3e-6 && ismissing(last(assemble(with(good(); dropped = 1))).busy_s)
        reasons = Set{Symbol}()
        notrec(cap, f = fns) = (r = last(assemble(cap, f)); push!(reasons, something(r.reason, :none)); (r.status, something(r.reason, :none)))
        @test notrec(with(good(); ran = false, reason = :profiler_attached, detail = "ncu")) == (:not_recorded, :profiler_attached)
        ks0, rec0 = assemble(with(good(); ran = false, reason = :cupti_in_use, detail = "x"), nothing)
        @test all(k -> k.launches === nothing && k.recording === rec0, ks0) && rec0.detail == "x" && rec0.launches == 0
        @test notrec(with(good(); dropped = 12)) == (:not_recorded, :records_dropped)
        # the launch callbacks are counted apart from the entries they store
        @test notrec(with(good(); ncallbacks = 5)) == (:not_recorded, :records_missing)
        @test occursin("1 of 5 launch callbacks", last(assemble(with(good(); ncallbacks = 5))).detail)
        @test notrec(addcb(good(), 5 => 0x20)) == (:not_recorded, :records_missing)          # a launch without a record
        @test occursin("1 of 5 launches have no record", last(assemble(addcb(good(), 5 => 0x20))).detail)
        # a buffer that did not come back may hold records: never a success
        taken = last(assemble(with(good(); unreturned = 1)))
        @test taken.reason === :buffers_unreturned && occursin("did not come back", taken.detail) && occursin("one possible cause", taken.detail)
        @test notrec(with(good(); ncallbacks = 0, callbacks = cbs(), records = typeof(good().records)(), unreturned = 1)) ==
            (:not_recorded, :buffers_unreturned)                     # also with nothing else seen
        rn = last(assemble(with(good(); detail = "a note")))
        @test rn.status === :recorded && rn.detail == "a note"        # a recorded recording keeps its note
        # a failure the backend found after f ran: not recorded, with the launch callbacks it counted
        rb = last(assemble(with(good(); reason = :foreign_buffer, detail = "2 completed buffers")))
        @test (rb.status, rb.reason, rb.launches, rb.detail) == (:not_recorded, :foreign_buffer, 4, "2 completed buffers")
        @test last(assemble(with(good(); dropped = 1, detail = "a note"))).detail == "1 records were dropped for want of buffer space; a note"
        # launches outside the window: their records are dropped first, before any other check
        @test notrec(with(good(); excluded = UInt32[])) == (:not_recorded, :timestamps_invalid)   # 9 to 12 µs of a 10 µs block
        @test notrec(addrec(good(), row(201, "k1", 0, 0), row(202, "k2", 50, 40)), [fns...]) == (:not_recorded, :timestamps_missing)
        @test notrec(with(addrec(good(), row(201, "k1", 0, 0), row(202, "k2", 50, 40)); excluded = UInt32[200, 201, 202])) == (:recorded, :none)
        @test notrec(addcb(good(), 3 => 0x20)) == (:not_recorded, :join_mismatch)            # two callbacks, one id
        @test notrec(addcb(addrec(good(), row(6, "k5", 6000, 6100)), 6 => 0x50)) == (:recorded, :none)   # and a well-formed extra
        # the sanity check on names applies to the recorded kernels' own functions only
        @test notrec(good(), [fns[1], (; handle = UInt64(0x20), name = "other"), fns[3]]) == (:not_recorded, :join_mismatch)
        noname = last(assemble(good(), [fns[1], (; handle = UInt64(0x20), name = "", name_error = "cuFuncGetName returned 500"), fns[3]]))
        @test noname.reason === :join_mismatch && occursin("did not give (cuFuncGetName returned 500)", noname.detail)
        # a kernel object built before the block with `@cuda name = "k2"` and launched in it: a function no entry
        # holds, joined by its handle, listed under its record's name next to the looked-up k2
        pre = last(assemble(addcb(addrec(good(), row(7, "k2", 6000, 6100)), 7 => 0x91)))
        @test pre.status === :recorded && count(p -> p.first == "k2", pre.unmatched) == 1 && pre.launches == 5
        @test notrec(addrec(good(), row(1, "k1", 1000, 2000))) == (:not_recorded, :join_mismatch)  # two records, one id
        @test notrec(addrec(good(), row(99, "graph", 4700, 4800))) == (:not_recorded, :join_mismatch)  # also without a callback
        @test notrec(addrec(good(), row(77, "k2", 4700, 4800))) == (:not_recorded, :records_unattributed)
        @test notrec(with(good(); records = vcat(good().records[2:end], row(2, "k1", 0, 0)))) == (:not_recorded, :timestamps_missing)
        # times: a matched record lies inside the block, start before end; so does one without a callback
        bad(r) = with(good(); records = vcat(filter(x -> x.corr != r.corr, good().records), r))
        for r in (row(3, "k2", 2600, 2500), row(3, "k2", 2500, 10_001), row(3, "k2", -1, 2600), row(99, "graph", 4500, 12_000))
            @test notrec(bad(r)) == (:not_recorded, :timestamps_invalid)
        end
        @test notrec(bad(row(3, "k2", 0, 10_000))) == (:recorded, :none)                     # the bounds themselves
        # a kernel launched before the block (no callback, a start before it) is not in the capture, even when
        # it runs into the block or past its end
        @test notrec(bad(row(100, "k1", -500, 20_000))) == (:recorded, :none)
        @test setdiff(reasons, [:none]) ⊆ first.(LAUNCH_NOT_RECORDED_REASONS)
        @test length(LAUNCH_NOT_RECORDED_REASONS) == length(unique(first.(LAUNCH_NOT_RECORDED_REASONS)))
        @test isbitstype(KernelLaunch) && sizeof(KernelLaunch) == 80     # the per-launch size the docs state
        # whatever records pass the checks, the block's figures stay inside their definitions
        lcg = Ref(UInt64(12345))
        next(n) = (lcg[] = lcg[] * 6364136223846793005 + 1442695040888963407; Int((lcg[] >> 33) % n))
        for trial in 1:200
            n = 1 + next(6)
            recs = [(s = next(10_001); row(i, "k1", s, s + next(10_001 - s))) for i in 1:n]
            cap = with(good(); records = recs, callbacks = cbs((i => 0x10 for i in 1:n)...), ncallbacks = n)
            r = last(assemble(cap))
            @test r.status === :recorded && 0 <= r.busy_s <= r.wall_s && r.busy_s <= r.kernel_s + 1.0e-15
            t = kernel_times(first(assemble(cap)))
            @test t.outside_s >= 0 && t.overlap_s >= 0 && all(x -> 0 <= x.share <= x.launches, t.rows)
        end
        @test GPUDiagnostics._teardown_policy(nothing) == (; free_buffers = true, release_slot = true, poison = nothing)
        torn = GPUDiagnostics._teardown_policy("cuptiActivityFlushAll: CUPTIError")
        @test !torn.free_buffers && !torn.release_slot && occursin("cuptiActivityFlushAll: CUPTIError", torn.poison) &&
            occursin("no recording starts again", torn.poison)

        # compiled_kernels(…; launches = true) on a backend that declares :launch_records
        struct FakeLaunchGPU <: Backend end
        for f in (:kernel_inventory, :launch_records, :resources)
            @eval GPUDiagnostics.supports(::FakeLaunchGPU, ::Val{$(QuoteNode(f))}) = true
        end
        CAPTURE = Ref{Any}(good())
        KERNELS = Ref{Any}(kernels)
        asked_fn = Ref(0)
        MISSING_INTERNALS = Ref(false)
        GPUDiagnostics.backend_record_kernels(f, ::FakeLaunchGPU) = (f(); KERNELS[])
        GPUDiagnostics.backend_record_launches(f, ::FakeLaunchGPU) = merge(CAPTURE[], (; value = f()))
        GPUDiagnostics.backend_kernel_function(h::UInt64) = (MISSING_INTERNALS[] && error("the backend's internals are missing");
            asked_fn[] += 1; only(fn for fn in fns if fn.handle == h))
        ran = Ref(0)
        ks = compiled_kernels(() -> (ran[] += 1), FakeLaunchGPU(); launches = true)
        @test ran[] == 1 && [length(k.launches) for k in ks] == [2, 1, 0] && asked_fn[] == 3
        @test [k.name for k in compiled_kernels(() -> nothing, FakeLaunchGPU(); launches = true, pattern = "k2")] == ["k2"]
        @test all(k -> k.launches === nothing && k.recording === nothing, compiled_kernels(() -> nothing, FakeLaunchGPU()))
        CAPTURE[] = with(good(); dropped = 3)
        ks = @test_logs (:warn, r"launches not recorded \(records_dropped\)") compiled_kernels(() -> nothing, FakeLaunchGPU(); launches = true)
        @test all(k -> k.launches === nothing && k.recording.reason === :records_dropped, ks)
        # a recording that stepped aside asks nothing more of the backend: here, the function handles throw
        CAPTURE[] = with(good(); ran = false, reason = :cupti_unavailable, detail = "forced")
        MISSING_INTERNALS[] = true
        ks = @test_logs (:warn, r"not recorded \(cupti_unavailable\): forced") compiled_kernels(() -> (ran[] += 1), FakeLaunchGPU(); launches = true)
        @test ran[] == 2 && length(ks) == 3 && all(k -> k.launches === nothing && k.recording.reason === :cupti_unavailable, ks)
        MISSING_INTERNALS[] = false
        @test_throws BackendUnsupported compiled_kernels(() -> (ran[] += 1), CPU(); launches = true)
        @test ran[] == 2 && LAUNCHES_DEFAULT === false

        # kernel_times(f, backend) on the same backend: the table of the block, also when no entry is left
        CAPTURE[] = with(good(); ran = false, reason = :cupti_unavailable, detail = "forced")
        MISSING_INTERNALS[] = true
        timed = Ref(0)
        t0 = @test_logs (:warn, r"kernel_times: launches not recorded \(cupti_unavailable\): forced") kernel_times(() -> (timed[] += 1), FakeLaunchGPU())
        @test timed[] == 1 && t0 isa KernelTimes && isempty(t0.rows) && t0.wall_s >= 0 && t0.launches == 0
        @test (t0.status, t0.reason, t0.detail) == (:not_recorded, :cupti_unavailable, "forced") && ismissing(t0.busy_s) && ismissing(t0.outside_s)
        @test occursin("not recorded", sprint(show, t0)) && occursin("forced", sprint(show, MIME"text/plain"(), t0))
        @test !haskey(diagnostics_dict(t0), "times_busy_s") && diagnostics_dict(t0)["times_status"] == "not_recorded"
        MISSING_INTERNALS[] = false
        CAPTURE[] = good()
        t = kernel_times(() -> (timed[] += 1), FakeLaunchGPU())
        @test timed[] == 2 && t.rows[1].name == "k1" && t.rows[1].launches == 2 && t.launches == 4 && length(t.rows) == 4
        @test t.status === :recorded && sum(r.launches for r in t.rows) == 5   # the rows count records, the graph launch's too
        @test Set((r.name, r.matched) for r in t.rows) == Set([("k1", true), ("k2", true), ("libk", false), ("graph", false)])
        tp = kernel_times(() -> nothing, FakeLaunchGPU(); pattern = "no such kernel")
        @test Set(r.name for r in tp.rows) == Set(["libk", "graph"]) && tp.busy_s == t.busy_s && tp.launches == 4
        KERNELS[] = CompiledKernel[]                                  # the block looked up no kernel
        @test isempty(compiled_kernels(() -> nothing, FakeLaunchGPU(); launches = true))
        tn = kernel_times(() -> nothing, FakeLaunchGPU())             # every launch is then unmatched, named by its record
        @test Set((r.name, r.matched, r.launches) for r in tn.rows) == Set([("k1", false, 2), ("k2", false, 1), ("libk", false, 1), ("graph", false, 1)])
        @test tn.launches == 4 && tn.busy_s == t.busy_s && all(r -> r.entry == 0, tn.rows)
        KERNELS[] = kernels
        @test_throws BackendUnsupported kernel_times(() -> (timed[] += 1), CPU())
        @test timed[] == 2
    end

    @testset "kernel_times: per-kernel device time of a recorded block" begin
        L(start, dur; block = (256, 1, 1), device = 1) = KernelLaunch(block, (4, 1, 1), start, dur, 1, device)
        launches_a = [L(0.0, 4.0e-3), L(5.0e-3, 2.0e-3; block = (128, 1, 1)), L(8.0e-3, 3.0e-3)]
        launches_b = [L(1.0e-3, 2.0e-3)]                                 # overlaps a's first launch (another stream)
        unmatched = ["gemm" => L(12.0e-3, 1.0e-3), "gemm" => L(14.0e-3, 1.0e-3), "gemm" => L(16.0e-3, 1.0e-3; device = 2)]
        every = vcat(launches_a, launches_b, last.(unmatched))
        busy = GPUDiagnostics._busy_s(every)
        @test busy ≈ 12.0e-3                                              # 0-4, 5-7, 8-11, 12-13, 14-15, 16-17 ms
        @test GPUDiagnostics._busy_s(KernelLaunch[]) == 0
        rec = LaunchRecording(:recorded, nothing, "", 20.0e-3, 7, unmatched, busy, sum(l -> l.duration_s, every))
        ka = CompiledKernel("gpu_a", "sig_a", nothing, :kernel_a, launches_a, rec)
        kb = CompiledKernel("gpu_b", "sig_b", nothing, :kernel_b, launches_b, rec)
        k0 = CompiledKernel("gpu_never", "sig", nothing, :kernel_0, KernelLaunch[], rec)
        t = kernel_times([ka, kb, k0])
        @test t isa KernelTimes && length(t) == 4                         # a, b, gemm on device 1 and 2; not the unlaunched kernel
        @test [(r.name, r.device, r.matched, r.launches) for r in t.rows] ==
            [("gpu_a", 1, true, 3), ("gpu_b", 1, true, 1), ("gemm", 1, false, 2), ("gemm", 2, false, 1)]
        a = t.rows[1]
        @test a.total_s ≈ 9.0e-3 && a.median_s ≈ 3.0e-3 && a.min_s ≈ 2.0e-3 && a.max_s ≈ 4.0e-3 && a.share ≈ 0.45
        @test a.block_sizes == [256, 128] && a.block_size_launches == [2, 1] && a.signature == "sig_a"
        @test t.wall_s == 20.0e-3 && t.busy_s ≈ 12.0e-3 && t.kernel_s ≈ 14.0e-3 && t.overlap_s ≈ 2.0e-3 && t.outside_s ≈ 8.0e-3
        @test t.launches == 7 && sum(r.launches for r in t.rows) == 7
        @test kernel_times([kb]).busy_s == t.busy_s                       # filtered entries: the block's figures stay
        @test kernel_times([ka, kb, ka, k0, kb]).rows == t.rows           # an entry passed twice counts once, at its first index
        @test [r.entry for r in t.rows] == [1, 2, 0, 0]
        # two compilations of one name and signature (say, with and without always_inline): two rows, told apart by entry
        ka2 = CompiledKernel("gpu_a", "sig_a", nothing, :kernel_a_inline, launches_b, rec)
        t2 = kernel_times([ka, ka2])
        @test count(r -> r.name == "gpu_a", t2.rows) == 2 && Set(r.entry for r in t2.rows if r.matched) == Set([1, 2])
        # two entries holding one kernel object are one entry
        @test count(r -> r.matched, kernel_times([ka, CompiledKernel("gpu_a_again", "sig", nothing, :kernel_a, launches_a, rec)]).rows) == 1
        # per group: the stems by default; the reverse pass of a kernel under the kernel's name
        g = kernel_times_by_kernel(t)
        @test [(r.group, r.kernels, r.rows, r.launches) for r in g] == [("a", ["gpu_a"], [1], 3), ("gemm", ["gemm"], [3, 4], 3), ("b", ["gpu_b"], [2], 1)]
        @test g[2].total_s ≈ 3.0e-3 && g[2].share ≈ 0.15 && g[2].min_s ≈ 1.0e-3 && g[2].max_s ≈ 1.0e-3 && g[1].max_s ≈ 4.0e-3
        @test [r.group for r in kernel_times_by_kernel(t; group = (n, s) -> "all")] == ["all"] && only(kernel_times_by_kernel(t; group = (n, s) -> "all")).launches == 7
        @test [r.group for r in kernel_times_by_kernel(t; group = (n, s) -> n)] == ["gpu_a", "gemm", "gpu_b"]
        # every group function is called with the name and the signature, also a Base function with both methods
        @test [r.group for r in kernel_times_by_kernel(t; group = (n, s) -> s)] == ["sig_a", "", "sig_b"]
        @test [r.group for r in kernel_times_by_kernel(t; group = kernel_name_stem)] == ["a", "gemm", "b"]
        sig(f) = "Tuple{KernelAbstractions.CompilerMetadata{A, B}, typeof(Mod.$f), Val{1}}"
        kr1 = CompiledKernel("gpu_rev", sig("gpu_push!"), nothing, :rev_push, launches_a, rec)
        kr2 = CompiledKernel("gpu_rev", sig("gpu_sort!"), nothing, :rev_sort, launches_b, rec)
        kr3 = CompiledKernel("gpu_rev", sig("gpu_push!"), nothing, :rev_push_f32, launches_b, rec)   # another specialization
        gr = kernel_times_by_kernel(kernel_times([kr1, kr2, kr3]))
        @test [(r.group, r.rows, r.launches) for r in gr if !startswith(r.group, "gemm")] == [("push [rev]", [1, 3], 4), ("sort [rev]", [2], 1)]
        @test only(r.kernels for r in gr if r.group == "push [rev]") == ["gpu_rev"]
        @test [r.group for r in kernel_times_by_kernel(kernel_times([kr1, kr2]); group = kernel_name_stem)] == ["rev", "gemm"]
        txt = sprint(show, MIME"text/plain"(), t)
        @test occursin("can sum to more than 1", txt) && occursin("shared", txt) && occursin("clocks the device held", txt)
        @test occursin("process-wide", txt)
        @test occursin("(not an entry) gemm", txt) && occursin("[device 2]", txt) && occursin("KernelTimes(4 kernels", sprint(show, t))
        @test GPUDiagnostics.Tables.istable(t) && length(collect(GPUDiagnostics.Tables.rows(t))) == 4
        @test GPUDiagnostics.Tables.schema(t).names[1:5] == (:entry, :name, :signature, :device, :matched)
        @test (t.status, t.reason, t.detail) == (:recorded, nothing, "")
        d = diagnostics_dict(t; prefix = "launch_")
        @test d["launch_times_wall_s"] == 20.0e-3 && d["launch_times_outside_s"] ≈ 8.0e-3 && d["launch_times_launches"] == 7
        @test d["launch_times_kernel_name"] == ["gpu_a", "gpu_b", "gemm", "gemm"] && d["launch_times_kernel_launches"] == [3, 1, 2, 1]
        @test d["launch_times_kernel_matched"] == [true, true, false, false] && length(d["launch_times_kernel_share"]) == 4
        @test all(v isa Union{Int, Float64, Bool, String, Vector{<:Union{Int, Float64, Bool, String}}} for v in values(d))
        # exactly the keys the docs list, and none of a LaunchTimer's under the same prefix
        written = Set(replace(k, "launch_" => ""; count = 1) for k in keys(d) if k != "gpudiagnostics_schema")
        @test written == Set(vcat(["times_" * String(k) for k in (:wall_s, :busy_s, :kernel_s, :overlap_s, :outside_s, :launches, :status, :detail)],
            ["times_kernel_" * String(k) for k in (:entry, :name, :signature, :device, :matched, :launches, :total_s, :median_s, :min_s, :max_s, :share)]))
        @test d["launch_times_status"] == "recorded" && d["launch_times_kernel_entry"] == [1, 2, 0, 0]
        timer = LaunchTimer(); lane = launch_lane(timer, CPU()); launch_tock!(timer, lane, CPU(), launch_tick(timer, CPU()))
        @test intersect(keys(diagnostics_dict(timer; prefix = "launch_")), keys(d)) == Set(["gpudiagnostics_schema"])
        notrec = LaunchRecording(:not_recorded, :profiler_attached, "ncu", 1.0, 0, Pair{String, KernelLaunch}[], missing, missing)
        e = try kernel_times([CompiledKernel("k", "s", nothing, nothing, nothing, notrec)]) catch err; err end
        @test e isa ArgumentError && occursin("profiler_attached", e.msg)
        @test_throws ArgumentError kernel_times(CompiledKernel[])
        @test_throws ArgumentError kernel_times([CompiledKernel("k", "s", 256, nothing)])  # launches not asked for
        other = LaunchRecording(:recorded, nothing, "", 1.0, 0, Pair{String, KernelLaunch}[], 0.0, 0.0)
        @test_throws ArgumentError kernel_times([ka, CompiledKernel("k", "s", nothing, nothing, KernelLaunch[], other)])
        empty_t = kernel_times([CompiledKernel("gpu_never", "sig", nothing, nothing, KernelLaunch[], other)])
        @test isempty(empty_t.rows) && GPUDiagnostics.Tables.schema(empty_t).names[end] == :block_size_launches
    end

    @testset "static instruction mix: classifiers, parsers, loop nest, FP64 floor" begin
        # AMD mnemonics (encoding suffixes dropped; RDNA dual-issue by its first op)
        amd_expect = ("v_fma_f64" => :fp64_fma, "v_fmac_f64_e32" => :fp64_fma, "v_div_fmas_f64" => :fp64_fma,
            "v_add_f64" => :fp64_add, "v_sub_f64_e64" => :fp64_add, "v_mul_f64" => :fp64_mul,
            "v_rcp_f64_e32" => :fp64_trans, "v_rsq_f64_e32" => :fp64_trans, "v_sqrt_f64" => :fp64_trans,
            "v_div_scale_f64" => :fp64_other, "v_div_fixup_f64" => :fp64_other, "v_ldexp_f64" => :fp64_other,
            "v_cmp_lt_f64_e64" => :fp64_other, "v_cvt_f64_i32_e32" => :fp64_other, "v_max_f64" => :fp64_other,
            "v_pk_fma_f64" => :fp64_packed, "v_pk_mul_f64" => :fp64_packed, "v_pk_add_f64" => :fp64_packed,
            "v_pk_fma_f32" => :fp32_packed, "v_pk_mul_f32" => :fp32_packed, "v_pk_add_f32" => :fp32_packed,
            "v_pk_fma_f16" => :fp32, "v_pk_mov_b32" => :int,
            "v_mul_f32_e32" => :fp32, "v_rcp_iflag_f32_e32" => :fp32, "v_cvt_f32_u32_e32" => :fp32, "v_fma_f16" => :fp32,
            "v_dual_mov_b32" => :int, "v_cndmask_b32_e64" => :int, "v_accvgpr_read_b32" => :int, "v_mov_b64_e32" => :int,
            "v_writelane_b32" => :int, "v_add_co_u32" => :int, "v_mad_u64_u32" => :int,
            "s_mov_b32" => :salu, "s_cselect_b64" => :salu, "s_and_saveexec_b32" => :salu, "s_mul_hi_u32" => :salu,
            "s_load_b128" => :smem, "s_buffer_load_dword" => :smem,
            "s_waitcnt" => :wait, "s_waitcnt_vscnt" => :wait, "s_waitcnt_depctr" => :wait, "s_wait_loadcnt" => :wait,
            "s_cbranch_execz" => :control, "s_branch" => :control, "s_endpgm" => :control, "s_swappc_b64" => :control,
            "s_setpc_b64" => :control, "s_barrier" => :control,
            "s_delay_alu" => :wait, "s_nop" => :nop, "v_nop" => :nop, "s_clause" => :other, "s_set_inst_prefetch_distance" => :other,
            "global_load_b64" => :mem_load, "global_load_dwordx4" => :mem_load, "scratch_load_b64" => :mem_load,
            "buffer_load_dword" => :mem_load, "scratch_store_dwordx2" => :mem_store, "global_store_b64" => :mem_store,
            "flat_atomic_cmpswap_x2" => :mem_atomic, "global_atomic_add_f64" => :mem_atomic,
            "buffer_gl0_inv" => :other, "buffer_wbl2" => :other, "ds_load_b64" => :lds, "ds_store_b64" => :lds,
            "nonsense" => :other)
        for (op, cls) in amd_expect
            @test _classify(op, :amd) === (cls === :other && op == "nonsense" ? :unclassified : cls)
        end
        # SASS opcodes (base + modifiers; FP64 conversions/compares/MUFU seeds by their modifiers)
        sass_expect = ("DFMA" => :fp64_fma, "DADD" => :fp64_add, "DMUL" => :fp64_mul,
            "MUFU.RCP64H" => :fp64_trans, "MUFU.RSQ64H" => :fp64_trans, "MUFU.RCP" => :fp32, "MUFU.RSQ" => :fp32,
            "DSETP.GEU.AND" => :fp64_other, "DMNMX" => :fp64_other, "F2I.S64.F64.CEIL" => :fp64_other,
            "I2F.F64.S64" => :fp64_other, "FRND.F64.FLOOR" => :fp64_other, "F2F.F64.F32" => :fp64_other,
            "F2I.FTZ.U32.TRUNC.NTZ" => :fp32, "I2F.U64.RP" => :fp32, "FFMA" => :fp32, "FSEL" => :fp32, "HFMA2" => :fp32,
            "IMAD.WIDE.U32" => :int, "IADD3" => :int, "IADD.64" => :int, "LOP3.LUT" => :int, "SHF.R.U32.HI" => :int,
            "ISETP.NE.AND" => :int, "MOV" => :int, "SEL" => :int, "PRMT" => :int, "LEA.HI.X" => :int, "VIMNMX" => :int,
            "R2UR" => :salu, "S2UR" => :salu, "UIADD3" => :salu, "USHF.R.U32.HI" => :salu, "UMOV" => :salu, "UNEWTHING" => :salu,
            "LDG.E.64" => :mem_load, "LD.E.64" => :mem_load, "LDL.64" => :mem_load,
            "STG.E.64" => :mem_store, "ST.E.64" => :mem_store, "STL.64" => :mem_store, "ATOM.E.ADD.64" => :mem_atomic, "RED.E.ADD" => :mem_atomic,
            "LDC" => :smem, "LDCU.64" => :smem, "ULDC.64" => :smem, "LDS.64" => :lds, "STS" => :lds, "ATOMS.ADD" => :lds,
            "BRA" => :control, "BRA.U" => :control, "CALL.REL.NOINC" => :control, "RET.REL.NODEC" => :control, "EXIT" => :control,
            "BSSY.RECONVERGENT" => :control, "BSYNC" => :control, "WARPSYNC.ALL" => :control, "BREAK" => :control, "BAR.SYNC" => :control,
            "DEPBAR.LE" => :wait, "NOP" => :nop, "S2R" => :other, "CS2R" => :other, "MEMBAR.SC.GPU" => :other,
            "ERRBAR" => :other, "CCTL.IVALL" => :other, "LEPC" => :other, "SHFL.IDX" => :other, "XYZZY" => :other)
        for (op, cls) in sass_expect
            @test _classify(op, :nvidia) === (cls === :other && op == "XYZZY" ? :unclassified : cls)
        end
        @test length(MIX_CLASSES) == 20 && all(c in MIX_CLASSES for c in FP64_CLASSES) && !(:fp32_packed in FP64_CLASSES)
        # the tables are ordered data: last rule is the catch-all, a pushfirst! override wins
        @test last(SASS_RULES)[2] === :unclassified && last(AMD_RULES)[2] === :unclassified
        @test all(r -> r isa Pair{Regex, Symbol}, SASS_RULES) && all(r -> r isa Pair{Regex, Symbol}, AMD_RULES)
        pushfirst!(SASS_RULES, r"^XYZZY$" => :int)
        pushfirst!(AMD_RULES, r"^v_mul_f64$" => :fp64_packed)
        try
            @test _classify("XYZZY", :nvidia) === :int
            @test _classify("v_mul_f64_e32", :amd) === :fp64_packed
        finally
            popfirst!(SASS_RULES); popfirst!(AMD_RULES)
        end
        @test _classify("XYZZY", :nvidia) === :unclassified && _classify("v_mul_f64_e32", :amd) === :fp64_mul

        # AMD ISA listing: two-level loop nest with the LLVM asm-printer annotations, a cold
        # exception tail, debug labels and the metadata YAML (whose "key:" lines are not labels)
        amd = """
        \t.text
        \t.globl\tk
        \t.p2align\t8
        \t.type\tk,@function
        k:                                      ; @k
        .Lfunc_begin0:
        ; %bb.0:
        \ts_load_b64 s[0:1], s[4:5], 0x0
        \ts_waitcnt lgkmcnt(0)
        \tv_cmp_gt_u32_e32 vcc_lo, 4, v0
        \ts_cbranch_vccz .LBB0_5
        .Ltmp0:
        .LBB0_1:                                ; %outer
                                                ; =>This Loop Header: Depth=1
        \t.loc\t1 10 0
        \tv_mul_f64 v[2:3], v[2:3], v[4:5]
        \tv_add_f64 v[2:3], v[2:3], 1.0
        \tglobal_load_b64 v[6:7], v[0:1], off
        \ts_waitcnt vmcnt(0)
        .LBB0_2:                                ; %inner
                                                ;   Parent Loop BB0_1 Depth=1
                                                ; =>This Inner Loop Header: Depth=2
        \tv_fma_f64 v[2:3], v[2:3], v[6:7], v[2:3]
        \tv_rcp_f64_e32 v[8:9], v[2:3]
        \ts_add_i32 s2, s2, 1
        \ts_cmp_lt_i32 s2, 8
        \ts_cbranch_scc1 .LBB0_2
        ; %bb.3:                                ;   in Loop: Header=BB0_1 Depth=1
        \ts_delay_alu instid0(VALU_DEP_1)
        \tv_cndmask_b32_e64 v1, 0, 1, vcc_lo
        \tglobal_store_b64 v[0:1], v[2:3], off
        \ts_cbranch_vccnz .LBB0_1
        ; %bb.4:
        \ts_endpgm
        .LBB0_5:
        \ts_mov_b32 s0, 0
        \tds_store_b64 v0, v[2:3]
        \tflat_atomic_cmpswap_b64 v[0:1], v[2:5], off
        \ts_endpgm
        .Lfunc_end0:
        \t.size\tk, .Lfunc_end0-k
        \t.amdgpu_metadata
        ---
        amdhsa.kernels:
          - .vgpr_count:     10
        amdhsa.version:
          - 1
        \t.end_amdgpu_metadata
        """
        blocks = _parse_machine_code(amd, :amd)
        @test [b.label for b in blocks] == ["k", "%bb.0", ".LBB0_1", ".LBB0_2", "%bb.3", "%bb.4", ".LBB0_5"]
        @test blocks[2].targets == [".LBB0_5"] && blocks[2].fallthrough
        @test blocks[4].targets == [".LBB0_2"] && blocks[5].targets == [".LBB0_1"]
        @test !blocks[6].fallthrough && !blocks[7].fallthrough
        @test blocks[3].loop_note == (".LBB0_1", 1) && blocks[4].loop_note == (".LBB0_2", 2) && blocks[5].loop_note == (".LBB0_1", 1)
        loops = _natural_loops(blocks)
        @test length(loops) == 2
        @test loops[1].header == 3 && loops[1].body == [3, 4, 5] && loops[1].depth == 1
        @test loops[2].header == 4 && loops[2].body == [4] && loops[2].depth == 2

        m = instruction_mix(amd, :amd)
        @test m.vendor === :amd && m.total == 22 && m.blocks == 7
        @test m.counts.fp64_mul == 1 && m.counts.fp64_add == 1 && m.counts.fp64_fma == 1 && m.counts.fp64_trans == 1
        @test m.counts.fp64_other == 0 && m.counts.fp64_packed == 0 && m.fp64 == 4
        @test m.counts.smem == 1 && m.counts.wait == 3 && m.counts.int == 2 && m.counts.control == 5 && m.counts.salu == 3
        @test m.counts.other == 0 && m.counts.nop == 0 && m.counts.mem_load == 1 && m.counts.mem_store == 1 && m.counts.lds == 1 && m.counts.mem_atomic == 1
        @test sum(m.counts) == m.total && m.opcodes["s_endpgm"] == 2 && m.opcodes["v_fma_f64"] == 1
        @test m.unclassified == 0 && isempty(m.unclassified_opcodes) && m.coverage == 1.0
        @test length(m.loops) == 2 && m.loops[1].header == ".LBB0_1" && m.loops[1].depth == 1 && m.loops[1].blocks == 3
        @test m.loops[1].total == 13 && m.loops[1].exclusive_total == 8 && m.loops[1].counts.fp64_fma == 1 && m.loops[1].exclusive_counts.fp64_fma == 0
        @test m.loops[2].header == ".LBB0_2" && m.loops[2].depth == 2 && m.loops[2].total == 5 && m.loops[2].exclusive_total == 5
        @test m.hot_loop.header == ".LBB0_1" && m.hot_loop_confidence === :high && m.llvm_loops_agree === true

        # an annotation that contradicts the CFG (block 3 claims a header that is not one) → :low
        amd_bad = replace(amd, "; %bb.3:                                ;   in Loop: Header=BB0_1 Depth=1" =>
            "; %bb.3:                                ;   in Loop: Header=BB0_9 Depth=1")
        mb = instruction_mix(amd_bad, :amd)
        @test mb.llvm_loops_agree === false && mb.hot_loop_confidence === :low && mb.total == 22
        # a wrong depth is caught too
        amd_bad2 = replace(amd, "=>This Inner Loop Header: Depth=2" => "=>This Inner Loop Header: Depth=1")
        @test instruction_mix(amd_bad2, :amd).llvm_loops_agree === false
        # no loops at all
        m0 = instruction_mix("k:\n\ts_load_b64 s[0:1], s[4:5], 0x0\n\ts_endpgm\n", :amd)
        @test m0.total == 2 && isempty(m0.loops) && m0.hot_loop === nothing && m0.hot_loop_confidence === :none && ismissing(m0.llvm_loops_agree)

        # SASS listing (nvdisasm --print-code): predicated/uniform branches, BSSY targets that
        # are not edges, an unconditional EXIT ending a block, the trap spin after it (dropped)
        sass = """
        \t.target\tsm_90
        \t.section\t.text.k,"ax",@progbits
                .type           k,@function
        k:
        .text.k:
                /*0000*/                   LDC R1, c[0x0][0x28] ;
                /*0010*/                   S2R R0, SR_TID.X ;
        \t//## File "./int.jl", line 520
                /*0020*/                   ISETP.GE.U32.AND P0, PT, R0, 0x4, PT ;
                /*0030*/               @P0 EXIT ;
                /*0040*/                   ULDC.64 UR4, c[0x0][0x210] ;
        .L_x_0:
                /*0050*/                   LDG.E.64 R2, [R4.64] ;
                /*0060*/                   DMUL R2, R2, R6 ;
                /*0070*/                   DADD R2, R2, 1 ;
                /*0080*/                   BSSY B0, `(.L_x_2) ;
        .L_x_1:
                /*0090*/                   DFMA R2, R2, R8, R2 ;
                /*00a0*/                   MUFU.RCP64H R9, R3 ;
                /*00b0*/                   DSETP.GT.AND P1, PT, R2, RZ, PT ;
                /*00c0*/                   IADD3 R10, R10, 0x1, RZ ;
                /*00d0*/                   ISETP.NE.AND P2, PT, R10, 0x8, PT ;
                /*00e0*/               @P2 BRA `(.L_x_1) ;
        .L_x_2:
                /*00f0*/                   BSYNC B0 ;
                /*0100*/                   STG.E.64 [R4.64], R2 ;
                /*0110*/                   F2I.S64.F64.FLOOR R11, R2 ;
                /*0120*/                   FFMA R12, R12, R13, R14 ;
                /*0130*/                   BRA.U !UP0, `(.L_x_0) ;
                /*0140*/                   EXIT ;
        .L_x_3:
                /*0150*/                   BRA `(.L_x_3);
                /*0160*/                   NOP;
                /*0170*/                   NOP;
        """
        sb = _parse_machine_code(sass, :nvidia)
        @test [b.label for b in sb] == ["k", ".text.k", ".L_x_0", ".L_x_1", ".L_x_2", ".L_x_3", "%bb.6"]
        @test sb[2].fallthrough && isempty(sb[2].targets)                 # @P0 EXIT does not end the block
        @test sb[3].targets == String[] && sb[3].fallthrough               # BSSY's operand is not a branch target
        @test sb[4].targets == [".L_x_1"] && sb[4].fallthrough
        @test sb[5].targets == [".L_x_0"] && !sb[5].fallthrough            # BRA.U !UP0 conditional, then EXIT
        @test sb[6].targets == [".L_x_3"] && !sb[6].fallthrough
        ms = instruction_mix(sass, :nvidia)
        @test ms.vendor === :nvidia && ms.total == 24 && ms.blocks == 7
        @test ms.counts.smem == 2 && ms.counts.other == 1 && ms.counts.nop == 2 && ms.counts.int == 3 && ms.counts.control == 7
        @test ms.counts.fp64_mul == 1 && ms.counts.fp64_add == 1 && ms.counts.fp64_fma == 1 && ms.counts.fp64_trans == 1
        @test ms.counts.fp64_other == 2 && ms.counts.fp32 == 1 && ms.counts.mem_load == 1 && ms.counts.mem_store == 1
        @test ms.fp64 == 6 && sum(ms.counts) == ms.total
        @test ms.unclassified == 0 && isempty(ms.unclassified_opcodes) && ms.coverage == 1.0
        # an unknown mnemonic is counted as `other` AND reported as unclassified; a deliberate
        # `other` (MEMBAR) is not
        mu = instruction_mix(replace(sass, "/*0160*/                   NOP;" => "/*0160*/                   XYZZY.FOO R1, R2;\n        /*0168*/                   MEMBAR.SC.GPU;"), :nvidia)
        @test mu.total == 25 && mu.counts.other == 3 && mu.counts.nop == 1
        @test mu.unclassified == 1 && mu.unclassified_opcodes == Dict("XYZZY.FOO" => 1) && mu.coverage ≈ 24 / 25
        mua = instruction_mix(replace(amd, "\ts_mov_b32 s0, 0" => "\tzzz_unknown_op v0\n\tbuffer_gl0_inv"), :amd)
        @test mua.unclassified == 1 && mua.unclassified_opcodes == Dict("zzz_unknown_op" => 1) && mua.counts.other == 2 && mua.coverage ≈ 22 / 23
        @test length(ms.loops) == 2                                        # the .L_x_3 trap spin is dropped
        @test ms.loops[1].header == ".L_x_0" && ms.loops[1].depth == 1 && ms.loops[1].blocks == 3 && ms.loops[1].total == 16 && ms.loops[1].exclusive_total == 10
        @test ms.loops[2].header == ".L_x_1" && ms.loops[2].depth == 2 && ms.loops[2].total == 6
        @test ms.hot_loop.header == ".L_x_0" && ms.hot_loop_confidence === :medium && ismissing(ms.llvm_loops_agree)
        @test_throws ArgumentError instruction_mix(sass, :intel)

        # FP64-issue floor: lane-instruction rate = peak / 2 (FMA chain), floor = count × slots / rate
        fl = fp64_issue_floor(ms; n_slots = 1.0e6, peak_fp64_flops = 2.0e12, kernel_time_s = 1.2e-5)
        @test fl.scope === :hot_loop && fl.fp64_per_slot == 6 && fl.fp64_lane_instructions == 6.0e6
        @test fl.floor_s ≈ 6.0e-6 && fl.fp64_issue_fraction ≈ 0.5 && fl.confidence === :medium
        fl2 = fp64_issue_floor(ms; n_slots = 10, peak_fp64_flops = 4.0)
        @test fl2.floor_s ≈ 30.0 && ismissing(fl2.fp64_issue_fraction) && ismissing(fl2.kernel_time_s)
        flt = fp64_issue_floor(ms; n_slots = 1, peak_fp64_flops = 2.0, scope = :total)
        @test flt.fp64_per_slot == 6 && flt.confidence === :static_total
        @test_throws ArgumentError fp64_issue_floor(m0; n_slots = 1, peak_fp64_flops = 1.0)
        @test_throws ArgumentError fp64_issue_floor(ms; n_slots = 0, peak_fp64_flops = 1.0)
        @test_throws ArgumentError fp64_issue_floor(ms; n_slots = 1, peak_fp64_flops = 1.0, scope = :loop)

        # kernel_instruction_mix through the vendor hook (fake backend: AMD text natively, SASS for a target)
        ck = CompiledKernel("gpu_k", "Tuple{CompilerMetadata{…StaticSize{(256,)}…}}", 256, nothing)
        struct FakeMixGPU <: Backend end
        GPUDiagnostics.supports(::FakeMixGPU, ::Val{:native_mix}) = true
        GPUDiagnostics.supports(::FakeMixGPU, ::Val{:ir_mix}) = true
        GPUDiagnostics.backend_kernel_machine_code(::FakeMixGPU, c::CompiledKernel, target) = target === nothing ?
            (; text = amd, vendor = :amd, isa = "gfx1100", native = true, registers = 10) :
            (; text = sass, vendor = :nvidia, isa = String(target), native = false, registers = 124)
        GPUDiagnostics.backend_kernel_ir_counts(::FakeMixGPU, c::CompiledKernel, target) =
            (; functions = Dict("k" => GPUDiagnostics.IRCounts(ntuple(i -> i, length(IR_CLASSES)))), isa = something(target, "gfx1100"))
        km = kernel_instruction_mix(FakeMixGPU(), ck)
        @test km.name == ck.name && km.signature == ck.signature && km.target == "gfx1100" && km.native && km.registers == 10
        @test km.coverage == 1.0 && km.ir.target == "gfx1100" && km.ir.counts.fp64_fma == 1 && km.ir.counts.fp64_add == 2
        @test km.ir.total == sum(1:length(IR_CLASSES)) && km.ir.fp64 == sum(1:length(IR_FP64_CLASSES)) && haskey(km.ir.functions, "k")
        @test kernel_instruction_mix(FakeMixGPU(), ck; ir = false).ir === nothing
        irm = kernel_ir_mix(FakeMixGPU(), ck; target = "gfx942")
        @test irm.target == "gfx942" && irm.counts == km.ir.counts
        @test_throws BackendUnsupported kernel_ir_mix(CPU(), ck)
        @test_throws BackendUnsupported kernel_ir_mix(NoVendorBackend(), ck)
        @test km.total == 22 && km.counts == m.counts && km.hot_loop.header == ".LBB0_1"
        buf = IOBuffer()
        km2 = kernel_instruction_mix(FakeMixGPU(), ck; target = "sm_90", dump = buf)
        @test km2.target == "sm_90" && !km2.native && km2.total == 24 && String(take!(buf)) == sass
        path = tempname()
        kernel_instruction_mix(FakeMixGPU(), ck; target = :sm_90, dump = path)
        @test read(path, String) == sass
        rm(path)
        @test_throws BackendUnsupported kernel_instruction_mix(CPU(), ck)
        @test_throws BackendUnsupported kernel_instruction_mix(NoVendorBackend(), ck)
    end

    @testset "SASS parser: nvdisasm's padded annotations and long symbol names stay linear" begin
        # nvdisasm pads the `(*"SpillRefill"*)` comment on spill LDL/STL with runs of thousands of
        # spaces, and a Julia kernel's `.type`/`.size`/label lines carry mangled names thousands of
        # characters long; a backtracking operand pattern hit PCRE's match limit on such a dump.
        pad = " "^4000
        name = "_Z9gpu_k" * repeat("16CompilerMetadataI11DynamicSize12DynamicCheckv", 100)
        sass = """
        \t.section\t.text.$name,"ax",@progbits
                .type           $name,@function
                .size           $name,(.L_x_1 - $name)
        $name:
        .text.$name:
                /*0000*/                   IADD3 R1, R1, -0xf58, RZ ;
                /*0010*/                   STL.64 [R1+0xc48], R62 $pad(*"SpillRefill"*) ;
        .L_x_0:
                /*0020*/                   LDL.64 R62, [R1+0xc48] $pad(*"SpillRefill"*) ;
                /*0030*/                   DFMA R62, R62, R4, R62 ;
                /*0040*/               @P0 BRA `(.L_x_0) $pad;
                /*0050*/                   BRA.U !UP0, `(.L_x_0) $pad;
                /*0060*/                   EXIT ;
        """
        @test length(name) > 4000
        t = @elapsed (sb = _parse_machine_code(sass, :nvidia))
        @test t < 1.0
        @test [b.label for b in sb] == [name, ".text." * name, ".L_x_0"]
        @test sb[2].opcodes == ["IADD3", "STL.64"] && sb[2].fallthrough
        @test sb[3].opcodes == ["LDL.64", "DFMA", "BRA", "BRA.U", "EXIT"]
        @test sb[3].targets == [".L_x_0", ".L_x_0"] && !sb[3].fallthrough   # both branches conditional, then EXIT
        mp = instruction_mix(sass, :nvidia)
        @test mp.total == 7 && mp.counts.mem_store == 1 && mp.counts.mem_load == 1 && mp.counts.fp64_fma == 1
        @test mp.opcodes["STL.64"] == 1 && mp.coverage == 1.0
        @test mp.hot_loop.header == ".L_x_0" && mp.hot_loop.total == 5
    end

    @testset "atomic-expansion fallback blocks (AMD): counted apart, not as memory traffic" begin
        # The shape LLVM emits for `atomicrmw` on a generic pointer: a global path (flat_atomic
        # cmpswap loop), a private path (scratch load/store) and a shared path (ds_*), selected by
        # address-space checks; the asm printer names the machine blocks after their IR blocks.
        amd_atomic = """
        k:
        \ts_load_b64 s[0:1], s[4:5], 0x0
        \ts_cmp_lg_u64 s[0:1], 0
        \ts_cbranch_scc1 .LBB0_3
        ; %bb.1:                                ; %atomicrmw.shared12
        \tds_cmpst_rtn_b64 v[2:3], v0, v[4:5], v[6:7]
        \ts_branch .LBB0_5
        .LBB0_3:                                ; %atomicrmw.check.private
        \ts_cmp_eq_u32 s2, s3
        \ts_cbranch_scc1 .LBB0_6
        ; %bb.4:                                ; %atomicrmw.private527
        \tscratch_load_dwordx2 v[2:3], off, s6
        \ts_waitcnt vmcnt(0)
        \tv_cndmask_b32_e32 v3, v3, v4, vcc
        \tscratch_store_dwordx2 off, v[2:3], s6
        \ts_branch .LBB0_5
        .LBB0_6:                                ; %atomicrmw.global
        \tflat_atomic_cmpswap_x2 v[2:3], v[4:7] sc1
        \ts_waitcnt vmcnt(0) lgkmcnt(0)
        .LBB0_5:                                ; %atomicrmw.phi529
        \tglobal_store_b64 v[0:1], v[2:3], off
        \ts_endpgm
        """
        ma = instruction_mix(amd_atomic, :amd)
        @test ma.counts.atomic_fallback == 7          # shared path: ds_cmpst, s_branch; private path: load, waitcnt, cndmask, store, s_branch
        @test ma.counts.mem_load == 0 && ma.counts.mem_store == 1 && ma.counts.lds == 0   # the fallback paths' traffic is not memory traffic
        @test ma.counts.mem_atomic == 1                # the real (global) path still counts
        # the memory breakdown leaves the same blocks out: no scratch, no LDS, the generic atomic and the store remain
        @test ma.memory.local_load == 0 && ma.memory.local_store == 0 && ma.memory.shared_atomic == 0
        @test [(a.space, a.op) for a in ma.accesses] == [(:generic, :atomic), (:global, :store)]
        @test ma.total == 16 && sum(ma.counts) == ma.total
        blocks = GPUDiagnostics._parse_amd_isa(amd_atomic)
        @test [b.ir_name for b in blocks] == [nothing, "atomicrmw.shared12", "atomicrmw.check.private", "atomicrmw.private527", "atomicrmw.global", "atomicrmw.phi529"]
        @test count(GPUDiagnostics._is_atomic_fallback, blocks) == 2
        @test occursin("atomic_fallback", sprint(show, MIME"text/plain"(), ma))
        # the same opcodes outside an annotated fallback block keep their opcode classes
        plain = instruction_mix("k:\n\tscratch_load_dwordx2 v[2:3], off, s6\n\tscratch_store_dwordx2 off, v[2:3], s6\n\ts_endpgm\n", :amd)
        @test plain.counts.mem_load == 1 && plain.counts.mem_store == 1 && plain.counts.atomic_fallback == 0
        # SASS has no block names: nothing is ever classified as fallback
        @test all(b -> b.ir_name === nothing, GPUDiagnostics._parse_sass("/*0000*/ ATOM.E.ADD.F64.FTZ.RN R2, [R4.64], R6 ;\n/*0010*/ EXIT ;\n"))
    end

    @testset "memory traffic by cause: spills, private arrays, source lines" begin
        # Real listings of test/fixtures/memory/kernels_*.jl (generate.jl recompiles them): a
        # register-capped kernel that spills, and a tuple read at a run-time index.
        fx(f) = read(joinpath(@__DIR__, "fixtures", "memory", f), String)
        # the space split covers exactly the instructions of the existing memory classes
        function covers(m)
            M = m.memory
            return M.global_load + M.generic_load + M.local_load == m.counts.mem_load &&
                M.global_store + M.generic_store + M.local_store == m.counts.mem_store &&
                M.global_atomic + M.generic_atomic == m.counts.mem_atomic
        end

        # NVIDIA, sm_89, maxregs = 32: every local access is a tagged spill, half of them in the loop
        sp = instruction_mix(fx("spill_sm89.sass"), :nvidia)
        @test covers(sp) && sp.line_info
        @test sp.memory.local_load == sp.memory.spill_load == 43 && sp.memory.local_store == sp.memory.spill_store == 43
        @test sp.memory.spill_load_bytes == 340
        @test sp.hot_loop.memory.spill_load == 22 && sp.hot_loop.memory.spill_store == 22
        s1 = first(memory_sites(sp))
        @test s1.site == "/example/kernels_cuda.jl:11" && s1.accesses == s1.spills == s1.hot_loop == 44   # the fma chain in the loop
        @test all(r -> r.spills == r.accesses, memory_sites(sp))

        # NVIDIA private array: local memory without a single spill; the read sits in the loop
        pr = instruction_mix(fx("private_sm89.sass"), :nvidia)
        @test covers(pr) && pr.memory.spill_load == 0 && pr.memory.spill_store == 0
        @test pr.memory.local_load == 33 && pr.memory.local_store == 17
        @test pr.hot_loop.memory.local_load == 16 && pr.hot_loop.memory.global_load == 0
        @test pr.counts.lds == 20 && pr.memory.shared_load == 0      # `@!PT LDS RZ, [RZ]` padding never executes
        rows = memory_sites(pr)
        @test rows[1].site == "/example/kernels_cuda.jl:28" && rows[1].loads == 33 && rows[1].hot_loop == 16 && rows[1].spills == 0
        @test rows[2].site == "/example/kernels_cuda.jl:25" && rows[2].stores == 8 && rows[2].bytes == 64   # the tuple's construction
        # exception messages (CUDACore's printf arguments) are attributed to the runtime, outside the loop
        @test any(r -> occursin("CUDACore", r.site) && r.hot_loop == 0, rows)
        @test rows[1].stack == [(file = "./float.jl", line = 492), (file = "/example/kernels_cuda.jl", line = 28)]   # ptxas files the load under its `+`
        @test only(memory_sites(pr; hot_loop = true)).site == rows[1].site
        # where each access sits: its offset in the kernel's one code block, and its function
        entry = "_Z9k_private13CuDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_"
        @test unique(a.function_name for a in pr.accesses) == [entry, "gpu_report_exception", "gpu_signal_exception", "julia_throw_boundserror_1537"]
        @test first(pr.accesses).offset == 0x130 && first(pr.accesses).opcode == "LDG.E"
        @test issorted([a.offset for a in pr.accesses]; lt = <=)                  # one code block: offsets never restart per function
        @test all(a -> a.function_name == entry, filter(a -> a.hot_loop, pr.accesses))
        # the exception path by function: all of this kernel's generic instructions and 9 of its local stores
        @test is_exception_helper("gpu_report_exception") && is_exception_helper("gpu_signal_exception") && is_exception_helper("julia_throw_boundserror_1537")
        @test !is_exception_helper(entry) && !is_exception_helper("julia_spilling_callee_2703") && !is_exception_helper("gpu_malloc")
        @test all(a -> is_exception_helper(a.function_name), filter(a -> a.space === :generic, pr.accesses))
        user_rows = memory_sites(pr; functions = !is_exception_helper)
        @test [(r.site, r.accesses) for r in user_rows] == [("/example/kernels_cuda.jl:28", 33), ("/example/kernels_cuda.jl:25", 8)]
        @test sum(r.accesses for r in rows) - sum(r.accesses for r in user_rows) == 9
        @test isempty(memory_sites(pr; spaces = (:generic,), functions = !is_exception_helper))
        @test first(memory_sites(pr; frame = first)).site == "./float.jl:492"
        @test sum(r.accesses for r in memory_sites(pr; spaces = (:generic,))) == pr.memory.generic_load + pr.memory.generic_store + pr.memory.generic_atomic
        @test_throws ArgumentError memory_sites(pr; spaces = (:texture,))

        # AMD gfx942 (architected flat scratch): `scratch_*` with `; N-byte Folded Spill/Reload`
        sa = instruction_mix(fx("spill_gfx942.s"), :amd)
        @test covers(sa) && sa.line_info
        @test sa.memory.local_load == sa.memory.spill_load == 173 && sa.memory.local_store == sa.memory.spill_store == 161
        @test sa.hot_loop.memory.spill_load == 35
        @test first(memory_sites(sa)).site == "/example/kernels_amdgpu.jl:11"
        @test any(r -> r.site == "(no line info)", memory_sites(sa))       # spill code at line 0
        # the kernel's own metadata counts the spilled 32-bit registers: 4 bytes of tagged spill store each
        @test sa.memory.spill_store_bytes == 4 * _parse_amdgpu_kernel_info(fx("spill_gfx942.s"))["vgpr_spill_count"] == 1288
        pa = instruction_mix(fx("private_gfx942.s"), :amd)
        @test covers(pa) && pa.memory.spill_load == 0 && pa.memory.local_store_bytes == 256   # 64 floats
        @test only(memory_sites(pa; hot_loop = true)).site == "/example/kernels_amdgpu.jl:29"
        # gfx90a: scratch through the private segment buffer (`buffer_* … s[0:3], s33`)
        pb = instruction_mix(fx("private_gfx90a.s"), :amd)
        @test covers(pb) && pb.memory.local_store == 64 && pb.memory.global_store == 1
        @test all(a -> startswith(a.opcode, "buffer_"), filter(a -> a.space === :local, pb.accesses))
        # gfx950, the native listing of an MI350X: a device function that was not inlined reads the aggregate it
        # was handed with a scratch access, local in the listing itself (on NVIDIA that read is a generic `LD`)
        ca = instruction_mix(fx("call_gfx950.s"), :amd)
        callee = only(filter(a -> startswith(a.function_name, "julia_p_callee"), ca.accesses))
        @test (callee.opcode, callee.space, callee.op, callee.spill) == ("scratch_load_dwordx2", :local, :load, false)
        @test covers(ca) && (ca.memory.local_load, ca.memory.local_store, ca.memory.generic_load, ca.memory.spill_store) == (1, 8, 0, 0)
        @test any(r -> endswith(r.site, "amd_probe.jl:31"), memory_sites(ca))
        # AMD listings are assembly text: no offsets; the function is the label the code follows
        @test all(a -> ismissing(a.offset), pa.accesses)
        @test only(unique(a.function_name for a in pa.accesses)) == "_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_"

        # opcode grammar: spaces, widths, what is not memory
        amd = instruction_mix("""
        k:
        \tbuffer_store_dword v2, off, s[16:19], s33 offset:608 ; 4-byte Folded Spill
        \tbuffer_load_dword v1, v0, s[8:11], 0 offen
        \tglobal_load_dwordx4 v[0:3], v4, s[2:3]
        \tflat_load_ubyte v5, v[6:7]
        \tds_read2_b64 v[8:11], v12 offset1:1
        \tds_add_u32 v12, v13
        \tds_bpermute_b32 v1, v2, v3
        \tbuffer_wbl2 sc1
        \tv_accvgpr_write_b32 a0, v1
        \ts_endpgm
        """, :amd)
        @test [(a.space, a.op, a.bytes, a.spill) for a in amd.accesses] == [(:local, :store, 4, true), (:global, :load, 4, false),
            (:global, :load, 16, false), (:generic, :load, 1, false), (:shared, :load, 16, false), (:shared, :atomic, 4, false)]
        sass = instruction_mix("""
        /*0000*/ LDG.E.128 R4, [R2.64] ;
        /*0010*/ STL.64 [R1+0x8], R4 (*"SpillRefill"*);
        /*0020*/ LDL R6, [R6] ;
        /*0030*/ ATOMG.E.ADD.F64.RN.STRONG.GPU PT, R8, [R2.64], R10 ;
        /*0040*/ RED.E.ADD.F32.FTZ.RN.STRONG.GPU [R2.64], R5 ;
        /*0050*/ LDS.U16 R7, [R9] ;
        /*0060*/ @!PT LDS RZ, [RZ] ;
        /*0070*/ ULDC.64 UR4, c[0x0][0x118] ;
        /*0080*/ EXIT ;
        """, :nvidia)
        @test [(a.space, a.op, a.bytes, a.spill) for a in sass.accesses] == [(:global, :load, 16, false), (:local, :store, 8, true),
            (:local, :load, 4, false), (:global, :atomic, 8, false), (:generic, :atomic, 4, false), (:shared, :load, 2, false)]
        @test !sass.line_info && first(memory_sites(sass)).site == "(no line info)"
        @test sass.memory.spill_store == 1 && sass.memory.local_store == 1 && sass.memory.local_load == 1
        @test [a.offset for a in sass.accesses] == [0x00, 0x10, 0x20, 0x30, 0x40, 0x50]
        # a frame selector is only called on stacks that have frames
        @test first(memory_sites(sass; frame = first)).site == "(no line info)" && first(memory_sites(sass; frame = last)).site == "(no line info)"
        # widths: the `d16` suffix names the destination half, an ldmatrix moves one register per matrix
        @test GPUDiagnostics._amd_width("global_load_ubyte_d16") == 1 && GPUDiagnostics._amd_width("global_load_short_d16_hi") == 2
        @test GPUDiagnostics._sass_width("LDSM.16.M88.4") == 16 && GPUDiagnostics._sass_width("LDSM.16.M88") == 4
        @test GPUDiagnostics._sass_width("LDG.E.ENL2.256") == 32 && GPUDiagnostics._sass_width("STG.E.128") == 16
        # a buffer access through s[0:3] is scratch only on a target that addresses scratch through a buffer
        through_buffer(target) = only(instruction_mix("\t.amdgcn_target \"amdgcn-amd-amdhsa-unknown-$target\"\nk:\n\tbuffer_load_dword v1, v0, s[0:3], 0 offen\n\ts_endpgm\n", :amd).accesses).space
        @test through_buffer("gfx90a") === :local && through_buffer("gfx942") === :global && through_buffer("gfx1100") === :global
        @test through_buffer("gfx950:sramecc+") === :global && through_buffer("gfx90a:sramecc+") === :local      # the directive with features, as the gfx950 fixture has it
        @test startswith(fx("call_gfx950.s"), "\t.amdgcn_target \"amdgcn-amd-amdhsa-unknown-gfx950:sramecc+\"")
        # a `.loc` without the printer's comment still names its file through the `.file` table
        bare = instruction_mix("\t.file 2 \"/src\" \"k.jl\"\nk:\n\t.loc 2 8 2\n\tscratch_load_dword v1, off, s32\n\ts_endpgm\n", :amd)
        @test only(bare.accesses).stack == [(file = "/src/k.jl", line = 8)]
        @test GPUDiagnostics._amd_loc_stack(25, "/src/[gen]/k.jl:25 @[ /src/k.jl:22 ]") == [(file = "/src/[gen]/k.jl", line = 25), (file = "/src/k.jl", line = 22)]
        # image and typed-buffer accesses are device memory
        img = GPUDiagnostics._amd_access("image_load", " v[0:3], v[4:5], s[0:7] dmask:0xf dim:SQ_RSRC_IMG_2D", SourceFrame[])
        tbuf = GPUDiagnostics._amd_access("tbuffer_store_format_xyzw", " v[0:3], v4, s[0:3], 0 format:[BUF_FMT_32_FLOAT] idxen", SourceFrame[])
        @test (img.space, img.op) == (:global, :load) && (tbuf.space, tbuf.op) == (:global, :store)
        # a spill to shared memory keeps its tag and its space; `memory.spill_*` are the local ones
        sh = instruction_mix("""
        /*0000*/ STS [R0], R4 (*"SpillRefill"*);
        /*0010*/ LDS R4, [R0] (*"SpillRefill"*);
        /*0020*/ EXIT ;
        """, :nvidia)
        @test all(a -> a.spill && a.space === :shared, sh.accesses) && sh.memory.spill_store == 0 && sh.memory.shared_store == 1
        @test only(memory_sites(sh; spaces = (:shared,))).spills == 2
        @test all(a -> ismissing(a.offset) && a.function_name == "k", amd.accesses)
        # a callee assembled out of line: its own label inside the kernel's code block, offsets running on
        two = instruction_mix(raw"""
        _Z1kv:
        .text._Z1kv:
        /*0000*/ STL [R1], R8 ;
        /*0010*/ CALL.REL.NOINC `($_Z1kv$julia_callee_12) ;
        /*0020*/ EXIT ;
        $_Z1kv$julia_callee_12:
        /*0030*/ LD.E.64 R4, [R2.64] ;
        .L_x_1:
        /*0040*/ LDL R5, [R1] ;
        /*0050*/ RET.REL.NODEC R20 `(_Z1kv) ;
        """, :nvidia)
        @test [(a.function_name, a.offset, a.space) for a in two.accesses] ==
            [("_Z1kv", 0x00, :local), ("julia_callee_12", 0x30, :generic), ("julia_callee_12", 0x40, :local)]
        # a source line does not carry over into the next function
        leak = instruction_mix(raw"""
        _Z1av:
        	//## File "/b.jl", line 42
        /*0000*/ STL [R1], R8 ;
        /*0010*/ EXIT ;
        $_Z1av$other:
        /*0020*/ STL [R1], R9 ;
        /*0030*/ RET.REL.NODEC R20 `(_Z1av) ;
        """, :nvidia)
        @test leak.accesses[1].stack == [(file = "/b.jl", line = 42)] && isempty(leak.accesses[2].stack)
        # a listing that gives a callee a code section of its own restarts the offsets there: unknown, not reused
        apart = instruction_mix(raw"""
        .text._Z1kv:
        /*0000*/ STL [R1], R8 ;
        /*0010*/ EXIT ;
        .text.helper:
        /*0000*/ LDL R5, [R1] ;
        /*0010*/ RET.REL.NODEC R20 `(_Z1kv) ;
        """, :nvidia)
        @test apart.accesses[1].offset == 0 && ismissing(apart.accesses[2].offset) && apart.accesses[2].function_name == "helper"
        # the site table: one space as a symbol, a rowless table when nothing matches, rows that own their stack
        @test memory_sites(pr; spaces = :global) == memory_sites(pr; spaces = (:global,))
        nothing_shared = memory_sites(pr; spaces = :shared)
        @test isempty(nothing_shared) && GPUDiagnostics.Tables.istable(nothing_shared)
        @test eltype(nothing_shared) === eltype(memory_sites(pr)) && isconcretetype(eltype(nothing_shared))        # the columns of a table with rows
        @test GPUDiagnostics.Tables.schema(nothing_shared).names == fieldnames(eltype(nothing_shared)) && :spills in fieldnames(eltype(nothing_shared))
        @test fieldtype(eltype(nothing_shared), :line) == Union{Missing, Int} && fieldtype(eltype(nothing_shared), :bytes) == Int &&
            fieldtype(eltype(nothing_shared), :spaces) == Vector{Symbol} && !(nothing_shared isa Vector{NamedTuple})
        empty!(first(memory_sites(pr)).stack)
        @test !isempty(first(memory_sites(pr)).stack) && pr.line_info

        # line tables: nvdisasm's inlining chain and the AMDGPU printer's `.loc` comments, innermost first
        lined = instruction_mix("""
        \t//## File "./tuple.jl", line 34 inlined at "/src/k.jl", line 25
        \t//## File "/src/k.jl", line 25
        /*0000*/ LDL R7, [R6+-0x4] ;
        /*0010*/ LDL R8, [R6] ;
        \t//## File "/src/k.jl", line 0
        /*0020*/ STL [R1], R8 ;
        /*0030*/ EXIT ;
        """, :nvidia)
        @test lined.accesses[1].stack == [(file = "./tuple.jl", line = 34), (file = "/src/k.jl", line = 25)]
        @test lined.accesses[2].stack == lined.accesses[1].stack && isempty(lined.accesses[3].stack)
        @test GPUDiagnostics._amd_loc_stack(25, "/src/k.jl:25 @[ ntuple.jl:68 @[ /src/k.jl:22 ] ]") ==
            [(file = "/src/k.jl", line = 25), (file = "ntuple.jl", line = 68), (file = "/src/k.jl", line = 22)]
        @test isempty(GPUDiagnostics._amd_loc_stack(0, "runtime.jl:0:0")) && isempty(GPUDiagnostics._amd_loc_stack(7, nothing))

        # the default site: the innermost frame outside Base, the stdlib and installed packages
        st = [(file = "./float.jl", line = 492), (file = "/depot/packages/ForwardDiff/abc/src/dual.jl", line = 140),
            (file = "/home/u/.julia/dev/Mine/src/push.jl", line = 77), (file = "/home/u/.julia/dev/Mine/src/kernel.jl", line = 12)]
        @test user_frame(st) == st[3]
        # Julia's own files with the path of the installation, as newer versions print them
        base = SourceFrame(("/home/u/.julia/juliaup/julia-1.13.5+0.x64.linux.gnu/share/julia/base/float.jl", 492))
        @test user_frame([SourceFrame(("share/julia/JuliaSyntax/src/a.jl", 3)), st[3]]) == st[3]
        @test user_frame([base, st[3]]) == st[3] && user_frame([SourceFrame(("/home/u/share/julia/kernels.jl", 1)), st[3]]).line == 1
        @test user_frame(st[1:2]) == st[2] && user_frame(SourceFrame[]) === nothing   # no user frame: the outermost

        # report layer
        d = diagnostics_dict(sp; prefix = "kernel_mix_")
        @test d["kernel_mix_mem_spill_load"] == 43 && d["kernel_mix_hot_loop_mem_spill_store"] == 22 && d["kernel_mix_line_info"] === true
        @test all(k -> haskey(d, "kernel_mix_mem_" * String(k)), MEMORY_CLASSES)
        txt = sprint(show, MIME"text/plain"(), pr)
        @test occursin("memory instructions by space", txt) && occursin("local-memory sites", txt) && occursin("kernels_cuda.jl:28", txt)
    end

    @testset "allocas left in the optimized IR (LLVM.jl)" begin
        fx(f) = read(joinpath(@__DIR__, "fixtures", "memory", f), String)
        allocas(f) = LLVM.Context() do ctx
            GPUDiagnostics._ir_allocas(LLVM, parse(LLVM.Module, fx(f)))
        end
        # The .ll fixtures are LLVM 20 output (`getelementptr inbounds nuw`), which an older LLVM
        # cannot parse: there the walker is tested on the hand-written modules below only.
        ir_fixtures = LLVM.version() >= v"19"
        ir_fixtures || @info "IR fixtures skipped: they need LLVM 19 or newer to parse" LLVM.version()
        counts = GPUDiagnostics.IRCounts(ntuple(_ -> 0, length(IR_CLASSES)))
        if ir_fixtures
            nv = allocas("private_sm89.ll")
            t = nv[1]
            @test t.name == "new::Tuple" && t.type == "[16 x float]" && t.bytes == 64 && t.addrspace == 0
            @test t.reasons == [:dynamic_index] && t.dynamic_loads == t.loads == 5 && t.stores == 16 && isempty(t.escapes)
            @test GPUDiagnostics._alloca_site(t) == (file = "/example/kernels_cuda.jl", line = 28)
            # the exception path's printf arguments: passed to vprintf, outside the kernel function
            ex = nv[2:end]
            @test length(ex) == 3 && all(a -> a.escapes == ["vprintf"] && a.reasons == [:escapes] && a.function_name == "gpu_report_exception", ex)
            @test all(a -> startswith(a.type, "%printf_args"), ex)
            @test all(a -> [s.op for s in a.sites if s.op === :call] == [:call], ex)      # the call is a site of its own
            amd = only(allocas("private_gfx942.ll"))
            @test amd.type == "[64 x float]" && amd.bytes == 256 && amd.addrspace == 5 && amd.reasons == [:dynamic_index]
            @test GPUDiagnostics._alloca_site(amd) == (file = "/example/kernels_amdgpu.jl", line = 29)
            # report layer
            ir = IRMix("sm_89", 0, 0, counts, Dict("k" => counts), nv)
            d = diagnostics_dict(ir; prefix = "kernel_ir_")
            @test d["kernel_ir_allocas"] == 4 && d["kernel_ir_alloca_bytes"] == 64 + 8 + 32 + 32
            @test d["kernel_ir_allocas_dynamic_index"] == 1 && d["kernel_ir_allocas_escaping"] == 3
            txt = sprint(show, MIME"text/plain"(), ir)
            @test occursin("allocas left in memory (4)", txt) && occursin("new::Tuple", txt) && occursin("→ vprintf", txt)
            @test occursin("dynamic_index", sprint(show, t))
        end
        # the walker's other paths on a hand-written module: a literal struct, a memcpy, an address
        # stored to memory, a pointer phi, a constant-offset-only array
        hand = LLVM.Context() do ctx
            GPUDiagnostics._ir_allocas(LLVM, parse(LLVM.Module, """
            declare void @llvm.memcpy.p0.p0.i64(ptr, ptr, i64, i1)
            define void @k(ptr %out, ptr %src, i1 %c, ptr %slot) {
              %s = alloca { float, i32 }, align 4
              %a = alloca [4 x float], align 4
              %b = alloca [2 x double], align 8
              %e = alloca [8 x i8], align 1
              store float 1.0, ptr %s, align 4
              call void @llvm.memcpy.p0.p0.i64(ptr %a, ptr %src, i64 16, i1 false)
              %a1 = getelementptr inbounds [4 x float], ptr %a, i64 0, i64 1
              %a3 = getelementptr inbounds [4 x float], ptr %a, i64 0, i64 3
              br i1 %c, label %l, label %r
            l:
              br label %j
            r:
              br label %j
            j:
              %p = phi ptr [ %a1, %l ], [ %a3, %r ]
              %v = load float, ptr %p, align 4
              store float %v, ptr %out, align 4
              %b1 = getelementptr inbounds [2 x double], ptr %b, i64 0, i64 1
              store double 2.0, ptr %b1, align 8
              store ptr %e, ptr %slot, align 8
              ret void
            }
            """))
        end
        byname = Dict(a.name => a for a in hand)
        @test byname["s"].type == "{ float, i32 }" && byname["s"].bytes == 8 && isempty(byname["s"].reasons)
        @test byname["a"].reasons == [:dynamic_index, :memcpy] && byname["a"].dynamic_loads == 1 && byname["a"].memcpys == 1
        @test isempty(byname["b"].reasons) && byname["b"].stores == 1 && byname["b"].dynamic_stores == 0   # constant offsets only
        @test byname["e"].escapes == ["store"] && byname["e"].reasons == [:escapes]
        @test all(a -> isempty(a.sites) || all(s -> isempty(s.stack), a.sites), hand)   # no debug info: no stacks
        # operand roles: a block move inside one array is one operation; an address used as the VALUE of a
        # store or cmpxchg is handed on, not accessed; a select of one pointer is no run-time index; an
        # alloca whose only use is a call still has a site
        roles = LLVM.Context() do ctx
            GPUDiagnostics._ir_allocas(LLVM, parse(LLVM.Module, """
            declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)
            declare void @reader(ptr)
            define void @f(i1 %c, ptr %slot) {
              %a = alloca [8 x i64]
              %b = alloca [8 x i64]
              %s = alloca ptr
              %d = alloca [4 x i64]
              %e = alloca [4 x i64]
              %g = getelementptr [8 x i64], ptr %a, i64 0, i64 1
              call void @llvm.memmove.p0.p0.i64(ptr %g, ptr %a, i64 8, i1 false)
              %old = cmpxchg ptr %slot, ptr null, ptr %b monotonic monotonic
              store ptr %s, ptr %s
              %p = select i1 %c, ptr %d, ptr %d
              %v = load i64, ptr %p
              call void @reader(ptr %e)
              ret void
            }
            """))
        end
        r = Dict(a.name => a for a in roles)
        @test r["a"].memcpys == 1 && length(r["a"].sites) == 1 && r["a"].reasons == [:memcpy]
        @test r["b"].atomics == 0 && r["b"].escapes == ["cmpxchg"] && isempty(r["b"].sites)
        @test r["s"].stores == 1 && r["s"].escapes == ["store"]
        @test r["d"].loads == 1 && r["d"].dynamic_loads == 0 && isempty(r["d"].reasons)
        @test r["e"].escapes == ["reader"] && [x.op for x in r["e"].sites] == [:call]
        # sizes (the count is unsigned, an overflowing product or a run-time count is unknown) and one site
        # per block operation or call, through a run-time offset if any pointer reaching it is
        more = LLVM.Context() do ctx
            GPUDiagnostics._ir_allocas(LLVM, parse(LLVM.Module, """
            declare void @llvm.memmove.p0.p0.i64(ptr, ptr, i64, i1)
            declare void @two(ptr, ptr)
            define void @f(i64 %i, i64 %n) {
              %a = alloca [8 x i64]
              %b = alloca [8 x i64]
              %one = alloca i32, i1 true
              %big = alloca i32, i64 4611686018427387904
              %vla = alloca i32, i64 %n
              %g = getelementptr i64, ptr %a, i64 %i
              call void @llvm.memmove.p0.p0.i64(ptr %a, ptr %g, i64 8, i1 false)
              %h = getelementptr [8 x i64], ptr %b, i64 0, i64 1
              call void @two(ptr %b, ptr %h)
              ret void
            }
            """))
        end
        q = Dict(a.name => a for a in more)
        @test q["a"].memcpys == 1 && q["a"].reasons == [:dynamic_index, :memcpy] && only(q["a"].sites).dynamic
        @test q["b"].escapes == ["two"] && [x.op for x in q["b"].sites] == [:call]
        @test q["one"].bytes == 4 && ismissing(q["big"].bytes) && ismissing(q["vla"].bytes)
        # report layer: unknown is not zero
        dh = diagnostics_dict(IRMix("sm_89", 0, 0, counts, Dict("k" => counts), hand); prefix = "kernel_ir_")
        @test dh["kernel_ir_allocas"] == 4 && dh["kernel_ir_alloca_bytes"] == 8 + 16 + 16 + 8
        @test dh["kernel_ir_allocas_dynamic_index"] == 1 && dh["kernel_ir_allocas_escaping"] == 1
        none = diagnostics_dict(IRMix("sm_89", 0, 0, counts, Dict("k" => counts), missing); prefix = "kernel_ir_")
        @test !any(k -> occursin("alloca", k), keys(none))                       # a backend that reports no allocas
        vla = IRAlloca("k", "v", "float", missing, 0, 0, 0, 0, 0, 0, 0, String[], Symbol[], eltype(fieldtype(IRAlloca, :sites))[])
        dv = diagnostics_dict(IRMix("sm_89", 0, 0, counts, Dict("k" => counts), [vla]); prefix = "kernel_ir_")
        @test dv["kernel_ir_allocas"] == 1 && !haskey(dv, "kernel_ir_alloca_bytes")   # a run-time-sized alloca: no byte sum
        @test occursin("allocas left in memory (4)", sprint(show, MIME"text/plain"(), IRMix("sm_89", 0, 0, counts, Dict("k" => counts), hand)))
    end

    @testset "typed IR walker on a stand-in LLVM.jl module" begin
        # _ir_counts takes the LLVM.jl module binding as an argument (AMDGPU.LLVM / CUDACore.LLVM in
        # the extensions); the same duck-typed surface is provided here by a tiny stand-in so the
        # walker's typing logic (double vs float by operand type, intrinsics by name) is CPU-tested.
        Fake = FakeLLVM
        dbl, flt, i64 = Fake.DoubleType(), Fake.FloatType(), Fake.IntType()
        v2d = Fake.VectorType(dbl)
        fma64 = Fake.Function("llvm.fma.f64", true); sqrt64 = Fake.Function("llvm.sqrt.f64", true)
        fabs64 = Fake.Function("llvm.fabs.f64", true); fma32 = Fake.Function("llvm.fma.f32", true)
        lifetime = Fake.Function("llvm.lifetime.start.p0", true); helper = Fake.Function("julia_helper", true)
        A = Fake.API
        insts = [
            Fake.Inst(A.LLVMFMul, dbl, [Fake.Val(dbl)]), Fake.Inst(A.LLVMFAdd, dbl, [Fake.Val(dbl)]),
            Fake.Inst(A.LLVMFSub, dbl, [Fake.Val(dbl)]), Fake.Inst(A.LLVMFDiv, dbl, [Fake.Val(dbl)]),
            Fake.Inst(A.LLVMFNeg, dbl, [Fake.Val(dbl)]), Fake.Inst(A.LLVMFMul, flt, [Fake.Val(flt)]),
            Fake.Inst(A.LLVMFCmp, i64, [Fake.Val(dbl), Fake.Val(dbl)]), Fake.Inst(A.LLVMFCmp, i64, [Fake.Val(flt)]),
            Fake.Inst(A.LLVMSIToFP, dbl, [Fake.Val(i64)]), Fake.Inst(A.LLVMFPToSI, i64, [Fake.Val(dbl)]),
            Fake.Inst(A.LLVMFPTrunc, flt, [Fake.Val(dbl)]), Fake.Inst(A.LLVMSIToFP, flt, [Fake.Val(i64)]),
            Fake.Inst(A.LLVMCall, dbl, [], fma64), Fake.Inst(A.LLVMCall, dbl, [], sqrt64),
            Fake.Inst(A.LLVMCall, dbl, [], fabs64), Fake.Inst(A.LLVMCall, flt, [], fma32),
            Fake.Inst(A.LLVMCall, i64, [], lifetime), Fake.Inst(A.LLVMCall, i64, [], helper),
            Fake.Inst(A.LLVMAdd, i64, []), Fake.Inst(A.LLVMICmp, i64, []), Fake.Inst(A.LLVMSelect, dbl, []),
            Fake.Inst(A.LLVMLoad, dbl, []), Fake.Inst(A.LLVMStore, i64, []), Fake.Inst(A.LLVMAtomicRMW, i64, []),
            Fake.Inst(A.LLVMBr, i64, []), Fake.Inst(A.LLVMRet, i64, []), Fake.Inst(A.LLVMPHI, dbl, []),
            Fake.Inst(A.LLVMGetElementPtr, i64, []), Fake.Inst(A.LLVMFMul, v2d, [Fake.Val(v2d)]),
        ]
        mod = Fake.Module([Fake.Function("kernel", false, [Fake.Block(insts)]), Fake.Function("decl_only", true, [])])
        per = _ir_counts(Fake, mod)
        @test collect(keys(per)) == ["kernel"]
        c = per["kernel"]
        @test c.fp64_mul == 2 && c.fp64_add == 2 && c.fp64_div == 1 && c.fp64_neg == 1 && c.fp64_cmp == 1
        @test c.fp64_cvt == 3 && c.fp64_fma == 1 && c.fp64_sqrt == 1 && c.fp64_intrinsic == 1
        @test c.fp32 == 4 && c.int == 3 && c.call == 1 && c.mem_load == 1 && c.mem_store == 1 && c.mem_atomic == 1
        @test c.control == 2 && c.other == 3 && sum(c) == length(insts)
        # `contract`-flagged double fmul/fadd (what `muladd` lowers to) are counted separately and
        # not added to the fp64 total
        fc = FakeLLVM.Function("k", false, [FakeLLVM.Block([
            FakeLLVM.Inst(FakeLLVM.API.LLVMFMul, FakeLLVM.DoubleType(), []; contract = true),
            FakeLLVM.Inst(FakeLLVM.API.LLVMFAdd, FakeLLVM.DoubleType(), []; contract = true),
            FakeLLVM.Inst(FakeLLVM.API.LLVMFMul, FakeLLVM.DoubleType(), []),
            FakeLLVM.Inst(FakeLLVM.API.LLVMFMul, FakeLLVM.FloatType(), []; contract = true)])])
        cc = _ir_counts(FakeLLVM, FakeLLVM.Module([fc]))["k"]
        @test cc.fp64_mul == 2 && cc.fp64_add == 1 && cc.fp64_contract == 2 && cc.fp32 == 1
        @test :fp64_contract ∉ IR_FP64_CLASSES
    end

    @testset "report layer: diagnostics_dict, show, Tables.jl" begin
        # LaunchTimer on the CPU backend
        timer = LaunchTimer()
        lane = launch_lane(timer, CPU())
        for _ in 1:3
            e0 = launch_tick(timer, CPU()); sleep(0.001); launch_tock!(timer, lane, CPU(), e0)
        end
        d = diagnostics_dict(timer; prefix = "kernel_")
        @test d["gpudiagnostics_schema"] == GPUDIAGNOSTICS_SCHEMA && d["kernel_devices"] == [1] && d["kernel_launches"] == [3]
        @test d["kernel_median_s"][1] > 0 && d["kernel_s"][1] ≥ d["kernel_max_s"][1] ≥ d["kernel_first_s"][1] > 0
        @test occursin("3 launches on 1 device", sprint(show, timer)) && occursin("median_s", sprint(show, MIME"text/plain"(), timer))
        @test isempty(launch_times(LaunchTimer())) && occursin("no launches", sprint(show, MIME"text/plain"(), LaunchTimer()))
        @test collect(keys(diagnostics_dict(LaunchTimer()))) == ["gpudiagnostics_schema"]

        # instruction mix / IR mix / floor structs
        amd = "k:\n\ts_load_b64 s[0:1], s[4:5], 0x0\n.LBB0_1:\n\tv_fma_f64 v[0:1], v[2:3], v[4:5], v[6:7]\n\tv_add_f64 v[0:1], v[0:1], v[2:3]\n\ts_cbranch_scc1 .LBB0_1\n\ts_endpgm\n"
        m = instruction_mix(amd, :amd)
        @test m isa InstructionMix && m.hot_loop isa MixLoop && m.loops isa Vector{MixLoop}
        dm = diagnostics_dict(m; prefix = "kernel_mix_")
        @test dm["kernel_mix_total"] == m.total && dm["kernel_mix_fp64_fma"] == 1 && dm["kernel_mix_hot_loop_total"] == m.hot_loop.total
        @test dm["kernel_mix_hot_loop_confidence"] == String(m.hot_loop_confidence) && dm["kernel_mix_vendor"] == "amd"
        @test !haskey(dm, "kernel_mix_llvm_loops_agree")   # missing ⇒ omitted
        @test all(v isa Union{Int, Float64, Bool, String} for v in values(dm))
        txt = sprint(show, MIME"text/plain"(), m)
        @test occursin("hot loop .LBB0_1", txt) && occursin("hot loop excl.", txt) && occursin("loop nest", txt) && occursin("fp64 (all)", txt)
        @test occursin("InstructionMix(amd", sprint(show, m))
        ck = CompiledKernel("gpu_k", "sig", 256, nothing)
        struct FakeReportGPU <: Backend end
        GPUDiagnostics.supports(::FakeReportGPU, ::Val{:native_mix}) = true
        GPUDiagnostics.supports(::FakeReportGPU, ::Val{:ir_mix}) = true
        GPUDiagnostics.backend_kernel_machine_code(::FakeReportGPU, c::CompiledKernel, target) =
            (; text = amd, vendor = :amd, isa = "gfx1100", native = true, registers = missing)
        GPUDiagnostics.backend_kernel_ir_counts(::FakeReportGPU, c::CompiledKernel, target) =
            (; functions = Dict("k" => GPUDiagnostics.IRCounts(ntuple(i -> i, length(IR_CLASSES)))), isa = "gfx1100")
        km = kernel_instruction_mix(FakeReportGPU(), ck)
        @test km isa KernelInstructionMix && km.ir isa IRMix && km.counts == m.counts && km.hot_loop.total == m.hot_loop.total
        @test :counts in propertynames(km) && ismissing(km.registers)
        dk = diagnostics_dict(km; prefix = "kernel_mix_")
        @test dk["kernel_mix_target"] == "gfx1100" && dk["kernel_mix_native"] === true && dk["kernel_mix_name"] == "gpu_k"
        @test !haskey(dk, "kernel_mix_registers") && !haskey(dk, "kernel_mix_ir_total")   # IR keys live in their own dict
        di = diagnostics_dict(km.ir; prefix = "kernel_ir_")
        @test di["kernel_ir_fp64_fma"] == 1 && di["kernel_ir_total"] == km.ir.total && di["kernel_ir_target"] == "gfx1100"
        @test occursin("not in the listing", sprint(show, MIME"text/plain"(), km)) && occursin("IRMix (optimized", sprint(show, MIME"text/plain"(), km))
        fl = fp64_issue_floor(m; n_slots = 10, peak_fp64_flops = 4.0, kernel_time_s = 1.0)
        @test fl isa FP64IssueFloor
        df = diagnostics_dict(fl; prefix = "floor_")
        @test df["floor_scope"] == "hot_loop" && df["floor_fp64_per_slot"] == 2 && df["floor_kernel_time_s"] == 1.0 && haskey(df, "floor_assumptions")
        @test !haskey(diagnostics_dict(fp64_issue_floor(m; n_slots = 10, peak_fp64_flops = 4.0)), "kernel_time_s")
        @test occursin("% of the launch", sprint(show, fl)) && occursin("assumptions:", sprint(show, MIME"text/plain"(), fl))

        # KernelResources
        r = KernelResources("k", "sig", 256, 24, 0, 0, missing, 1024, KernelOccupancy(2, 16, 64, 32, 2048, 65536, 0.25), Dict{String, Any}("vgpr_count" => 24))
        dr = diagnostics_dict(r; prefix = "kernel_")
        @test dr["kernel_registers"] == 24 && dr["kernel_occupancy"] == 0.25 && dr["kernel_active_blocks_per_sm"] == 2 && dr["kernel_isa_vgpr_count"] == 24
        @test !haskey(dr, "kernel_const_mem_bytes")
        rno = KernelResources("k", "sig", 256, missing, 0, 0, missing, 1024, missing, Dict{String, Any}())
        @test !any(startswith(k, "kernel_active") || k == "kernel_occupancy" || k == "kernel_registers" for k in keys(diagnostics_dict(rno; prefix = "kernel_")))

        # GPUTelemetry: dict + Tables.jl
        tel = GPUDiagnostics._empty_telemetry(0.5, :none; columns = [:t_rel_s, :device, :power_W, :compute_util])
        tel = GPUTelemetry(tel.columns, [0.0 1 100.0 0.9; 0.5 1 120.0 NaN; 1.0 1 110.0 0.7], 3, 0.5, 1.5, 0.1, false, nothing, :none)
        dt = diagnostics_dict(tel; prefix = "sampler_")
        @test dt["sampler_ticks"] == 3 && dt["sampler_first_sample_s"] == 0.1 && dt["sampler_power_W_mean"] == 110.0 && dt["sampler_counters"] == "none"
        @test !haskey(diagnostics_dict(GPUDiagnostics._empty_telemetry(0.5, :none)), "first_sample_s")
        @test occursin("3 ticks", sprint(show, MIME"text/plain"(), tel)) && occursin("power_W_mean", sprint(show, MIME"text/plain"(), tel))
        @test GPUDiagnostics.Tables.istable(tel) && GPUDiagnostics.Tables.columnnames(tel) == tel.columns
        @test GPUDiagnostics.Tables.getcolumn(tel, :power_W) == [100.0, 120.0, 110.0] && GPUDiagnostics.Tables.getcolumn(tel, 2) == [1, 1, 1]
        @test GPUDiagnostics.Tables.schema(tel).names == Tuple(tel.columns)
        @test [r.power_W for r in GPUDiagnostics.Tables.rows(tel)] == [100.0, 120.0, 110.0]
    end

    @testset "probes: launch overhead, host snapshot, warm-up accounting" begin
        o = measure_launch_overhead(CPU(); n = 20, workgroup = 8)
        @test o isa LaunchOverhead && o.n == 20 && o.device_s ≥ 0 && o.enqueue_s > 0 && o.roundtrip_s > 0 && o.queue_depth > 0
        @test_throws BackendUnsupported measure_launch_overhead(NoVendorBackend())
        @test_throws ArgumentError measure_launch_overhead(CPU(); n = 0)
        @test diagnostics_dict(o; prefix = "launch_")["launch_n"] == 20 && occursin("queue depth", sprint(show, o))

        h = host_snapshot()
        @test h isa HostSnapshot && h.julia == string(VERSION) && h.julia_threads == Threads.nthreads() && h.cpu_threads == Sys.CPU_THREADS
        @test h.memory_total_B > h.memory_available_B > 0 && h.backend == "" && ismissing(h.gpu_driver)
        @test h.packages["KernelAbstractions"] == string(pkgversion(KA)) && haskey(h.packages, "GPUDiagnostics")
        # the machine's name goes into manifests only when asked for
        @test ismissing(h.hostname) && !haskey(diagnostics_dict(h; prefix = "host_"), "host_hostname")
        @test !occursin(gethostname(), sprint(show, h)) && !occursin(gethostname(), sprint(show, MIME"text/plain"(), h))
        hn = host_snapshot(; hostname = true)
        @test hn.hostname == gethostname() == diagnostics_dict(hn; prefix = "host_")["host_hostname"]
        @test startswith(sprint(show, hn), "HostSnapshot($(gethostname()): Julia ") && startswith(sprint(show, h), "HostSnapshot(Julia ")
        hc = host_snapshot(CPU())
        @test hc.backend == "CPU" && ismissing(hc.gpu_runtime)   # no vendor: backend_versions is empty
        struct FakeVersionsGPU <: Backend end
        GPUDiagnostics.backend_versions(::FakeVersionsGPU) = (; driver = "1.2", runtime = "3.4", package = "Fake.jl 0.1")
        hv = host_snapshot(FakeVersionsGPU())
        @test hv.gpu_driver == "1.2" && hv.gpu_runtime == "3.4" && hv.gpu_package == "Fake.jl 0.1"
        dh = diagnostics_dict(hv; prefix = "host_")
        @test dh["host_gpu_driver"] == "1.2" && dh["host_julia_threads"] == Threads.nthreads() && haskey(dh, "host_pkg_KernelAbstractions")
        @test !haskey(dh, "host_warnings") == isempty(hv.warnings)
        @test occursin("julia_threads", sprint(show, MIME"text/plain"(), hv)) && occursin("HostSnapshot(", sprint(show, hv))
        # cgroup parsing
        @test GPUDiagnostics._cpu_quota_from_max("200000 100000") == 2.0
        @test ismissing(GPUDiagnostics._cpu_quota_from_max("max 100000")) && ismissing(GPUDiagnostics._cpu_quota_from_max("garbage"))
        @test GPUDiagnostics._cpu_quota_from_max("50000 100000") == 0.5
        # warm-up accounting on the LaunchTimer
        timer = LaunchTimer()
        lane = launch_lane(timer, CPU())
        for i in 1:3
            e0 = launch_tick(timer, CPU()); sleep(i == 1 ? 0.02 : 0.001); launch_tock!(timer, lane, CPU(), e0)
        end
        f = first_launch_s(timer)
        @test f[1] ≈ launch_times(timer)[1][1] && f[1] > 0.015
        @test length(launch_times(timer; skip_first = true)[1]) == 2 && all(<(0.015), launch_times(timer; skip_first = true)[1])
        @test isempty(first_launch_s(LaunchTimer()))
    end

    include("hw_counters.jl")
    include("cache_traffic.jl")
    include("gpu_metrics.jl")
end
