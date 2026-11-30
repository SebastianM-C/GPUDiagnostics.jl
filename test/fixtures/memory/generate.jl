# Regenerates the memory-traffic fixtures from kernels_cuda.jl / kernels_amdgpu.jl. No GPU is
# needed: the kernels are compiled for fixed targets through GPUCompiler, the vendor packages'
# bundled ptxas/nvdisasm and the ROCm device-library artifact.
#
#     julia --project=test/gpu test/fixtures/memory/generate.jl
#
# Paths are rewritten so the fixtures carry no machine details: this directory becomes
# `/example`, the depot's `packages/` becomes `/depot/packages`, the home directory `/home/user`.
# Runs of spaces (nvdisasm pads its annotations with thousands) shrink to one, and the AMD
# listings lose their DWARF sections (`.section .debug_*`), which the parser does not read.
#
# `call_gfx950.s` is not regenerated here. It is the listing AMDGPU.jl 2.12.0 (Julia 1.13.4) produced
# on an MI350X for a KernelAbstractions kernel that builds a 16-element `Float64` tuple and passes
# it to a `@noinline` function, which reads one element at a run-time index (line 31 of the file
# the listing calls `/example/amd_probe.jl`); rewritten and stripped the same way.
using CUDA, AMDGPU
const CC = CUDA.CUDACore
const GPUC = CC.GPUCompiler
const HERE = @__DIR__

module CUDAKernels
using CUDA
include(joinpath(@__DIR__, "kernels_cuda.jl"))
end
module AMDKernels
using AMDGPU
include(joinpath(@__DIR__, "kernels_amdgpu.jl"))
end

function sanitize(text)
    text = replace(text, HERE => "/example", joinpath(first(DEPOT_PATH), "packages") => "/depot/packages",
        homedir() => "/home/user")
    return replace(text, r" {2,}" => " ")
end
function strip_dwarf(asm)
    out = IOBuffer()
    skipping = false
    for line in eachline(IOBuffer(asm))
        if occursin(r"^\s*\.section\s+\.debug_", line)
            skipping = true
        elseif occursin(r"^\s*\.(section|text|amdgpu_metadata)\b", line)
            skipping = false
        end
        skipping || println(out, line)
    end
    return String(take!(out))
end

function cuda_job(f, tt; maxregs = nothing, cap = v"8.9")
    target = GPUC.PTXCompilerTarget(; cap, ptx = v"7.8", debuginfo = true, maxregs)
    params = CC.CUDACompilerParams(; sm = CC.SMVersion(cap), ptx = v"7.8")
    config = GPUC.CompilerConfig(target, params; kernel = true, name = nothing, always_inline = true, debug_level = 1)
    return GPUC.CompilerJob(GPUC.methodinstance(typeof(f), Base.to_tuple_type(tt)), config)
end
function amd_job(f, tt; dev_isa, maxthreads = 256)
    wave64 = startswith(dev_isa, "gfx9")
    features = wave64 ? "-wavefrontsize32,+wavefrontsize64" : "+wavefrontsize32,-wavefrontsize64"
    target = GPUC.GCNCompilerTarget(; dev_isa, features, maxthreads)
    params = AMDGPU.Compiler.HIPCompilerParams(wave64, true, true, 0)
    config = GPUC.CompilerConfig(target, params; kernel = true, name = nothing, always_inline = true)
    return GPUC.CompilerJob(GPUC.methodinstance(typeof(f), Base.to_tuple_type(tt)), config)
end
llvm_ir(job) = GPUC.JuliaContext() do ctx
    string(first(GPUC.compile(:llvm, job)))
end

CD1{T} = CuDeviceArray{T, 1, 1}
for (name, f, tt, maxregs) in (("spill", CUDAKernels.k_spill, (CD1{Float64}, CD1{Float64}, Int32), 32),
                               ("private", CUDAKernels.k_private, (CD1{Float32}, CD1{Float32}, CD1{Int32}, Int32), nothing))
    job = cuda_job(f, tt; maxregs)
    cubin = tempname() * ".cubin"
    write(cubin, CC.compile(job).image)
    sass = read(`$(CC.CUDA_Compiler.nvdisasm()) --print-code --print-line-info-inline $cubin`, String)
    rm(cubin)
    write(joinpath(HERE, "$(name)_sm89.sass"), sanitize(sass))
    name == "private" && write(joinpath(HERE, "$(name)_sm89.ll"), sanitize(llvm_ir(job)))
end

AD1{T} = ROCDeviceArray{T, 1, AMDGPU.Device.AS.Global}
for (name, f, tt, maxthreads) in (("spill", AMDKernels.k_spill, (AD1{Float64}, AD1{Float64}, Int32), 1024),
                                  ("private", AMDKernels.k_private, (AD1{Float32}, AD1{Float32}, AD1{Int32}, Int32), 256)),
        dev_isa in ("gfx942", "gfx90a")
    name == "spill" && dev_isa == "gfx90a" && continue   # 90 kB; the buffer-scratch path is covered by private_gfx90a
    job = amd_job(f, tt; dev_isa, maxthreads)
    io = IOBuffer()
    pop!(AMDGPU.Compiler.DEVICE_LIBS, "oclc", nothing)   # the ISA-version library is cached under an ISA-agnostic key
    GPUC.code_native(io, job; raw = true, dump_module = true)
    write(joinpath(HERE, "$(name)_$(dev_isa).s"), sanitize(strip_dwarf(String(take!(io)))))
    name == "private" && dev_isa == "gfx942" && write(joinpath(HERE, "$(name)_$(dev_isa).ll"), sanitize(llvm_ir(job)))
end
