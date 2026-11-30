```@meta
CurrentModule = GPUDiagnostics
```

# Porting a backend

An extension declares its features with `GPUDiagnostics.supports(::MyBackend, ::Val{:feature}) = true`
and implements the hooks behind them. `:devices` / `:device_props` / `:telemetry` are the `gpu_*`
generics of the device API plus `gpu_sampler_sources` (and a `sampler_source(::Val{kind}, …)` for a new
source kind); `:events` is `gpu_event` / `gpu_elapsed`; `:kernel_inventory` is `backend_record_kernels`
(with `backend_wrap_kernel` if the kernel record is shaped differently); `:resources` / `:occupancy` are
`backend_kernel_attributes` / `backend_kernel_occupancy` (+ optional `backend_kernel_isa_info`,
`backend_suggested_block_size` and `backend_predicted_block_size`, without which a dynamic kernel's
report falls back to recorded launches or an assumed size);
`:launch_records` is `backend_record_launches` and `backend_kernel_function` (plain data: the
package joins the records and checks them); `:native_mix` is `backend_kernel_machine_code`; `:ir_mix` is `backend_kernel_ir_counts`, the one hook
every GPU backend should have (a GPUCompiler job over LLVM IR). The `backend_*` names are public API,
documented in their docstrings, not exported.

## The hooks

```@docs
backend_record_kernels
backend_wrap_kernel
backend_record_launches
backend_kernel_function
backend_kernel_attributes
backend_kernel_occupancy
backend_kernel_isa_info
backend_suggested_block_size
backend_predicted_block_size
backend_kernel_machine_code
backend_kernel_ir_counts
backend_versions
backend_counter_collector
backend_counter_window_start
backend_counter_window_stop
```

`:hw_counters` implements `backend_counter_collector` and returns the external collector:
`NsightCompute()` for CUDA or `RocprofV3()` for AMDGPU. Command construction and discovery
dispatch on that collector; the extension does not need to duplicate profiler options.
Tool discovery is separate from the backend capability and from profiling permission.
`:counter_window` implements `backend_counter_window_start` / `backend_counter_window_stop`,
the collector's profiling range (`cuProfilerStart` / `cuProfilerStop` on CUDA). Both wait for all of
the device's work, and the second closes the range even when that wait throws.

The telemetry hooks `gpu_sampler_sources` and `sampler_source` are documented in the [API reference](api.md).

## What Metal (or any backend without FP64, a public ISA or telemetry) declares

`:devices`, `:events`, `:kernel_inventory`, `:ir_mix`, `:peak_flops` (Float32 only, so not
`:fp64`), a partial `:resources` (no register count, `occupancy = missing`). Everything else stays
undeclared and the conformance suite checks that it fails cleanly. A backend that supplies only
the IR mix gets a coarser but honest instruction picture — backend FMA contraction is invisible
at IR level, which the caveats page explains.
