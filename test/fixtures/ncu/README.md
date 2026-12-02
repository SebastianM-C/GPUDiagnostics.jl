# NVIDIA counter fixtures

`fp64_ncu.csv` is a trimmed raw-page export from Nsight Compute 2025.4.1 on a
GPU with compute capability 12.0. Two launches of the `counter_probe!` kernel each run 4,096 threads
with 32 FP64 FMAs per thread. Each reports 131,072 predicated-on FMA thread
instructions, zero DADD/DMUL instructions, and three profiler replay passes.
Clock control was `none`; cache control and replay mode were ncu's defaults
(`all` and `kernel`). The durations are profiler measurements, not benchmarks.

Only selected metric columns and launch identity/geometry remain. Process,
context, and stream identifiers were replaced with fixed test values. Host,
process-name, path, and topology fields and tool log messages were removed.
The marketing name was replaced by a generic label. Numeric counters, units,
durations, and kernel name are unchanged.

`fp32_ncu.csv` is a trimmed raw-page export of the `:fp32` preset from Nsight Compute 2026.3.1 on a
GPU with compute capability 12.0 (`test/gpu/fp32_probe.jl`, `launch_skip = 2`, `launch_count = 4`
over both kernels, clock control `none`): one launch of `fp32_mix!` (per thread 64 FFMA, 66 FADD,
64 FMUL) and three of `fp32_pair!` (128 FFMA, 1 FADD, 1 FMUL), 65,536 threads each, three replay
passes. Only the identity and geometry columns, the device's maximum-frequency attribute, the
duration, the launch attributes, the pass count and the preset's metrics remain. Process,
context, stream and device identifiers were replaced with fixed test values on every data row,
and the marketing name by a generic label; host, process-name and topology fields and
the tool's log lines were removed. Values, units and kernel names are unchanged.

`multikernel_ncu.csv` is a trimmed raw-page export of an Nsight Compute 2025.4.1
collection on a GPU with compute capability 12.0 (the `--set detailed --section
WarpStateStats --section SchedulerStats` collection of issue #53), `--profile-from-start
off` around one 3D particle resort and one full sort of the public ParticleMesh.jl project
(96³ cells, Float32). It keeps the 21 launches of four
kernels (`resort_rank_kernel`, `gather_all_kernel`, five specializations of
`scan_tile_kernel`, `tail_key_kernel`) and only the identity and geometry columns, the
duration, the launch attributes and replay pass count (25), the speed-of-light and
occupancy metrics, and the 17 warp stall ratios. The process identifier was replaced by a
fixed value; host and process names, device attributes and topology were removed. Values,
units and kernel names are unchanged.
