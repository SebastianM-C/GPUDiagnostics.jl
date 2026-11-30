# Per-instruction counter fixtures

A capture of `test/gpu/traffic_probe.jl` on an H100 NVL (compute capability 9.0, code built for
`sm_90a`) with Nsight Compute 2026.1.0, CUDA.jl 6.5.1 and Julia 1.13.4, for three of its seven
kernels:

| kernel | what it calibrates |
|---|---|
| `gather` | a load through a random permutation: about 32 sectors per warp against 4 ideal; the index load and the store are coalesced |
| `call` | an aggregate passed to a device function that was not inlined: local stores in the kernel, a generic load in the callee |
| `spill` | 24 `Float64` values live across a loop under a 32-register cap: every local access is a tagged spill |

`probe_source_sm90.csv` is the source page of the collection (the export of
`hw_counter_source_command`), cut to the blocks of those three kernels and otherwise verbatim.
It was collected with the `:traffic` preset, `profile_from_start = false` and one launch of each
kernel inside `hw_counter_window` (five replay passes per launch):

```julia
cmd = hw_counter_command(NsightCompute(), `julia --project=test/gpu test/gpu/traffic_probe.jl`;
    set = :traffic, dir, name = "traffic", profile_from_start = false)
run(cmd)
run(hw_counter_source_command(dir; name = "traffic", output = joinpath(dir, "traffic_source.csv")))
```

`gather_sm90.sass`, `call_sm90.sass` and `spill_sm90.sass` are the package's own listings of the
same kernels, written by a second run of the probe with `GPUDIAGNOSTICS_TRAFFIC_DUMP=<dir>` in a
process of its own. Paths are rewritten as in `../memory/` (the probe's directory is `/example`,
the depot's `packages/` is `/depot/packages`) and runs of spaces shrink to one.

`probe_raw_sm90.csv` is the raw page of the same collection (the CSV `hw_counter_command` writes),
cut to those three kernels and to the identity columns, the duration, the replay pass count, the
`:traffic` preset's numeric metrics (the raw page has no column for the three label metrics `memory_type`, `memory_access_type` and `memory_access_size_type`) and the `sass__inst_executed_*` loads and stores the tool derives from them; process, context, stream and device identifiers were replaced by
fixed values. The tests hold the per-instruction sums against its kernel-level counters:

| kernel | `smsp__inst_executed.sum` | local loads / stores | global loads / stores | `sass__inst_executed_register_spilling` |
|---|---|---|---|---|
| `gather` | 819,200 | 0 / 0 | 65,536 / 32,768 | 0 |
| `call` | 161,792 | 2,048 / 32,768 | 4,096 / 2,048 | 0 |
| `spill` | 2,646,016 | 765,952 / 765,952 | 2,048 / 2,048 | 1,531,904 |

Local and global loads and stores are `smsp__sass_inst_executed_op_local_ld.sum` and its siblings.
None of the three kernels executes a predicated memory instruction, a shared-memory access or an
atomic: the capture says nothing about those. Instruction addresses and branch targets are the
GPU virtual addresses of that run.
