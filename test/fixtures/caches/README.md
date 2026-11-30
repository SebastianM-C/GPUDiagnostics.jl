# Cache view fixtures

A capture of `test/gpu/cache_probe.jl` on an H100 NVL (compute capability 9.0, code built for
`sm_90a`) with Nsight Compute 2026.1.0, CUDA.jl 6.5.1 and Julia 1.13.4: all seven of its kernels,
one launch each inside `hw_counter_window`, collected with `set = (:traffic, :caches)`,
`profile_from_start = false` and the defaults otherwise (kernel replay, `cache_control = :all`),
five replay passes per launch. Before the collection the device showed no utilization and at
most 100 MiB of memory in use in three samples a second apart, and no Nsight Compute process ran
on the host; after it, `nvidia-smi` listed no compute process on the device. Neither establishes
that nothing else used the device during the collection.

```julia
cmd = hw_counter_command(NsightCompute(), `julia --project=test/gpu test/gpu/cache_probe.jl`;
    set = (:traffic, :caches), dir, name = "caches", profile_from_start = false)
run(cmd)
run(hw_counter_source_command(dir; name = "caches", output = joinpath(dir, "caches_source.csv")))
```

| kernel | what it calibrates |
|---|---|
| `stream` | unit-stride load and store: no L1 hit, L2 receives exactly the requested sectors, DRAM reads the 4 MiB once |
| `table` | a 4 KiB table read by 2^21 threads: L1 serves 93.6 %; L2 reads 9,584 sectors fewer than L1 missed |
| `private` | a 64-element tuple read at a run-time index: local loads, 94.2 % L1 hits, local stores all on to L2 |
| `red` | an atomic add whose result is unused (`RED`): the global-atomic class, received by L2 one for one |
| `atom` | an atomic add whose old value is stored (`ATOMG`, `STG`) |
| `generic` | a load through a generic pointer (`LD`) in a device function that was not inlined: it went to global memory |
| `pair_store` | two warps write alternate words of the same 8 sectors, and no word is written twice: L2 receives 24,028 write sectors fewer than the 262,144 requested, and more than the 131,072 distinct ones |

`probe_source_sm90.csv` is the source page of the collection (the export of
`hw_counter_source_command`), verbatim.

`probe_raw_sm90.csv` is the raw page of the same collection (the CSV `hw_counter_command`
writes), cut to the identity columns, the duration, the replay pass count, the `:traffic`
preset's numeric metrics with the `sass__inst_executed_*` loads and stores the tool derives
from them, and the `:caches` preset's eight counters. The tool's log lines (which name the
process and its executable) were dropped, and process, context, stream and device identifiers
were replaced by fixed values. Launch IDs are the run's, 0 to 6 in the order above.

`stream_sm90.sass` and the six others are the package's own listings of the same kernels,
written by a second run of the probe with `GPUDIAGNOSTICS_CACHE_DUMP=<dir>` in a process of its
own. Paths are rewritten as in `../traffic/` (the probe's directory is `/example`, the depot's
`packages/` is `/depot/packages`) and runs of spaces shrink to one. Instruction addresses and
branch targets are the GPU virtual addresses of that run.

The kernel-level values the tests hold the view to:

| kernel | requested (sectors) | L1 hits | L2 from L1: read / write / atomic | DRAM read / written (bytes) |
|---|---|---|---|---|
| `stream` | 131,072 global load, 131,072 global store | 0 | 131,072 / 131,072 / 0 | 4,196,864 / 0 |
| `table` | 262,144 global load, 262,144 global store | 245,248 | 7,312 / 262,144 / 0 | 6,912 / 0 |
| `private` | 16,384 + 993,248 local load, 8,192 + 524,288 local store | 0 + 935,144 local | 74,487 / 532,480 / 0 | 543,488 / 655,616 |
| `red` | 131,072 global atomic | — | 0 / 0 / 131,072 | 4,197,120 / 0 |
| `atom` | 131,072 global atomic, 131,072 global store | — | 0 / 131,072 / 131,072 | 4,196,864 / 0 |
| `generic` | 131,072 global load, 131,072 global store | 0 | 131,072 / 131,072 / 0 | 4,197,120 / 0 |
| `pair_store` | 131,072 global load, 262,144 global store | 0 | 131,072 / 238,116 / 0 | 4,199,424 / 0 |

What the `pair_store` capture shows: the L2 received fewer write sectors from the L1TEX unit
than the two warps' store instructions requested, so the sectors of two requests were merged
somewhere before the L2 counted them. It does not show where (in L1TEX or on the way to L2), nor
when two requests are merged: 238,116 is neither the requested 262,144 nor the distinct 131,072.
The same kernel gave 232,120 on an H100 PCIe and 180,100 on an A100 PCIe (Nsight Compute
2026.3.1; those captures are not in the repository).

The capture has one launch of each kernel, no shared-memory access in the cache view's
classes, and kernel replay with cache control only: the tests build the two other cache states
and the multi-launch tie from it by editing copies.
