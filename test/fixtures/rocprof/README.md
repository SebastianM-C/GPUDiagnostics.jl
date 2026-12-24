# rocprofv3 fixtures

Real collections, trimmed to a few dispatches; nothing here needs a GPU to parse.

## `sq1_*`, `sq2_*`, `c2a_*` — gfx942 (MI300X VF), rocprofv3 1.1.0 / ROCm 7.2.4

The production field kernel of the first consumer (an AcceleratedKernels `foreachindex`, so
`gpu__forindices_global_(…)`) plus its FMA-chain peak probe: `sq2` is the instruction-issue set
with agent info and kernel trace, `sq1` the wave-residency set without agent info (device values
must come from `device_overrides`), `c2a` the L1-pipe set. The normalisation tests
(`GRBM_GUI_ACTIVE / 8` dies, quad-cycle SQ counters, `*_sum / (cycles × 304)`) are built on them.

## `w7900_*` — gfx1100 (Radeon Pro W7900), rocprofv3 1.1 / ROCm 7.2.4, `STABLE_STD`

One KernelAbstractions FP64 FMA-chain kernel, 262144 work-items × 100000 dependent FMAs
(8192 wave32 waves, ~148 ms per dispatch at the pinned 959 MHz shader clock); dispatch 2 is a
JIT launch with 8 FMAs per work-item. Collected inside a ROCm container with device-qualified
counters (`GRBM_GUI_ACTIVE:device=0 …`) because the host's integrated GPU is enumerated too.
The agent info is trimmed to the W7900's row, with the PCI location, DRM minor, GPU / hive ids and
firmware versions zeroed; the architectural columns the parser reads are untouched.
Validates the RDNA entries of the SQ layout table: `sq_cycle_unit = 1` keeps resident waves
(1346) below the 96 × 32 hardware maximum, `sq_instances = 48` WGPs puts `SQ_BUSY_CYCLES` at
0.89 of the dispatch, and `SQ_INSTS_VALU × 32 / slots` is 1.0001 per FMA. `SQ_WAVES` reads
116097 instead of 8192 on the last dispatch — a counter glitch observed in three of five W7900
collections, always on one dispatch.

## `mi350x_*` — gfx950 (MI350X, two-socket EPYC host), rocprofv3 1.4.1 / ROCm 10.1.0

`test/gpu/counter_probe.jl` under the rocprofv3 shipped in AMDGPU.jl 2.12's ROCm artifact, with
`--pmc SQ_WAVES`: three 4096-work-item dispatches of 64 waves. The agent info lists both CPU
sockets first, so the GPU's `Node_Id` (4) differs from its `Logical_Node_Id` (2), and the
collection's `Agent_Id` (`Agent 2`) is the logical one. CPU names, PCI location, DRM minor,
device / GPU / hive ids, capability and firmware fields are zeroed; process ids are replaced.

## `fp32_*`, `fp32pk_*` — gfx942 (MI300X VF), rocprofv3 1.4.1 / AMDGPU.jl 2.12's ROCm artifact

Float32 FMA counts. `fp32` is the `:fp32` preset (`GRBM_GUI_ACTIVE`, `SQ_INSTS_VALU_FMA/ADD/MUL/TRANS_F32`)
on a KernelAbstractions kernel with 32 dependent `fma` per work-item, 4096 work-items (64 waves), three
dispatches: `SQ_INSTS_VALU_FMA_F32` is 2048 per dispatch, so × 64 / 4096 = 32 per slot, exactly. `fp32pk`
is two independent chains of 32 FMAs per work-item (`pk_two!`), which compiled to one `v_pk_fma_f32` per
iteration: the counter again reads 2048 (32 per slot for 64 FMAs of work) — a packed instruction counts
once. Its collection has `SQ_INSTS_VALU` and no `TRANS_F32`; the blit kernel the runtime launched first
was removed. Agent info: both CPU sockets and both GPUs of the VM; CPU names, PCI location, DRM minor,
device / GPU / hive ids, capability and firmware fields are zeroed; process and thread ids are replaced.

## `dramr_*`, `dramw_*` — gfx942 (MI300X VF), rocprofv3 1.4.1 / AMDGPU.jl 2.12's ROCm artifact

Two collections of one known-answer workload over 2^26 Float32 (256 MiB per array), trimmed to three kernels
of two launches each: `a_stream` (`out[i] = x[i]`: 256 MiB read, 256 MiB written), `a_fill` (written only)
and `a_gather` (random reads over the array). `dramw` has `TCC_EA0_WRREQ_sum`, `_WRREQ_64B_sum`,
`_WRREQ_DRAM_sum` and `TCC_WRITEBACK_sum`: the `:dram_write` preset's two counters plus two, in one pass;
every write is a 64-byte one, so `dram_write_bytes` is 2^28 for the stream and the fill. `dramr` has
`TCC_EA0_RDREQ_sum`, `_RDREQ_32B_sum`, `_RDREQ_DRAM_sum` and `TCC_MISS_sum`, without the `TCC_BUBBLE_sum`
of `:dram_read`: read bytes are not derived from it, and the test adds a `TCC_BUBBLE_sum` row equal to
`TCC_EA0_RDREQ_sum` (what a stream of 128-byte reads gives) to check the formula, which is labelled as
synthetic there. `RDREQ × 128` is 256.0 MiB for the stream (0.03 % and 0.008 % over on its two launches).
No `GRBM_GUI_ACTIVE`. Agent info as for `fp32_*` (the same VM); process and thread ids replaced.

## `dramb_*` — gfx942 (MI300X VF), rocprofv3 of AMDGPU.jl 2.13.1's ROCm artifact

The `:dram_read` preset itself, `TCC_BUBBLE_sum` included, in one pass: the first two of three launches of
`d_stream` (`out[i] = x[i]`, 256 MiB read), `d_fill` (reads nothing) and `d_reread` (an 8 MiB table read 32
times), each over 2^26 Float32. `dram_read_bytes` is 256.0, 0.01 and 33 to 34 MiB: the last is four times the
table, because the counters see what each die's L2 requests, not what HBM delivers. Every read is a 128-byte one
except 160 to 623 64-byte requests per launch. The agent info equals `dramr`'s once the ids are zeroed, so it is the
same file; process and thread ids replaced.
