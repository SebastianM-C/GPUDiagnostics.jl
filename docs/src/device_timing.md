# Device API and kernel timing

## Device API

```julia
using GPUDiagnostics, CUDA          # or AMDGPU
backend = CUDABackend()

gpu_device_count(backend), gpu_name(backend), gpu_arch(backend)
gpu_sm_count(backend) * gpu_max_threads_per_sm(backend)   # resident-thread capacity
gpu_memory_info(backend), gpu_power(backend), gpu_utilization(backend)
thread_fill_occupancy(backend, n_threads)                 # static upper bound, see Caveats
```

Everything dispatches on the KernelAbstractions `Backend`. KernelAbstractions has no device
management of its own; `gpu_device!` is how a multi-device driver pins each shard's task to a GPU
(1-based across vendors).

When launches are queued asynchronously, a host clock around a launch measures enqueue latency.
An event recorded on the launch stream fires when the GPU reaches it in stream order, so a pair
around a launch brackets that kernel, plus any gap the device leaves between the start event and the
kernel and between the kernel and the end event. Recording the events does not stall the host;
reading the elapsed time waits for the end event.

```julia
timer = LaunchTimer()
lane = launch_lane(timer, backend)          # once per loop (device id)
for item in work
    e0 = launch_tick(timer, backend)
    my_kernel!(backend)(item; ndrange = n)  # asynchronous
    launch_tock!(timer, lane, backend, e0)
end
launch_times(timer)                          # Dict(device => [seconds per launch, …])
```

Pass `nothing` instead of a timer and the hooks are no-ops. The timer is safe to share across
per-device tasks (pushes are locked; events are per-stream).

## Per-kernel device time of code you do not instrument (CUDA)

`LaunchTimer` needs the launch loop to call it. For code that is not yours — a driver function whose
kernels are closures inside it, a library — record the launches instead and add them up per kernel:

```julia
kt = kernel_times(backend) do        # runs the block with launch recording, see "Recording the launches"
    my_driver!(state)
end
kt                                   # prints the table: share, total, launches, median, block sizes
kt.wall_s, kt.busy_s, kt.kernel_s    # the block: wall time, time any kernel ran, durations summed
kt.overlap_s, kt.outside_s           # kernel_s - busy_s; wall_s - busy_s (time in no kernel)
diagnostics_dict(kt; prefix = "launch_")

cks = compiled_kernels(backend; launches = true) do      # or from the entries, for kernel_resources too
    my_driver!(state)
end
kernel_times(cks)
```

`kernel_times(f, backend)` is the way to time code you do not own: it returns the block's table also
when `f` looked up no kernel (only vendor library kernels ran) or `pattern` keeps no entry, where
`compiled_kernels(…; launches = true)` returns no entry to reach the recording from.

Each launch's duration is CUPTI's: the end of the kernel's execution on the device minus its start
(`CUpti_ActivityKernel13.start` / `end` in the CUDA 13.4 runtime's `cupti_activity.h`; the `queued` and
`submitted` timestamps are not collected). Rows cover the recorded kernels and, marked as not entries,
the functions no entry holds (cuBLAS, cuRAND), grouped by the name in their records and the device. The
recording is process-wide: launches of other tasks while the block runs are in the table, and the
block's figures are the process's. `outside_s` is the wall time in no kernel: host work, gaps between
launches, copies (not recorded) and the final synchronization. The first `compiled_kernels` call of a
session compiles the lookup path the compile hook takes inside the block; in runs for this change on an
RTX 4080 SUPER (not asserted), that showed as about 40 ms of `outside_s` in a block of 20 launches, and
as 0.2 ms once `compiled_kernels(f, backend)` had run before. The hardware suite asserts the second case:
in a fresh process, the first recording of 20 launches of about 5 ms has less than 5 % of its busy time
outside any kernel. Read three things before quoting a row:

- **Shares can sum to more than 1** when kernels overlap: each kernel's share is its own total over the
  block's wall time. `overlap_s = kernel_s - busy_s`: k kernels running together for a time t add
  (k − 1) t, so three kernels that overlap for 5 ms add 10 ms. Kernels overlap on several streams of one
  device, where they share it, and on several devices, where they do not.
- **Under concurrency a kernel's duration includes the time it shared the device.** It is the kernel's
  start-to-end window, not what it would take alone. In runs for this change (a script outside the
  repository, medians, not asserted), a 4096-item kernel took 1.38 µs in a sequence of launches, and
  43.2 µs on one stream while a 0.8 ms compute kernel ran on another (RTX 4080 SUPER; `LaunchTimer` gave
  746 µs for the same launches there). On an A100 PCIe the same pair gave 2.66 and 51.7 µs, on an H100
  NVL 1.63 and 98.9 µs.
- **Durations are those of the run, at the clocks the device held.** In the same runs, on an A100 PCIe
  the same 1 M-thread FMA kernel recorded 1303.4 µs in a plain process whose SM clock read 765 MHz after
  each block, while Nsight Compute measured 708.0 µs in its own process (1303.4 / 708.0 = 1.84, the ratio
  of 1410 to 765 MHz); in another plain process on that card the SM clock stepped from 765 to 1215 to
  1410 MHz while NVML reported no clock event reason, and the kernel took 1303, 821 and 708 µs. A clock
  read after a block does not establish the clock during each launch. Record the clocks next to the
  times (`with_gpu_sampler`) before comparing runs.

### How the durations compare with `LaunchTimer` and Nsight Compute

What each instrument's interval can include:

- the record (`kernel_times`): the kernel's execution on the device, from its start to its end, as
  CUPTI's concurrent-kernel activity reports it, including time it shared the device with kernels of
  other streams;
- `LaunchTimer`: the time between two events on the launch stream, which the device records when it
  reaches them in stream order: the kernel, plus any gap between the start event and the kernel's start
  and between the kernel's end and the end event;
- Nsight Compute's `gpu__time_duration.sum`: the kernel replayed alone in the profiled process, at the
  clocks of that process (`hw_counter_command` leaves them unlocked by default, `clock_control = :none`),
  after the cache control it was asked for.

Measured for this change with scripts outside the repository (not asserted by the suite), with CUDA.jl
6.5.1, CUPTI 2026.3.1 (API 13.4.1) and Julia 1.13.4: medians over 200 launches of each kernel in
sequence, ranges over repetitions (the A100 rows leave out a repetition during which its clock changed).
The FMA loop is tuned to about 0.5 to 0.8 ms on each card, with its own iteration count, so its rows do
not compare across cards:

| card | kernel | `kernel_times` | `LaunchTimer`, recording on | `LaunchTimer`, recording off |
|---|---|---|---|---|
| RTX 4080 SUPER | 4096 items, `2x` | 1.38 µs | 3.23 µs | 2.91 µs |
| RTX 4080 SUPER | 2²⁴ items, triad | 312.45–312.79 µs | 314.2–314.6 µs | 314.1–314.4 µs |
| RTX 4080 SUPER | 1 M-thread FMA loop | 791–794 µs | 793–796 µs | 792–795 µs |
| A100 PCIe | 4096 items, `2x` | 2.66 µs | 6.37–6.40 µs | 5.70–5.73 µs |
| A100 PCIe | 2²⁴ items, triad | 146.94–146.96 µs | 150.75 µs | 149.79–149.86 µs |
| A100 PCIe | 1 M-thread FMA loop | 517.84 µs | 521.50–521.54 µs | 520.83 µs |
| H100 NVL | 4096 items, `2x` | 1.60–1.63 µs | 4.42–4.45 µs | 4.32–4.38 µs |
| H100 NVL | 2²⁴ items, triad | 81.20–81.28 µs | 83.97–84.06 µs | 78.78–78.85 µs |
| H100 NVL | 1 M-thread FMA loop | 797.3–799.9 µs | 800.1–802.6 µs | 799.6–802.3 µs |

For every kernel measured the median `LaunchTimer` reading is a few µs above the median record, as the
intervals above allow; medians do not say this holds for every launch. For a kernel of a few µs that gap
is most of the event reading, and the record is the closer figure for the kernel itself. Recording
changed the median `LaunchTimer` reading by less than 1 µs per launch, or less than the spread between
repetitions, for every kernel on the RTX 4080 SUPER and the A100, and for the 4096-item and FMA kernels on
the H100 NVL. On the H100 NVL it read the triad 5.2 µs (6.6 %) longer with recording on (84.0 against
78.8 µs), and the triad's record (81.2 µs) is longer than what `LaunchTimer` measured without recording.
The difference was not broken down: these runs do not separate the kernel's own time from the gaps in
the event window, and did not control the clocks or the cache state between them.

Against Nsight Compute's `gpu__time_duration.sum` (the same block of 50 launches of each kernel, after
3 s of warm-up, recorded in a plain process and collected by `hw_counter_command` in another, medians).
The two columns differ from the record in more than the instrument: another process, the profiler's
cache control, and possibly other clocks (not locked by either):

| card (Nsight Compute) | kernel | `kernel_times` | `cache_control = :none` | `cache_control = :all` |
|---|---|---|---|---|
| H100 NVL (2026.1.0) | 4096 items | 1.60–1.68 µs | 3.04 µs | 3.04 µs |
| H100 NVL (2026.1.0) | 2²⁴ items, triad | 81.10–81.34 µs | 78.99 µs | 73.92 µs |
| H100 NVL (2026.1.0) | 1 M-thread FMA loop | 879.6–883.5 µs | 887.2 µs | 888.2 µs |
| A100 PCIe (2026.3.1) | 4096 items | 4.48 µs | 2.85 µs | 2.88 µs |
| A100 PCIe (2026.3.1) | 2²⁴ items, triad | 174.5–174.8 µs | 147.1 µs | 136.9 µs |
| A100 PCIe (2026.3.1) | 1 M-thread FMA loop | 1303.4–1303.5 µs | 708.1 µs | 708.0 µs |

On the H100 NVL the plain process read 1785 MHz after each block and the FMA kernel's two figures are
within 1 %; Nsight Compute reads 1.4 µs more for the 4096-item kernel. On the A100 the plain
process read 765 MHz after each block and every kernel recorded longer than Nsight Compute measured at
its own clocks. Flushing the caches before each kernel (`cache_control = :all`, the default) made the
triad faster under Nsight Compute on both cards. A profiler's duration is a replay at the profiler's
clocks and cache state, not a timing of the run.

Not determined: how the records compare with Nsight Systems (not run). Not tried: kernels launched
through a CUDA graph, which the launch callback does not follow (see "Recording the launches").
