# A fresh process for cuda_launches.jl: failures injected into the recorder by redefining its no-op
# `_fault_point` (and, for "flush", its `_free!`) in this process only, then what must hold. One
# scenario per process: "steps" (failures that leave the process usable), "flush" (a stop that fails
# before its flush) or "free" (a free that throws); the last two close recording for the process.
# Prints key=value lines. NVIDIA only.
using KernelAbstractions, CUDA, GPUDiagnostics
backend = CUDABackend()

@kernel function probe_scale!(out, @Const(x))
    I = @index(Global, Linear)
    @inbounds out[I] = 2.0f0 * x[I]
end

x = CUDA.rand(Float32, 10^6); out = similar(x)
const ran = Ref(0)
step!() = (ran[] += 1; probe_scale!(backend)(out, x; ndrange = length(x)); KernelAbstractions.synchronize(backend))
step!()
const ext = Base.get_extension(GPUDiagnostics, :GPUDiagnosticsCUDAExt)
inject(point::Symbol) = Core.eval(ext, :(_fault_point(p::Symbol) = p === $(QuoteNode(point)) ? error("injected at " * String(p)) : nothing))
restore() = Core.eval(ext, :(_fault_point(::Symbol) = nothing))
state() = "busy=$(ext._BUSY[]) locked=$(islocked(CUDA.CUPTI.activity_lock)) active=$((@atomic ext._ACTIVE.r) !== nothing)"
record(f) = Base.invokelatest(() -> only(compiled_kernels(f, backend; launches = true)).recording)
show_rec(r) = "$(r.status):$(r.reason)"
Base.invokelatest(() -> compiled_kernels(step!, backend; launches = true))   # compiled before any injection

scenario = only(ARGS)
if scenario == "steps"
    for point in (:guard, :lock, :start)
        inject(point); ran[] = 0
        r = record(step!)
        println("$point.reason=", r.reason, "\n$point.ran=", ran[], "\n$point.state=", state())
        restore()
        println("$point.next=", record(step!).status)
    end
    inject(:contexts)
    caught = try
        Base.invokelatest(() -> compiled_kernels(() -> (step!(); error("f's exception")), backend; launches = true))
        "nothing"
    catch err
        err isa ErrorException ? err.msg : string(typeof(err))
    end
    println("contexts_throw.caught=", caught, "\ncontexts_throw.state=", state())
    cap = Base.invokelatest(() -> GPUDiagnostics.backend_record_launches(() -> (step!(); :v), backend))
    println("contexts_return.reason=", cap.reason, "\ncontexts_return.value=", cap.value === :v ? "kept" : "lost")
    restore()
    println("contexts_throw.next=", record(step!).status)
    inject(:finish)
    println("finish.reason=", record(step!).reason)
    restore()
    println("finish.next=", record(step!).status)
    # kernel_times(f, backend) when the recording steps aside: a table, not an exception
    inject(:guard); ran[] = 0
    t = Base.invokelatest(() -> kernel_times(step!, backend))
    println("kernel_times.status=", t.status, ":", t.reason, "\nkernel_times.rows=", length(t.rows), "\nkernel_times.ran=", ran[])
    restore()
elseif scenario == "flush"
    const FREED = Ref(0)
    Core.eval(ext, :(_free!(r::_Recording) = (Main.FREED[] += 1; nothing)))
    inject(:flush); ran[] = 0
    r1 = record(step!)
    println("first=", show_rec(r1), "\nfreed=", FREED[], "\nstate=", state())
    restore()
    r2 = record(step!)
    println("second=", show_rec(r2), "\nsecond.detail=", r2.detail, "\nran=", ran[])
elseif scenario == "free"
    inject(:free); ran[] = 0
    r1 = record(step!)
    println("first=", show_rec(r1), "\nstate=", state())
    restore()
    r2 = record(step!)
    println("second=", show_rec(r2), "\nsecond.detail=", r2.detail, "\nran=", ran[])
end
