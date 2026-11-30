; ModuleID = 'start'
source_filename = "start"
target datalayout = "e-p6:32:32-i64:64-i128:128-i256:256-v16:16-v32:32-n16:32:64"
target triple = "nvptx64-nvidia-cuda"

%printf_args.0 = type { ptr }
%printf_args = type { ptr, i32, i32, i32, i32, i32, i32 }

@0 = private unnamed_addr constant [12 x i8] c"BoundsError\00", align 1
@1 = private unnamed_addr constant [27 x i8] c"Out-of-bounds array access\00", align 1
@exception = private unnamed_addr constant [10 x i8] c"exception\00", align 1
@2 = private unnamed_addr constant [4 x i8] c"%s\0A\00", align 1
@3 = private unnamed_addr constant [112 x i8] c"Stacktrace not available, launch the kernel with `@cuda debug_level=2` or run Julia with -g2 for more details.\0A\00", align 1
@4 = private unnamed_addr constant [94 x i8] c"ERROR: a %s was thrown during kernel execution on thread (%d, %d, %d) in block (%d, %d, %d).\0A\00", align 1
@5 = private unnamed_addr constant [2 x i8] c"\0A\00", align 1

; Function Attrs: cold noreturn nounwind memory(inaccessiblemem: write)
declare void @llvm.trap() #0

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.z() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.y() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.tid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ntid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.z() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.y() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.nvvm.read.ptx.sreg.ctaid.x() #1

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.start.p0(i64 immarg, ptr nocapture) #2

; Function Attrs: mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite)
declare void @llvm.lifetime.end.p0(i64 immarg, ptr nocapture) #2

declare i32 @vprintf(ptr, ptr) local_unnamed_addr

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.smax.i32(i32, i32) #3

; Function Attrs: noinline norecurse noreturn
define internal fastcc void @julia_throw_boundserror_2586({ ptr, i32 } %state) unnamed_addr #4 !dbg !70 {
top:
 %state.i.fca.0.extract = extractvalue { ptr, i32 } %state, 0, !dbg !74
 %0 = getelementptr i8, ptr %state.i.fca.0.extract, i64 32, !dbg !80
 store ptr @0, ptr %0, align 1, !dbg !87, !tbaa !90, !alias.scope !94, !noalias !97
 %1 = getelementptr i8, ptr %state.i.fca.0.extract, i64 40, !dbg !102
 store ptr @1, ptr %1, align 1, !dbg !105, !tbaa !90, !alias.scope !94, !noalias !97
 call fastcc void @gpu_report_exception({ ptr, i32 } %state, ptr nonnull @exception), !dbg !107
 call fastcc void @gpu_signal_exception({ ptr, i32 } %state), !dbg !107
 call void @llvm.trap(), !dbg !107
 unreachable, !dbg !107
}

; Function Attrs: norecurse
define ptx_kernel void @_Z9k_private13CuDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_({ ptr, i32 } %state, { ptr addrspace(1), i64, [1 x i64], i64 } %"out::CuDeviceArray", { ptr addrspace(1), i64, [1 x i64], i64 } %"x::CuDeviceArray", { ptr addrspace(1), i64, [1 x i64], i64 } %"idx::CuDeviceArray", i32 signext %"n::Int32") local_unnamed_addr #5 !dbg !108 {
conversion:
 %"out::CuDeviceArray.fca.0.extract" = extractvalue { ptr addrspace(1), i64, [1 x i64], i64 } %"out::CuDeviceArray", 0
 %"out::CuDeviceArray.fca.3.extract" = extractvalue { ptr addrspace(1), i64, [1 x i64], i64 } %"out::CuDeviceArray", 3
 %"x::CuDeviceArray.fca.0.extract" = extractvalue { ptr addrspace(1), i64, [1 x i64], i64 } %"x::CuDeviceArray", 0
 %"idx::CuDeviceArray.fca.0.extract" = extractvalue { ptr addrspace(1), i64, [1 x i64], i64 } %"idx::CuDeviceArray", 0
 %"new::Tuple" = alloca [16 x float], align 4
 %0 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !110, !range !120
 %1 = call i32 @llvm.nvvm.read.ptx.sreg.ntid.x(), !dbg !121, !range !127
 %2 = mul i32 %0, %1, !dbg !128
 %3 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !131, !range !137
 %4 = add nuw nsw i32 %3, 1, !dbg !138
 %5 = add i32 %4, %2, !dbg !140
 %6 = sext i32 %5 to i64, !dbg !141
 %.not = icmp slt i64 %"out::CuDeviceArray.fca.3.extract", %6, !dbg !157
 br i1 %.not, label %L391, label %L30, !dbg !156

L30: ; preds = %conversion
 %"x::CuDeviceArray.fca.3.extract" = extractvalue { ptr addrspace(1), i64, [1 x i64], i64 } %"x::CuDeviceArray", 3
 %7 = icmp slt i32 %5, 1, !dbg !159
 %8 = icmp slt i64 %"x::CuDeviceArray.fca.3.extract", %6, !dbg !173
 %.not23 = or i1 %7, %8, !dbg !163
 br i1 %.not23, label %L37, label %L39, !dbg !163

L37: ; preds = %L30
 call fastcc void @julia_throw_boundserror_2586({ ptr, i32 } %state), !dbg !175
 unreachable, !dbg !175

L39: ; preds = %L30
 %9 = add nsw i64 %6, -1, !dbg !177
 %10 = getelementptr inbounds float, ptr addrspace(1) %"x::CuDeviceArray.fca.0.extract", i64 %9, !dbg !190
 %11 = load float, ptr addrspace(1) %10, align 4, !dbg !190, !tbaa !194
 %12 = fmul float %11, 2.000000e+00, !dbg !197
 %13 = fmul float %11, 3.000000e+00, !dbg !197
 %14 = fmul float %11, 4.000000e+00, !dbg !197
 %15 = fmul float %11, 5.000000e+00, !dbg !197
 %16 = fmul float %11, 6.000000e+00, !dbg !197
 %17 = fmul float %11, 7.000000e+00, !dbg !197
 %18 = fmul float %11, 8.000000e+00, !dbg !197
 %19 = fmul float %11, 9.000000e+00, !dbg !197
 %20 = fmul float %11, 1.000000e+01, !dbg !197
 %21 = fmul float %11, 1.100000e+01, !dbg !197
 %22 = fmul float %11, 1.200000e+01, !dbg !197
 %23 = fmul float %11, 1.300000e+01, !dbg !197
 %24 = fmul float %11, 1.400000e+01, !dbg !197
 %25 = fmul float %11, 1.500000e+01, !dbg !197
 %26 = fmul float %11, 1.600000e+01, !dbg !197
 store float %11, ptr %"new::Tuple", align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %27 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 4, !dbg !167
 store float %12, ptr %27, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %28 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 8, !dbg !167
 store float %13, ptr %28, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %29 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 12, !dbg !167
 store float %14, ptr %29, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %30 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 16, !dbg !167
 store float %15, ptr %30, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %31 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 20, !dbg !167
 store float %16, ptr %31, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %32 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 24, !dbg !167
 store float %17, ptr %32, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %33 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 28, !dbg !167
 store float %18, ptr %33, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %34 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 32, !dbg !167
 store float %19, ptr %34, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %35 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 36, !dbg !167
 store float %20, ptr %35, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %36 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 40, !dbg !167
 store float %21, ptr %36, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %37 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 44, !dbg !167
 store float %22, ptr %37, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %38 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 48, !dbg !167
 store float %23, ptr %38, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %39 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 52, !dbg !167
 store float %24, ptr %39, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %40 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 56, !dbg !167
 store float %25, ptr %40, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %41 = getelementptr inbounds nuw i8, ptr %"new::Tuple", i64 60, !dbg !167
 store float %26, ptr %41, align 4, !dbg !167, !tbaa !202, !alias.scope !204, !noalias !205
 %value_phi = call i32 @llvm.smax.i32(i32 %"n::Int32", i32 0), !dbg !206
 %42 = icmp slt i32 %"n::Int32", 1, !dbg !214
 br i1 %42, label %L383, label %L333.preheader, !dbg !213

L333.preheader: ; preds = %L39
 %43 = getelementptr inbounds i32, ptr addrspace(1) %"idx::CuDeviceArray.fca.0.extract", i64 %9
 %44 = load i32, ptr addrspace(1) %43, align 4, !tbaa !194
 %xtraiter = and i32 %value_phi, 3, !dbg !223
 %45 = icmp slt i32 %"n::Int32", 4, !dbg !223
 br i1 %45, label %L383.loopexit.unr-lcssa, label %L333.preheader.new, !dbg !223

L333.preheader.new: ; preds = %L333.preheader
 %unroll_iter = and i32 %value_phi, 2147483644, !dbg !223
 %invariant.op = add i32 1, %44, !dbg !223
 %invariant.op5 = add i32 2, %44, !dbg !223
 %invariant.op7 = add i32 3, %44, !dbg !223
 br label %L333, !dbg !223

L333: ; preds = %L333, %L333.preheader.new
 %value_phi73 = phi i32 [ 1, %L333.preheader.new ], [ %63, %L333 ]
 %value_phi75 = phi float [ 0.000000e+00, %L333.preheader.new ], [ %62, %L333 ]
 %niter = phi i32 [ 0, %L333.preheader.new ], [ %niter.next.3, %L333 ]
 %46 = add i32 %44, %value_phi73, !dbg !224
 %47 = and i32 %46, 15, !dbg !226
 %48 = zext nneg i32 %47 to i64, !dbg !228
 %49 = getelementptr inbounds nuw float, ptr %"new::Tuple", i64 %48, !dbg !228
 %.unbox = load float, ptr %49, align 4, !dbg !231, !tbaa !202, !alias.scope !204, !noalias !205
 %50 = fadd float %value_phi75, %.unbox, !dbg !231
 %.reass = add i32 %value_phi73, %invariant.op
 %51 = and i32 %.reass, 15, !dbg !226
 %52 = zext nneg i32 %51 to i64, !dbg !228
 %53 = getelementptr inbounds nuw float, ptr %"new::Tuple", i64 %52, !dbg !228
 %.unbox.1 = load float, ptr %53, align 4, !dbg !231, !tbaa !202, !alias.scope !204, !noalias !205
 %54 = fadd float %50, %.unbox.1, !dbg !231
 %.reass6 = add i32 %value_phi73, %invariant.op5
 %55 = and i32 %.reass6, 15, !dbg !226
 %56 = zext nneg i32 %55 to i64, !dbg !228
 %57 = getelementptr inbounds nuw float, ptr %"new::Tuple", i64 %56, !dbg !228
 %.unbox.2 = load float, ptr %57, align 4, !dbg !231, !tbaa !202, !alias.scope !204, !noalias !205
 %58 = fadd float %54, %.unbox.2, !dbg !231
 %.reass8 = add i32 %value_phi73, %invariant.op7
 %59 = and i32 %.reass8, 15, !dbg !226
 %60 = zext nneg i32 %59 to i64, !dbg !228
 %61 = getelementptr inbounds nuw float, ptr %"new::Tuple", i64 %60, !dbg !228
 %.unbox.3 = load float, ptr %61, align 4, !dbg !231, !tbaa !202, !alias.scope !204, !noalias !205
 %62 = fadd float %58, %.unbox.3, !dbg !231
 %63 = add nuw i32 %value_phi73, 4, !dbg !233
 %niter.next.3 = add nuw i32 %niter, 4, !dbg !223
 %niter.ncmp.3 = icmp eq i32 %niter.next.3, %unroll_iter, !dbg !223
 br i1 %niter.ncmp.3, label %L383.loopexit.unr-lcssa, label %L333, !dbg !223

L383.loopexit.unr-lcssa: ; preds = %L333, %L333.preheader
 %.lcssa.ph = phi float [ poison, %L333.preheader ], [ %62, %L333 ]
 %value_phi73.unr = phi i32 [ 1, %L333.preheader ], [ %63, %L333 ]
 %value_phi75.unr = phi float [ 0.000000e+00, %L333.preheader ], [ %62, %L333 ]
 %lcmp.mod.not = icmp eq i32 %xtraiter, 0, !dbg !223
 br i1 %lcmp.mod.not, label %L383, label %L333.epil, !dbg !223

L333.epil: ; preds = %L383.loopexit.unr-lcssa, %L333.epil
 %value_phi73.epil = phi i32 [ %69, %L333.epil ], [ %value_phi73.unr, %L383.loopexit.unr-lcssa ]
 %value_phi75.epil = phi float [ %68, %L333.epil ], [ %value_phi75.unr, %L383.loopexit.unr-lcssa ]
 %epil.iter = phi i32 [ %epil.iter.next, %L333.epil ], [ 0, %L383.loopexit.unr-lcssa ]
 %64 = add i32 %44, %value_phi73.epil, !dbg !224
 %65 = and i32 %64, 15, !dbg !226
 %66 = zext nneg i32 %65 to i64, !dbg !228
 %67 = getelementptr inbounds nuw float, ptr %"new::Tuple", i64 %66, !dbg !228
 %.unbox.epil = load float, ptr %67, align 4, !dbg !231, !tbaa !202, !alias.scope !204, !noalias !205
 %68 = fadd float %value_phi75.epil, %.unbox.epil, !dbg !231
 %69 = add nuw i32 %value_phi73.epil, 1, !dbg !233
 %epil.iter.next = add i32 %epil.iter, 1, !dbg !223
 %epil.iter.cmp.not = icmp eq i32 %epil.iter.next, %xtraiter, !dbg !223
 br i1 %epil.iter.cmp.not, label %L383, label %L333.epil, !dbg !223, !llvm.loop !234

L383: ; preds = %L333.epil, %L383.loopexit.unr-lcssa, %L39
 %value_phi80 = phi float [ 0.000000e+00, %L39 ], [ %.lcssa.ph, %L383.loopexit.unr-lcssa ], [ %68, %L333.epil ]
 %70 = getelementptr inbounds float, ptr addrspace(1) %"out::CuDeviceArray.fca.0.extract", i64 %9, !dbg !236
 store float %value_phi80, ptr addrspace(1) %70, align 4, !dbg !236, !tbaa !194
 br label %L391, !dbg !236

L391: ; preds = %L383, %conversion
 ret void, !dbg !251
}

; Function Attrs: norecurse
define internal fastcc void @gpu_report_exception({ ptr, i32 } %state, ptr %"ex::Ptr") unnamed_addr #5 !dbg !252 {
top:
 %0 = alloca %printf_args.0, align 8
 %1 = alloca %printf_args, align 8
 %2 = alloca %printf_args, align 8
 %state.i.fca.0.extract = extractvalue { ptr, i32 } %state, 0, !dbg !253
 %3 = getelementptr i8, ptr %state.i.fca.0.extract, i64 4, !dbg !258
 %4 = call i1 @llvm.nvvm.isspacep.local(ptr %3), !dbg !265
 br i1 %4, label %local.i, label %other.i, !dbg !265

local.i: ; preds = %top
 %5 = load i32, ptr %3, align 4, !dbg !265
 %6 = icmp eq i32 %5, 0, !dbg !265
 %7 = select i1 %6, i32 1, i32 %5, !dbg !265
 store i32 %7, ptr %3, align 4, !dbg !265
 %8 = insertvalue { i32, i1 } poison, i32 %5, 0, !dbg !265
 %9 = insertvalue { i32, i1 } %8, i1 %6, 1, !dbg !265
 br label %gpucompiler.local_atomic.exit, !dbg !265

other.i: ; preds = %top
 %10 = cmpxchg ptr %3, i32 0, i32 1 syncscope("device") monotonic monotonic, align 4, !dbg !265, !noalias.addrspace !280
 br label %gpucompiler.local_atomic.exit, !dbg !265

gpucompiler.local_atomic.exit: ; preds = %local.i, %other.i
 %11 = phi { i32, i1 } [ %9, %local.i ], [ %10, %other.i ], !dbg !265
 %12 = extractvalue { i32, i1 } %11, 1, !dbg !281
 br i1 %12, label %L11, label %L42, !dbg !283

L11: ; preds = %gpucompiler.local_atomic.exit
 %13 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !284, !range !137
 %14 = add nuw nsw i32 %13, 1, !dbg !293
 %15 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !295, !range !137
 %16 = add nuw nsw i32 %15, 1, !dbg !299
 %17 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !300, !range !304
 %18 = add nuw nsw i32 %17, 1, !dbg !305
 %19 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !306, !range !120
 %20 = add nuw nsw i32 %19, 1, !dbg !312
 %21 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !313, !range !317
 %22 = add nuw nsw i32 %21, 1, !dbg !318
 %23 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !319, !range !317
 %24 = add nuw nsw i32 %23, 1, !dbg !323
 %25 = getelementptr i8, ptr %state.i.fca.0.extract, i64 8, !dbg !324
 store i32 %14, ptr %25, align 1, !dbg !327
 %26 = getelementptr i8, ptr %state.i.fca.0.extract, i64 12, !dbg !327
 store i32 %16, ptr %26, align 1, !dbg !327
 %27 = getelementptr i8, ptr %state.i.fca.0.extract, i64 16, !dbg !327
 store i32 %18, ptr %27, align 1, !dbg !327
 %28 = getelementptr i8, ptr %state.i.fca.0.extract, i64 20, !dbg !330
 store i32 %20, ptr %28, align 1, !dbg !332
 %29 = getelementptr i8, ptr %state.i.fca.0.extract, i64 24, !dbg !332
 store i32 %22, ptr %29, align 1, !dbg !332
 %30 = getelementptr i8, ptr %state.i.fca.0.extract, i64 28, !dbg !332
 store i32 %24, ptr %30, align 1, !dbg !332
 fence syncscope("device") seq_cst, !dbg !334
 %31 = call i1 @llvm.nvvm.isspacep.local(ptr %3), !dbg !345
 br i1 %31, label %local.i2, label %other.i1, !dbg !345

local.i2: ; preds = %L11
 store i32 2, ptr %3, align 4, !dbg !345
 br label %gpucompiler.local_atomic7.exit, !dbg !345

other.i1: ; preds = %L11
 store atomic i32 2, ptr %3 syncscope("device") monotonic, align 4, !dbg !345, !noalias.addrspace !280
 br label %gpucompiler.local_atomic7.exit, !dbg !345

gpucompiler.local_atomic7.exit: ; preds = %local.i2, %other.i1
 br label %L122, !dbg !264

L42: ; preds = %gpucompiler.local_atomic.exit
 %32 = extractvalue { i32, i1 } %11, 0, !dbg !265
 %.not = icmp eq i32 %32, 2, !dbg !353
 br i1 %.not, label %L44, label %L209, !dbg !354

L44: ; preds = %L42
 fence syncscope("device") seq_cst, !dbg !355
 %33 = getelementptr i8, ptr %state.i.fca.0.extract, i64 8, !dbg !361
 %.copyload = load i32, ptr %33, align 1, !dbg !364, !tbaa !90, !alias.scope !94, !noalias !97
 %34 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !367, !range !137
 %35 = add nuw nsw i32 %34, 1, !dbg !371
 %.not5 = icmp eq i32 %.copyload, %35, !dbg !372
 br i1 %.not5, label %L65, label %L209, !dbg !380

L65: ; preds = %L44
 %36 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !381, !range !304
 %37 = add nuw nsw i32 %36, 1, !dbg !384
 %38 = getelementptr i8, ptr %state.i.fca.0.extract, i64 16, !dbg !364
 %.copyload81 = load i32, ptr %38, align 1, !dbg !364, !tbaa !90, !alias.scope !94, !noalias !97
 %39 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !385, !range !137
 %40 = add nuw nsw i32 %39, 1, !dbg !388
 %41 = getelementptr i8, ptr %state.i.fca.0.extract, i64 12, !dbg !364
 %.copyload80 = load i32, ptr %41, align 1, !dbg !364, !tbaa !90, !alias.scope !94, !noalias !97
 %.not6 = icmp ne i32 %.copyload80, %40, !dbg !389
 %.not7 = icmp ne i32 %.copyload81, %37
 %spec.select = select i1 %.not6, i1 true, i1 %.not7, !dbg !392
 br i1 %spec.select, label %L209, label %L82, !dbg !363

L82: ; preds = %L65
 %42 = getelementptr i8, ptr %state.i.fca.0.extract, i64 20, !dbg !393
 %.copyload91 = load i32, ptr %42, align 1, !dbg !395, !tbaa !90, !alias.scope !94, !noalias !97
 %43 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !397, !range !120
 %44 = add nuw nsw i32 %43, 1, !dbg !401
 %.not8 = icmp eq i32 %.copyload91, %44, !dbg !372
 br i1 %.not8, label %L101, label %L209, !dbg !380

L101: ; preds = %L82
 %45 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !402, !range !317
 %46 = add nuw nsw i32 %45, 1, !dbg !405
 %47 = getelementptr i8, ptr %state.i.fca.0.extract, i64 28, !dbg !395
 %.copyload93 = load i32, ptr %47, align 1, !dbg !395, !tbaa !90, !alias.scope !94, !noalias !97
 %48 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !406, !range !317
 %49 = add nuw nsw i32 %48, 1, !dbg !409
 %50 = getelementptr i8, ptr %state.i.fca.0.extract, i64 24, !dbg !395
 %.copyload92 = load i32, ptr %50, align 1, !dbg !395, !tbaa !90, !alias.scope !94, !noalias !97
 %.not9 = icmp ne i32 %.copyload92, %49, !dbg !389
 %.not10 = icmp ne i32 %.copyload93, %46
 %spec.select12 = select i1 %.not9, i1 true, i1 %.not10, !dbg !392
 br i1 %spec.select12, label %L209, label %L122, !dbg !264

L122: ; preds = %L101, %gpucompiler.local_atomic7.exit
 %.pre-phi23 = phi i32 [ %24, %gpucompiler.local_atomic7.exit ], [ %46, %L101 ], !dbg !410
 %.pre-phi21 = phi i32 [ %22, %gpucompiler.local_atomic7.exit ], [ %49, %L101 ], !dbg !414
 %.pre-phi19 = phi i32 [ %20, %gpucompiler.local_atomic7.exit ], [ %.copyload91, %L101 ], !dbg !416
 %.pre-phi17 = phi i32 [ %18, %gpucompiler.local_atomic7.exit ], [ %37, %L101 ], !dbg !418
 %.pre-phi15 = phi i32 [ %16, %gpucompiler.local_atomic7.exit ], [ %40, %L101 ], !dbg !421
 %.pre-phi13 = phi i32 [ %14, %gpucompiler.local_atomic7.exit ], [ %.copyload, %L101 ], !dbg !423
 %51 = getelementptr i8, ptr %state.i.fca.0.extract, i64 32, !dbg !425
 %pointerref = load ptr, ptr %51, align 1, !dbg !428, !tbaa !90, !alias.scope !94, !noalias !97
 %.not11 = icmp eq ptr %pointerref, null, !dbg !430
 br i1 %.not11, label %L186.cont, label %L190.cont, !dbg !413

L186.cont: ; preds = %L122
 call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %2), !dbg !435
 store ptr %"ex::Ptr", ptr %2, align 8, !dbg !435
 %52 = getelementptr inbounds nuw i8, ptr %2, i64 8, !dbg !435
 store i32 %.pre-phi13, ptr %52, align 8, !dbg !435
 %53 = getelementptr inbounds nuw i8, ptr %2, i64 12, !dbg !435
 store i32 %.pre-phi15, ptr %53, align 4, !dbg !435
 %54 = getelementptr inbounds nuw i8, ptr %2, i64 16, !dbg !435
 store i32 %.pre-phi17, ptr %54, align 8, !dbg !435
 %55 = getelementptr inbounds nuw i8, ptr %2, i64 20, !dbg !435
 store i32 %.pre-phi19, ptr %55, align 4, !dbg !435
 %56 = getelementptr inbounds nuw i8, ptr %2, i64 24, !dbg !435
 store i32 %.pre-phi21, ptr %56, align 8, !dbg !435
 %57 = getelementptr inbounds nuw i8, ptr %2, i64 28, !dbg !435
 store i32 %.pre-phi23, ptr %57, align 4, !dbg !435
 %58 = call i32 @vprintf(ptr nonnull @4, ptr nonnull %2), !dbg !435
 call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %2), !dbg !435
 br label %L195, !dbg !413

L190.cont: ; preds = %L122
 call void @llvm.lifetime.start.p0(i64 32, ptr nonnull %1), !dbg !435
 store ptr %pointerref, ptr %1, align 8, !dbg !435
 %59 = getelementptr inbounds nuw i8, ptr %1, i64 8, !dbg !435
 store i32 %.pre-phi13, ptr %59, align 8, !dbg !435
 %60 = getelementptr inbounds nuw i8, ptr %1, i64 12, !dbg !435
 store i32 %.pre-phi15, ptr %60, align 4, !dbg !435
 %61 = getelementptr inbounds nuw i8, ptr %1, i64 16, !dbg !435
 store i32 %.pre-phi17, ptr %61, align 8, !dbg !435
 %62 = getelementptr inbounds nuw i8, ptr %1, i64 20, !dbg !435
 store i32 %.pre-phi19, ptr %62, align 4, !dbg !435
 %63 = getelementptr inbounds nuw i8, ptr %1, i64 24, !dbg !435
 store i32 %.pre-phi21, ptr %63, align 8, !dbg !435
 %64 = getelementptr inbounds nuw i8, ptr %1, i64 28, !dbg !435
 store i32 %.pre-phi23, ptr %64, align 4, !dbg !435
 %65 = call i32 @vprintf(ptr nonnull @4, ptr nonnull %1), !dbg !435
 call void @llvm.lifetime.end.p0(i64 32, ptr nonnull %1), !dbg !435
 br label %L195, !dbg !413

L195: ; preds = %L190.cont, %L186.cont
 %66 = getelementptr i8, ptr %state.i.fca.0.extract, i64 40, !dbg !440
 %pointerref67 = load ptr, ptr %66, align 1, !dbg !443, !tbaa !90, !alias.scope !94, !noalias !97
 %67 = icmp eq ptr %pointerref67, null, !dbg !445
 br i1 %67, label %L207, label %L202, !dbg !442

L202: ; preds = %L195
 call void @llvm.lifetime.start.p0(i64 8, ptr nonnull %0), !dbg !448
 store ptr %pointerref67, ptr %0, align 8, !dbg !448
 %68 = call i32 @vprintf(ptr nonnull @2, ptr nonnull %0), !dbg !448
 call void @llvm.lifetime.end.p0(i64 8, ptr nonnull %0), !dbg !448
 br label %L207, !dbg !448

L207: ; preds = %L202, %L195
 %69 = call i32 @vprintf(ptr nonnull @3, ptr null), !dbg !451
 br label %L209, !dbg !451

L209: ; preds = %L207, %L101, %L82, %L65, %L44, %L42
 ret void, !dbg !454
}

; Function Attrs: norecurse
define internal fastcc void @gpu_signal_exception({ ptr, i32 } %state) unnamed_addr #5 !dbg !455 {
top:
 %state.i.fca.0.extract = extractvalue { ptr, i32 } %state, 0, !dbg !456
 %0 = getelementptr i8, ptr %state.i.fca.0.extract, i64 4, !dbg !461
 %1 = call i1 @llvm.nvvm.isspacep.local(ptr %0), !dbg !468
 br i1 %1, label %local.i, label %other.i, !dbg !468

local.i: ; preds = %top
 %2 = load i32, ptr %0, align 4, !dbg !468
 %3 = icmp eq i32 %2, 0, !dbg !468
 %4 = select i1 %3, i32 1, i32 %2, !dbg !468
 store i32 %4, ptr %0, align 4, !dbg !468
 %5 = insertvalue { i32, i1 } poison, i32 %2, 0, !dbg !468
 %6 = insertvalue { i32, i1 } %5, i1 %3, 1, !dbg !468
 br label %gpucompiler.local_atomic8.exit, !dbg !468

other.i: ; preds = %top
 %7 = cmpxchg ptr %0, i32 0, i32 1 syncscope("device") monotonic monotonic, align 4, !dbg !468, !noalias.addrspace !280
 br label %gpucompiler.local_atomic8.exit, !dbg !468

gpucompiler.local_atomic8.exit: ; preds = %local.i, %other.i
 %8 = phi { i32, i1 } [ %6, %local.i ], [ %7, %other.i ], !dbg !468
 %9 = extractvalue { i32, i1 } %8, 1, !dbg !480
 br i1 %9, label %L11, label %L42, !dbg !482

L11: ; preds = %gpucompiler.local_atomic8.exit
 %10 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !483, !range !137
 %11 = add nuw nsw i32 %10, 1, !dbg !492
 %12 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !494, !range !137
 %13 = add nuw nsw i32 %12, 1, !dbg !498
 %14 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !499, !range !304
 %15 = add nuw nsw i32 %14, 1, !dbg !503
 %16 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !504, !range !120
 %17 = add nuw nsw i32 %16, 1, !dbg !510
 %18 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !511, !range !317
 %19 = add nuw nsw i32 %18, 1, !dbg !515
 %20 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !516, !range !317
 %21 = add nuw nsw i32 %20, 1, !dbg !520
 %22 = getelementptr i8, ptr %state.i.fca.0.extract, i64 8, !dbg !521
 store i32 %11, ptr %22, align 1, !dbg !524
 %23 = getelementptr i8, ptr %state.i.fca.0.extract, i64 12, !dbg !524
 store i32 %13, ptr %23, align 1, !dbg !524
 %24 = getelementptr i8, ptr %state.i.fca.0.extract, i64 16, !dbg !524
 store i32 %15, ptr %24, align 1, !dbg !524
 %25 = getelementptr i8, ptr %state.i.fca.0.extract, i64 20, !dbg !527
 store i32 %17, ptr %25, align 1, !dbg !529
 %26 = getelementptr i8, ptr %state.i.fca.0.extract, i64 24, !dbg !529
 store i32 %19, ptr %26, align 1, !dbg !529
 %27 = getelementptr i8, ptr %state.i.fca.0.extract, i64 28, !dbg !529
 store i32 %21, ptr %27, align 1, !dbg !529
 fence syncscope("device") seq_cst, !dbg !531
 %28 = call i1 @llvm.nvvm.isspacep.local(ptr %0), !dbg !541
 br i1 %28, label %local.i2, label %other.i1, !dbg !541

local.i2: ; preds = %L11
 store i32 2, ptr %0, align 4, !dbg !541
 br label %gpucompiler.local_atomic9.exit, !dbg !541

other.i1: ; preds = %L11
 store atomic i32 2, ptr %0 syncscope("device") monotonic, align 4, !dbg !541, !noalias.addrspace !280
 br label %gpucompiler.local_atomic9.exit, !dbg !541

gpucompiler.local_atomic9.exit: ; preds = %local.i2, %other.i1
 br label %L122, !dbg !467

L42: ; preds = %gpucompiler.local_atomic8.exit
 %29 = extractvalue { i32, i1 } %8, 0, !dbg !468
 %.not = icmp eq i32 %29, 2, !dbg !549
 br i1 %.not, label %L44, label %L128, !dbg !550

L44: ; preds = %L42
 fence syncscope("device") seq_cst, !dbg !551
 %30 = getelementptr i8, ptr %state.i.fca.0.extract, i64 8, !dbg !557
 %.copyload = load i32, ptr %30, align 1, !dbg !560, !tbaa !90, !alias.scope !94, !noalias !97
 %31 = call i32 @llvm.nvvm.read.ptx.sreg.tid.x(), !dbg !563, !range !137
 %32 = add nuw nsw i32 %31, 1, !dbg !567
 %.not4 = icmp eq i32 %.copyload, %32, !dbg !568
 br i1 %.not4, label %L65, label %L128, !dbg !575

L65: ; preds = %L44
 %33 = call i32 @llvm.nvvm.read.ptx.sreg.tid.z(), !dbg !576, !range !304
 %34 = add nuw nsw i32 %33, 1, !dbg !579
 %35 = getelementptr i8, ptr %state.i.fca.0.extract, i64 16, !dbg !560
 %.copyload31 = load i32, ptr %35, align 1, !dbg !560, !tbaa !90, !alias.scope !94, !noalias !97
 %36 = call i32 @llvm.nvvm.read.ptx.sreg.tid.y(), !dbg !580, !range !137
 %37 = add nuw nsw i32 %36, 1, !dbg !583
 %38 = getelementptr i8, ptr %state.i.fca.0.extract, i64 12, !dbg !560
 %.copyload30 = load i32, ptr %38, align 1, !dbg !560, !tbaa !90, !alias.scope !94, !noalias !97
 %.not5 = icmp ne i32 %.copyload30, %37, !dbg !584
 %.not6 = icmp ne i32 %.copyload31, %34
 %spec.select = select i1 %.not5, i1 true, i1 %.not6, !dbg !587
 br i1 %spec.select, label %L128, label %L82, !dbg !559

L82: ; preds = %L65
 %39 = getelementptr i8, ptr %state.i.fca.0.extract, i64 20, !dbg !588
 %.copyload40 = load i32, ptr %39, align 1, !dbg !590, !tbaa !90, !alias.scope !94, !noalias !97
 %40 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.x(), !dbg !592, !range !120
 %41 = add nuw nsw i32 %40, 1, !dbg !596
 %.not7 = icmp eq i32 %.copyload40, %41, !dbg !568
 br i1 %.not7, label %L101, label %L128, !dbg !575

L101: ; preds = %L82
 %42 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.z(), !dbg !597, !range !317
 %43 = add nuw nsw i32 %42, 1, !dbg !600
 %44 = getelementptr i8, ptr %state.i.fca.0.extract, i64 28, !dbg !590
 %.copyload42 = load i32, ptr %44, align 1, !dbg !590, !tbaa !90, !alias.scope !94, !noalias !97
 %45 = call i32 @llvm.nvvm.read.ptx.sreg.ctaid.y(), !dbg !601, !range !317
 %46 = add nuw nsw i32 %45, 1, !dbg !604
 %47 = getelementptr i8, ptr %state.i.fca.0.extract, i64 24, !dbg !590
 %.copyload41 = load i32, ptr %47, align 1, !dbg !590, !tbaa !90, !alias.scope !94, !noalias !97
 %.not8 = icmp ne i32 %.copyload41, %46, !dbg !584
 %.not9 = icmp ne i32 %.copyload42, %43
 %spec.select10 = select i1 %.not8, i1 true, i1 %.not9, !dbg !587
 br i1 %spec.select10, label %L128, label %L122, !dbg !467

L122: ; preds = %L101, %gpucompiler.local_atomic9.exit
 %48 = call i32 @vprintf(ptr nonnull @5, ptr null), !dbg !605
 %49 = call i1 @llvm.nvvm.isspacep.local(ptr %0), !dbg !610
 br i1 %49, label %local.i4, label %other.i3, !dbg !610

local.i4: ; preds = %L122
 store i32 3, ptr %0, align 4, !dbg !610
 br label %gpucompiler.local_atomic10.exit, !dbg !610

other.i3: ; preds = %L122
 store atomic i32 3, ptr %0 syncscope("device") monotonic, align 4, !dbg !610, !noalias.addrspace !280
 br label %gpucompiler.local_atomic10.exit, !dbg !610

gpucompiler.local_atomic10.exit: ; preds = %local.i4, %other.i3
 br label %L128, !dbg !610

L128: ; preds = %gpucompiler.local_atomic10.exit, %L101, %L82, %L65, %L44, %L42
 %50 = call i1 @llvm.nvvm.isspacep.local(ptr %state.i.fca.0.extract), !dbg !615
 br i1 %50, label %local.i6, label %other.i5, !dbg !615

local.i6: ; preds = %L128
 store i32 1, ptr %state.i.fca.0.extract, align 4, !dbg !615
 br label %gpucompiler.local_atomic11.exit, !dbg !615

other.i5: ; preds = %L128
 store atomic i32 1, ptr %state.i.fca.0.extract syncscope("device") monotonic, align 4, !dbg !615, !noalias.addrspace !280
 br label %gpucompiler.local_atomic11.exit, !dbg !615

gpucompiler.local_atomic11.exit: ; preds = %local.i6, %other.i5
 fence seq_cst, !dbg !620
 call void asm "exit;", ""() #6, !dbg !627
 ret void, !dbg !636
}

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i1 @llvm.nvvm.isspacep.local(ptr nocapture) #3

attributes #0 = { cold noreturn nounwind memory(inaccessiblemem: write) }
attributes #1 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #2 = { mustprogress nocallback nofree nosync nounwind willreturn memory(argmem: readwrite) }
attributes #3 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #4 = { noinline norecurse noreturn "frame-pointer"="all" }
attributes #5 = { norecurse "frame-pointer"="all" }
attributes #6 = { nounwind }

!llvm.module.flags = !{!0, !1, !2, !3, !4}
!llvm.dbg.cu = !{!5, !7, !8, !9, !10, !11, !12, !13, !14, !15, !16, !17, !18, !19, !20, !21, !22, !23, !24, !25, !26, !27, !28, !29, !30, !31, !32, !33, !34, !35, !36, !37, !38, !39, !40, !41, !42, !43, !44, !45, !46, !47, !48, !49, !50, !51, !52, !53, !54, !55, !56, !57, !58, !59, !60, !61, !62, !63, !64, !65}
!llvm.ident = !{!66, !66}
!nvvmir.version = !{!67, !67}
!nvvm-reflect-ftz = !{!68, !68}
!julia.kernel = !{!69}

!0 = !{i32 2, !"Dwarf Version", i32 2}
!1 = !{i32 2, !"Debug Info Version", i32 3}
!2 = !{i32 1, !"stack-protector-guard", !""}
!3 = !{i32 1, !"override-stack-alignment", i32 0}
!4 = !{i32 4, !"nvvm-reflect-ftz", i32 0}
!5 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!6 = !DIFile(filename: "julia", directory: ".")
!7 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!8 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!9 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!10 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!11 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!12 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!13 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!14 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!15 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!16 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!17 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!18 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!19 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!20 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!21 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!22 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!23 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!24 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!25 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!26 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!27 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!28 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!29 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!30 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!31 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!32 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!33 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!34 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!35 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!36 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!37 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!38 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!39 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!40 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!41 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!42 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!43 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!44 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!45 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!46 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!47 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!48 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!49 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!50 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!51 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!52 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!53 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!54 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!55 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!56 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!57 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!58 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!59 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!60 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!61 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!62 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!63 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!64 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!65 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !6, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!66 = !{!"clang version 3.8.0 (tags/RELEASE_380/final)"}
!67 = !{i32 2, i32 0}
!68 = !{i32 1}
!69 = !{ptr @_Z9k_private13CuDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_}
!70 = distinct !DISubprogram(name: "throw_boundserror", linkageName: "julia_throw_boundserror_2586", scope: null, file: !71, line: 49, type: !72, scopeLine: 49, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !7)
!71 = !DIFile(filename: "/depot/packages/CUDACore/gfTex/src/device/quirks.jl", directory: ".")
!72 = !DISubroutineType(types: !73)
!73 = !{}
!74 = !DILocation(line: 4294967295, scope: !75, inlinedAt: !77)
!75 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !76, file: !76, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !7)
!76 = !DIFile(filename: "none", directory: ".")
!77 = !DILocation(line: 0, scope: !78, inlinedAt: !79)
!78 = distinct !DISubprogram(name: "kernel_state;", linkageName: "kernel_state", scope: !76, file: !76, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !7)
!79 = !DILocation(line: 12, scope: !70)
!80 = !DILocation(line: 314, scope: !81, inlinedAt: !83)
!81 = distinct !DISubprogram(name: "+;", linkageName: "+", scope: !82, file: !82, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !7)
!82 = !DIFile(filename: "pointer.jl", directory: ".")
!83 = !DILocation(line: 94, scope: !84, inlinedAt: !86)
!84 = distinct !DISubprogram(name: "setproperty!;", linkageName: "setproperty!", scope: !85, file: !85, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !7)
!85 = !DIFile(filename: "/depot/packages/CUDACore/gfTex/src/device/runtime.jl", directory: ".")
!86 = !DILocation(line: 13, scope: !70)
!87 = !DILocation(line: 178, scope: !88, inlinedAt: !89)
!88 = distinct !DISubprogram(name: "unsafe_store!;", linkageName: "unsafe_store!", scope: !82, file: !82, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !7)
!89 = !DILocation(line: 178, scope: !88, inlinedAt: !83)
!90 = !{!91, !91, i64 0}
!91 = !{!"jtbaa_data", !92, i64 0}
!92 = !{!"jtbaa", !93, i64 0}
!93 = !{!"jtbaa"}
!94 = !{!95}
!95 = !{!"jnoalias_data", !96}
!96 = !{!"jnoalias"}
!97 = !{!98, !99, !100, !101}
!98 = !{!"jnoalias_gcframe", !96}
!99 = !{!"jnoalias_stack", !96}
!100 = !{!"jnoalias_typemd", !96}
!101 = !{!"jnoalias_const", !96}
!102 = !DILocation(line: 314, scope: !81, inlinedAt: !103)
!103 = !DILocation(line: 96, scope: !84, inlinedAt: !104)
!104 = !DILocation(line: 14, scope: !70)
!105 = !DILocation(line: 178, scope: !88, inlinedAt: !106)
!106 = !DILocation(line: 178, scope: !88, inlinedAt: !103)
!107 = !DILocation(line: 15, scope: !70)
!108 = distinct !DISubprogram(name: "k_private", linkageName: "julia_k_private_2543", scope: null, file: !109, line: 22, type: !72, scopeLine: 22, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!109 = !DIFile(filename: "/example/kernels_cuda.jl", directory: ".")
!110 = !DILocation(line: 8, scope: !111, inlinedAt: !113)
!111 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!112 = !DIFile(filename: "/depot/packages/CUDACore/gfTex/src/device/intrinsics/indexing.jl", directory: ".")
!113 = !DILocation(line: 8, scope: !114, inlinedAt: !115)
!114 = distinct !DISubprogram(name: "_index;", linkageName: "_index", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!115 = !DILocation(line: 54, scope: !116, inlinedAt: !117)
!116 = distinct !DISubprogram(name: "blockIdx_x;", linkageName: "blockIdx_x", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!117 = !DILocation(line: 106, scope: !118, inlinedAt: !119)
!118 = distinct !DISubprogram(name: "blockIdx;", linkageName: "blockIdx", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!119 = !DILocation(line: 23, scope: !108)
!120 = !{i32 0, i32 2147483647}
!121 = !DILocation(line: 8, scope: !111, inlinedAt: !122)
!122 = !DILocation(line: 8, scope: !114, inlinedAt: !123)
!123 = !DILocation(line: 49, scope: !124, inlinedAt: !125)
!124 = distinct !DISubprogram(name: "blockDim_x;", linkageName: "blockDim_x", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!125 = !DILocation(line: 98, scope: !126, inlinedAt: !119)
!126 = distinct !DISubprogram(name: "blockDim;", linkageName: "blockDim", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!127 = !{i32 1, i32 1025}
!128 = !DILocation(line: 88, scope: !129, inlinedAt: !119)
!129 = distinct !DISubprogram(name: "*;", linkageName: "*", scope: !130, file: !130, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!130 = !DIFile(filename: "int.jl", directory: ".")
!131 = !DILocation(line: 8, scope: !111, inlinedAt: !132)
!132 = !DILocation(line: 8, scope: !114, inlinedAt: !133)
!133 = !DILocation(line: 44, scope: !134, inlinedAt: !135)
!134 = distinct !DISubprogram(name: "threadIdx_x;", linkageName: "threadIdx_x", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!135 = !DILocation(line: 90, scope: !136, inlinedAt: !119)
!136 = distinct !DISubprogram(name: "threadIdx;", linkageName: "threadIdx", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!137 = !{i32 0, i32 1024}
!138 = !DILocation(line: 87, scope: !139, inlinedAt: !133)
!139 = distinct !DISubprogram(name: "+;", linkageName: "+", scope: !130, file: !130, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!140 = !DILocation(line: 87, scope: !139, inlinedAt: !119)
!141 = !DILocation(line: 929, scope: !142, inlinedAt: !144)
!142 = distinct !DISubprogram(name: "toInt64;", linkageName: "toInt64", scope: !143, file: !143, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!143 = !DIFile(filename: "boot.jl", directory: ".")
!144 = !DILocation(line: 1010, scope: !145, inlinedAt: !146)
!145 = distinct !DISubprogram(name: "Int64;", linkageName: "Int64", scope: !143, file: !143, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!146 = !DILocation(line: 7, scope: !147, inlinedAt: !149)
!147 = distinct !DISubprogram(name: "convert;", linkageName: "convert", scope: !148, file: !148, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!148 = !DIFile(filename: "number.jl", directory: ".")
!149 = !DILocation(line: 379, scope: !150, inlinedAt: !152)
!150 = distinct !DISubprogram(name: "_promote;", linkageName: "_promote", scope: !151, file: !151, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!151 = !DIFile(filename: "promotion.jl", directory: ".")
!152 = !DILocation(line: 404, scope: !153, inlinedAt: !154)
!153 = distinct !DISubprogram(name: "promote;", linkageName: "promote", scope: !151, file: !151, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!154 = !DILocation(line: 493, scope: !155, inlinedAt: !156)
!155 = distinct !DISubprogram(name: "<=;", linkageName: "<=", scope: !151, file: !151, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!156 = !DILocation(line: 24, scope: !108)
!157 = !DILocation(line: 565, scope: !158, inlinedAt: !154)
!158 = distinct !DISubprogram(name: "<=;", linkageName: "<=", scope: !130, file: !130, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!159 = !DILocation(line: 565, scope: !158, inlinedAt: !160)
!160 = !DILocation(line: 105, scope: !161, inlinedAt: !163)
!161 = distinct !DISubprogram(name: "in_bounds;", linkageName: "in_bounds", scope: !162, file: !162, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!162 = !DIFile(filename: "/depot/packages/CUDACore/gfTex/src/device/array.jl", directory: ".")
!163 = !DILocation(line: 199, scope: !164, inlinedAt: !165)
!164 = distinct !DISubprogram(name: "getindex;", linkageName: "getindex", scope: !162, file: !162, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!165 = !DILocation(line: 25, scope: !166, inlinedAt: !167)
!166 = distinct !DISubprogram(name: "#k_private##0;", linkageName: "#k_private##0", scope: !109, file: !109, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!167 = !DILocation(line: 68, scope: !168, inlinedAt: !170)
!168 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !169, file: !169, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!169 = !DIFile(filename: "ntuple.jl", directory: ".")
!170 = !DILocation(line: 65, scope: !171, inlinedAt: !172)
!171 = distinct !DISubprogram(name: "ntuple;", linkageName: "ntuple", scope: !169, file: !169, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!172 = !DILocation(line: 25, scope: !108)
!173 = !DILocation(line: 565, scope: !158, inlinedAt: !174)
!174 = !DILocation(line: 493, scope: !155, inlinedAt: !160)
!175 = !DILocation(line: 51, scope: !176, inlinedAt: !163)
!176 = distinct !DISubprogram(name: "throw_boundserror;", linkageName: "throw_boundserror", scope: !71, file: !71, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!177 = !DILocation(line: 86, scope: !178, inlinedAt: !179)
!178 = distinct !DISubprogram(name: "-;", linkageName: "-", scope: !130, file: !130, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!179 = !DILocation(line: 13, scope: !180, inlinedAt: !182)
!180 = distinct !DISubprogram(name: "pointerref;", linkageName: "pointerref", scope: !181, file: !181, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!181 = !DIFile(filename: "/depot/packages/LLVM/JAJT6/src/interop/pointer.jl", directory: ".")
!182 = !DILocation(line: 11, scope: !180, inlinedAt: !183)
!183 = !DILocation(line: 56, scope: !184, inlinedAt: !185)
!184 = distinct !DISubprogram(name: "unsafe_load;", linkageName: "unsafe_load", scope: !181, file: !181, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!185 = !DILocation(line: 118, scope: !186, inlinedAt: !187)
!186 = distinct !DISubprogram(name: "arrayref_bits;", linkageName: "arrayref_bits", scope: !162, file: !162, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!187 = !DILocation(line: 112, scope: !188, inlinedAt: !189)
!188 = distinct !DISubprogram(name: "arrayref;", linkageName: "arrayref", scope: !162, file: !162, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!189 = !DILocation(line: 200, scope: !164, inlinedAt: !165)
!190 = !DILocation(line: 16, scope: !191, inlinedAt: !192)
!191 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !181, file: !181, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!192 = !DILocation(line: 16, scope: !193, inlinedAt: !179)
!193 = distinct !DISubprogram(name: "_pointerref;", linkageName: "_pointerref", scope: !181, file: !181, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!194 = !{!195, !195, i64 0, i64 0}
!195 = !{!"custom_tbaa_addrspace(1)", !196, i64 0}
!196 = !{!"custom_tbaa"}
!197 = !DILocation(line: 494, scope: !198, inlinedAt: !200)
!198 = distinct !DISubprogram(name: "*;", linkageName: "*", scope: !199, file: !199, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!199 = !DIFile(filename: "float.jl", directory: ".")
!200 = !DILocation(line: 434, scope: !201, inlinedAt: !165)
!201 = distinct !DISubprogram(name: "*;", linkageName: "*", scope: !151, file: !151, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!202 = !{!203, !203, i64 0}
!203 = !{!"jtbaa_stack", !92, i64 0}
!204 = !{!99}
!205 = !{!98, !95, !100, !101}
!206 = !DILocation(line: 428, scope: !207, inlinedAt: !209)
!207 = distinct !DISubprogram(name: "unitrange_last;", linkageName: "unitrange_last", scope: !208, file: !208, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!208 = !DIFile(filename: "range.jl", directory: ".")
!209 = !DILocation(line: 417, scope: !210, inlinedAt: !211)
!210 = distinct !DISubprogram(name: "UnitRange;", linkageName: "UnitRange", scope: !208, file: !208, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!211 = !DILocation(line: 5, scope: !212, inlinedAt: !213)
!212 = distinct !DISubprogram(name: "Colon;", linkageName: "Colon", scope: !208, file: !208, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!213 = !DILocation(line: 27, scope: !108)
!214 = !DILocation(line: 83, scope: !215, inlinedAt: !216)
!215 = distinct !DISubprogram(name: "<;", linkageName: "<", scope: !130, file: !130, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!216 = !DILocation(line: 425, scope: !217, inlinedAt: !219)
!217 = distinct !DISubprogram(name: ">;", linkageName: ">", scope: !218, file: !218, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!218 = !DIFile(filename: "operators.jl", directory: ".")
!219 = !DILocation(line: 700, scope: !220, inlinedAt: !221)
!220 = distinct !DISubprogram(name: "isempty;", linkageName: "isempty", scope: !208, file: !208, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!221 = !DILocation(line: 924, scope: !222, inlinedAt: !213)
!222 = distinct !DISubprogram(name: "iterate;", linkageName: "iterate", scope: !208, file: !208, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!223 = !DILocation(line: 29, scope: !108)
!224 = !DILocation(line: 87, scope: !139, inlinedAt: !225)
!225 = !DILocation(line: 28, scope: !108)
!226 = !DILocation(line: 398, scope: !227, inlinedAt: !225)
!227 = distinct !DISubprogram(name: "&;", linkageName: "&", scope: !130, file: !130, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!228 = !DILocation(line: 34, scope: !229, inlinedAt: !225)
!229 = distinct !DISubprogram(name: "getindex;", linkageName: "getindex", scope: !230, file: !230, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!230 = !DIFile(filename: "tuple.jl", directory: ".")
!231 = !DILocation(line: 492, scope: !232, inlinedAt: !225)
!232 = distinct !DISubprogram(name: "+;", linkageName: "+", scope: !199, file: !199, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!233 = !DILocation(line: 928, scope: !222, inlinedAt: !223)
!234 = distinct !{!234, !235}
!235 = !{!"llvm.loop.unroll.disable"}
!236 = !DILocation(line: 37, scope: !191, inlinedAt: !237)
!237 = !DILocation(line: 37, scope: !238, inlinedAt: !239)
!238 = distinct !DISubprogram(name: "_pointerset;", linkageName: "_pointerset", scope: !181, file: !181, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!239 = !DILocation(line: 33, scope: !240, inlinedAt: !241)
!240 = distinct !DISubprogram(name: "pointerset;", linkageName: "pointerset", scope: !181, file: !181, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!241 = !DILocation(line: 31, scope: !240, inlinedAt: !242)
!242 = !DILocation(line: 61, scope: !243, inlinedAt: !244)
!243 = distinct !DISubprogram(name: "unsafe_store!;", linkageName: "unsafe_store!", scope: !181, file: !181, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!244 = !DILocation(line: 163, scope: !245, inlinedAt: !246)
!245 = distinct !DISubprogram(name: "arrayset_bits;", linkageName: "arrayset_bits", scope: !162, file: !162, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!246 = !DILocation(line: 156, scope: !247, inlinedAt: !248)
!247 = distinct !DISubprogram(name: "arrayset;", linkageName: "arrayset", scope: !162, file: !162, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!248 = !DILocation(line: 204, scope: !249, inlinedAt: !250)
!249 = distinct !DISubprogram(name: "setindex!;", linkageName: "setindex!", scope: !162, file: !162, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !5)
!250 = !DILocation(line: 30, scope: !108)
!251 = !DILocation(line: 32, scope: !108)
!252 = distinct !DISubprogram(name: "report_exception", linkageName: "julia_report_exception_1637", scope: null, file: !85, line: 141, type: !72, scopeLine: 141, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!253 = !DILocation(line: 4294967295, scope: !254, inlinedAt: !255)
!254 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !76, file: !76, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!255 = !DILocation(line: 0, scope: !256, inlinedAt: !257)
!256 = distinct !DISubprogram(name: "kernel_state;", linkageName: "kernel_state", scope: !76, file: !76, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!257 = !DILocation(line: 143, scope: !252)
!258 = !DILocation(line: 314, scope: !259, inlinedAt: !260)
!259 = distinct !DISubprogram(name: "+;", linkageName: "+", scope: !82, file: !82, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!260 = !DILocation(line: 67, scope: !261, inlinedAt: !262)
!261 = distinct !DISubprogram(name: "getproperty;", linkageName: "getproperty", scope: !85, file: !85, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!262 = !DILocation(line: 121, scope: !263, inlinedAt: !264)
!263 = distinct !DISubprogram(name: "lock_output!;", linkageName: "lock_output!", scope: !85, file: !85, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!264 = !DILocation(line: 144, scope: !252)
!265 = !DILocation(line: 264, scope: !266, inlinedAt: !268)
!266 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !267, file: !267, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!267 = !DIFile(filename: "/depot/packages/UnsafeAtomics/XknVV/src/generator.jl", directory: ".")
!268 = !DILocation(line: 264, scope: !269, inlinedAt: !270)
!269 = distinct !DISubprogram(name: "llvm_cmpxchg!;", linkageName: "llvm_cmpxchg!", scope: !267, file: !267, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!270 = !DILocation(line: 147, scope: !271, inlinedAt: !273)
!271 = distinct !DISubprogram(name: "#cas!#22;", linkageName: "#cas!#22", scope: !272, file: !272, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!272 = !DIFile(filename: "/depot/packages/UnsafeAtomics/XknVV/src/core.jl", directory: ".")
!273 = !DILocation(line: 147, scope: !274, inlinedAt: !275)
!274 = distinct !DISubprogram(name: "cas!;", linkageName: "cas!", scope: !272, file: !272, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!275 = !DILocation(line: 67, scope: !276, inlinedAt: !278)
!276 = distinct !DISubprogram(name: "atomic_cas!;", linkageName: "atomic_cas!", scope: !277, file: !277, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!277 = !DIFile(filename: "/depot/packages/CUDACore/gfTex/src/device/intrinsics/atomics.jl", directory: ".")
!278 = !DILocation(line: 63, scope: !276, inlinedAt: !279)
!279 = !DILocation(line: 122, scope: !263, inlinedAt: !264)
!280 = !{i32 5, i32 6}
!281 = !DILocation(line: 641, scope: !282, inlinedAt: !283)
!282 = distinct !DISubprogram(name: "==;", linkageName: "==", scope: !151, file: !151, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!283 = !DILocation(line: 123, scope: !263, inlinedAt: !264)
!284 = !DILocation(line: 8, scope: !285, inlinedAt: !286)
!285 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!286 = !DILocation(line: 8, scope: !287, inlinedAt: !288)
!287 = distinct !DISubprogram(name: "_index;", linkageName: "_index", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!288 = !DILocation(line: 44, scope: !289, inlinedAt: !290)
!289 = distinct !DISubprogram(name: "threadIdx_x;", linkageName: "threadIdx_x", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!290 = !DILocation(line: 90, scope: !291, inlinedAt: !292)
!291 = distinct !DISubprogram(name: "threadIdx;", linkageName: "threadIdx", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!292 = !DILocation(line: 126, scope: !263, inlinedAt: !264)
!293 = !DILocation(line: 87, scope: !294, inlinedAt: !288)
!294 = distinct !DISubprogram(name: "+;", linkageName: "+", scope: !130, file: !130, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!295 = !DILocation(line: 8, scope: !285, inlinedAt: !296)
!296 = !DILocation(line: 8, scope: !287, inlinedAt: !297)
!297 = !DILocation(line: 44, scope: !298, inlinedAt: !290)
!298 = distinct !DISubprogram(name: "threadIdx_y;", linkageName: "threadIdx_y", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!299 = !DILocation(line: 87, scope: !294, inlinedAt: !297)
!300 = !DILocation(line: 8, scope: !285, inlinedAt: !301)
!301 = !DILocation(line: 8, scope: !287, inlinedAt: !302)
!302 = !DILocation(line: 44, scope: !303, inlinedAt: !290)
!303 = distinct !DISubprogram(name: "threadIdx_z;", linkageName: "threadIdx_z", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!304 = !{i32 0, i32 64}
!305 = !DILocation(line: 87, scope: !294, inlinedAt: !302)
!306 = !DILocation(line: 8, scope: !285, inlinedAt: !307)
!307 = !DILocation(line: 8, scope: !287, inlinedAt: !308)
!308 = !DILocation(line: 54, scope: !309, inlinedAt: !310)
!309 = distinct !DISubprogram(name: "blockIdx_x;", linkageName: "blockIdx_x", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!310 = !DILocation(line: 106, scope: !311, inlinedAt: !292)
!311 = distinct !DISubprogram(name: "blockIdx;", linkageName: "blockIdx", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!312 = !DILocation(line: 87, scope: !294, inlinedAt: !308)
!313 = !DILocation(line: 8, scope: !285, inlinedAt: !314)
!314 = !DILocation(line: 8, scope: !287, inlinedAt: !315)
!315 = !DILocation(line: 54, scope: !316, inlinedAt: !310)
!316 = distinct !DISubprogram(name: "blockIdx_y;", linkageName: "blockIdx_y", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!317 = !{i32 0, i32 65535}
!318 = !DILocation(line: 87, scope: !294, inlinedAt: !315)
!319 = !DILocation(line: 8, scope: !285, inlinedAt: !320)
!320 = !DILocation(line: 8, scope: !287, inlinedAt: !321)
!321 = !DILocation(line: 54, scope: !322, inlinedAt: !310)
!322 = distinct !DISubprogram(name: "blockIdx_z;", linkageName: "blockIdx_z", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!323 = !DILocation(line: 87, scope: !294, inlinedAt: !321)
!324 = !DILocation(line: 314, scope: !259, inlinedAt: !325)
!325 = !DILocation(line: 90, scope: !326, inlinedAt: !292)
!326 = distinct !DISubprogram(name: "setproperty!;", linkageName: "setproperty!", scope: !85, file: !85, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!327 = !DILocation(line: 178, scope: !328, inlinedAt: !329)
!328 = distinct !DISubprogram(name: "unsafe_store!;", linkageName: "unsafe_store!", scope: !82, file: !82, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!329 = !DILocation(line: 178, scope: !328, inlinedAt: !325)
!330 = !DILocation(line: 314, scope: !259, inlinedAt: !331)
!331 = !DILocation(line: 92, scope: !326, inlinedAt: !292)
!332 = !DILocation(line: 178, scope: !328, inlinedAt: !333)
!333 = !DILocation(line: 178, scope: !328, inlinedAt: !331)
!334 = !DILocation(line: 245, scope: !266, inlinedAt: !335)
!335 = !DILocation(line: 245, scope: !336, inlinedAt: !337)
!336 = distinct !DISubprogram(name: "llvm_fence;", linkageName: "llvm_fence", scope: !267, file: !267, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!337 = !DILocation(line: 122, scope: !338, inlinedAt: !339)
!338 = distinct !DISubprogram(name: "fence_in;", linkageName: "fence_in", scope: !272, file: !272, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!339 = !DILocation(line: 117, scope: !340, inlinedAt: !341)
!340 = distinct !DISubprogram(name: "fence;", linkageName: "fence", scope: !272, file: !272, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!341 = !DILocation(line: 203, scope: !342, inlinedAt: !344)
!342 = distinct !DISubprogram(name: "threadfence;", linkageName: "threadfence", scope: !343, file: !343, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!343 = !DIFile(filename: "/depot/packages/CUDACore/gfTex/src/device/intrinsics/synchronization.jl", directory: ".")
!344 = !DILocation(line: 127, scope: !263, inlinedAt: !264)
!345 = !DILocation(line: 253, scope: !266, inlinedAt: !346)
!346 = !DILocation(line: 253, scope: !347, inlinedAt: !348)
!347 = distinct !DISubprogram(name: "llvm_store!;", linkageName: "llvm_store!", scope: !267, file: !267, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!348 = !DILocation(line: 136, scope: !349, inlinedAt: !350)
!349 = distinct !DISubprogram(name: "#store!#21;", linkageName: "#store!#21", scope: !272, file: !272, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!350 = !DILocation(line: 136, scope: !351, inlinedAt: !352)
!351 = distinct !DISubprogram(name: "store!;", linkageName: "store!", scope: !272, file: !272, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!352 = !DILocation(line: 128, scope: !263, inlinedAt: !264)
!353 = !DILocation(line: 641, scope: !282, inlinedAt: !354)
!354 = !DILocation(line: 130, scope: !263, inlinedAt: !264)
!355 = !DILocation(line: 245, scope: !266, inlinedAt: !356)
!356 = !DILocation(line: 245, scope: !336, inlinedAt: !357)
!357 = !DILocation(line: 122, scope: !338, inlinedAt: !358)
!358 = !DILocation(line: 117, scope: !340, inlinedAt: !359)
!359 = !DILocation(line: 203, scope: !342, inlinedAt: !360)
!360 = !DILocation(line: 132, scope: !263, inlinedAt: !264)
!361 = !DILocation(line: 314, scope: !259, inlinedAt: !362)
!362 = !DILocation(line: 69, scope: !261, inlinedAt: !363)
!363 = !DILocation(line: 133, scope: !263, inlinedAt: !264)
!364 = !DILocation(line: 151, scope: !365, inlinedAt: !366)
!365 = distinct !DISubprogram(name: "unsafe_load;", linkageName: "unsafe_load", scope: !82, file: !82, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!366 = !DILocation(line: 151, scope: !365, inlinedAt: !362)
!367 = !DILocation(line: 8, scope: !285, inlinedAt: !368)
!368 = !DILocation(line: 8, scope: !287, inlinedAt: !369)
!369 = !DILocation(line: 44, scope: !289, inlinedAt: !370)
!370 = !DILocation(line: 90, scope: !291, inlinedAt: !363)
!371 = !DILocation(line: 87, scope: !294, inlinedAt: !369)
!372 = !DILocation(line: 641, scope: !282, inlinedAt: !373)
!373 = !DILocation(line: 544, scope: !374, inlinedAt: !375)
!374 = distinct !DISubprogram(name: "_eq;", linkageName: "_eq", scope: !230, file: !230, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!375 = !DILocation(line: 540, scope: !376, inlinedAt: !377)
!376 = distinct !DISubprogram(name: "==;", linkageName: "==", scope: !230, file: !230, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!377 = !DILocation(line: 241, scope: !378, inlinedAt: !363)
!378 = distinct !DISubprogram(name: "==;", linkageName: "==", scope: !379, file: !379, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!379 = !DIFile(filename: "namedtuple.jl", directory: ".")
!380 = !DILocation(line: 545, scope: !374, inlinedAt: !375)
!381 = !DILocation(line: 8, scope: !285, inlinedAt: !382)
!382 = !DILocation(line: 8, scope: !287, inlinedAt: !383)
!383 = !DILocation(line: 44, scope: !303, inlinedAt: !370)
!384 = !DILocation(line: 87, scope: !294, inlinedAt: !383)
!385 = !DILocation(line: 8, scope: !285, inlinedAt: !386)
!386 = !DILocation(line: 8, scope: !287, inlinedAt: !387)
!387 = !DILocation(line: 44, scope: !298, inlinedAt: !370)
!388 = !DILocation(line: 87, scope: !294, inlinedAt: !387)
!389 = !DILocation(line: 641, scope: !282, inlinedAt: !390)
!390 = !DILocation(line: 544, scope: !374, inlinedAt: !391)
!391 = !DILocation(line: 550, scope: !374, inlinedAt: !375)
!392 = !DILocation(line: 545, scope: !374, inlinedAt: !391)
!393 = !DILocation(line: 314, scope: !259, inlinedAt: !394)
!394 = !DILocation(line: 71, scope: !261, inlinedAt: !363)
!395 = !DILocation(line: 151, scope: !365, inlinedAt: !396)
!396 = !DILocation(line: 151, scope: !365, inlinedAt: !394)
!397 = !DILocation(line: 8, scope: !285, inlinedAt: !398)
!398 = !DILocation(line: 8, scope: !287, inlinedAt: !399)
!399 = !DILocation(line: 54, scope: !309, inlinedAt: !400)
!400 = !DILocation(line: 106, scope: !311, inlinedAt: !363)
!401 = !DILocation(line: 87, scope: !294, inlinedAt: !399)
!402 = !DILocation(line: 8, scope: !285, inlinedAt: !403)
!403 = !DILocation(line: 8, scope: !287, inlinedAt: !404)
!404 = !DILocation(line: 54, scope: !322, inlinedAt: !400)
!405 = !DILocation(line: 87, scope: !294, inlinedAt: !404)
!406 = !DILocation(line: 8, scope: !285, inlinedAt: !407)
!407 = !DILocation(line: 8, scope: !287, inlinedAt: !408)
!408 = !DILocation(line: 54, scope: !316, inlinedAt: !400)
!409 = !DILocation(line: 87, scope: !294, inlinedAt: !408)
!410 = !DILocation(line: 87, scope: !294, inlinedAt: !411)
!411 = !DILocation(line: 54, scope: !322, inlinedAt: !412)
!412 = !DILocation(line: 106, scope: !311, inlinedAt: !413)
!413 = !DILocation(line: 149, scope: !252)
!414 = !DILocation(line: 87, scope: !294, inlinedAt: !415)
!415 = !DILocation(line: 54, scope: !316, inlinedAt: !412)
!416 = !DILocation(line: 87, scope: !294, inlinedAt: !417)
!417 = !DILocation(line: 54, scope: !309, inlinedAt: !412)
!418 = !DILocation(line: 87, scope: !294, inlinedAt: !419)
!419 = !DILocation(line: 44, scope: !303, inlinedAt: !420)
!420 = !DILocation(line: 90, scope: !291, inlinedAt: !413)
!421 = !DILocation(line: 87, scope: !294, inlinedAt: !422)
!422 = !DILocation(line: 44, scope: !298, inlinedAt: !420)
!423 = !DILocation(line: 87, scope: !294, inlinedAt: !424)
!424 = !DILocation(line: 44, scope: !289, inlinedAt: !420)
!425 = !DILocation(line: 314, scope: !259, inlinedAt: !426)
!426 = !DILocation(line: 73, scope: !261, inlinedAt: !427)
!427 = !DILocation(line: 146, scope: !252)
!428 = !DILocation(line: 151, scope: !365, inlinedAt: !429)
!429 = !DILocation(line: 151, scope: !365, inlinedAt: !426)
!430 = !DILocation(line: 641, scope: !282, inlinedAt: !431)
!431 = !DILocation(line: 310, scope: !432, inlinedAt: !433)
!432 = distinct !DISubprogram(name: "==;", linkageName: "==", scope: !82, file: !82, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!433 = !DILocation(line: 320, scope: !434, inlinedAt: !427)
!434 = distinct !DISubprogram(name: "!=;", linkageName: "!=", scope: !218, file: !218, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!435 = !DILocation(line: 38, scope: !436, inlinedAt: !438)
!436 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !437, file: !437, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!437 = !DIFile(filename: "/depot/packages/CUDACore/gfTex/src/device/intrinsics/output.jl", directory: ".")
!438 = !DILocation(line: 38, scope: !439, inlinedAt: !413)
!439 = distinct !DISubprogram(name: "_cuprintf;", linkageName: "_cuprintf", scope: !437, file: !437, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !21)
!440 = !DILocation(line: 314, scope: !259, inlinedAt: !441)
!441 = !DILocation(line: 75, scope: !261, inlinedAt: !442)
!442 = !DILocation(line: 151, scope: !252)
!443 = !DILocation(line: 151, scope: !365, inlinedAt: !444)
!444 = !DILocation(line: 151, scope: !365, inlinedAt: !441)
!445 = !DILocation(line: 641, scope: !282, inlinedAt: !446)
!446 = !DILocation(line: 310, scope: !432, inlinedAt: !447)
!447 = !DILocation(line: 320, scope: !434, inlinedAt: !442)
!448 = !DILocation(line: 38, scope: !436, inlinedAt: !449)
!449 = !DILocation(line: 38, scope: !439, inlinedAt: !450)
!450 = !DILocation(line: 152, scope: !252)
!451 = !DILocation(line: 38, scope: !436, inlinedAt: !452)
!452 = !DILocation(line: 38, scope: !439, inlinedAt: !453)
!453 = !DILocation(line: 154, scope: !252)
!454 = !DILocation(line: 156, scope: !252)
!455 = distinct !DISubprogram(name: "signal_exception", linkageName: "julia_signal_exception_1784", scope: null, file: !85, line: 187, type: !72, scopeLine: 187, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!456 = !DILocation(line: 4294967295, scope: !457, inlinedAt: !458)
!457 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !76, file: !76, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!458 = !DILocation(line: 0, scope: !459, inlinedAt: !460)
!459 = distinct !DISubprogram(name: "kernel_state;", linkageName: "kernel_state", scope: !76, file: !76, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!460 = !DILocation(line: 188, scope: !455)
!461 = !DILocation(line: 314, scope: !462, inlinedAt: !463)
!462 = distinct !DISubprogram(name: "+;", linkageName: "+", scope: !82, file: !82, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!463 = !DILocation(line: 67, scope: !464, inlinedAt: !465)
!464 = distinct !DISubprogram(name: "getproperty;", linkageName: "getproperty", scope: !85, file: !85, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!465 = !DILocation(line: 121, scope: !466, inlinedAt: !467)
!466 = distinct !DISubprogram(name: "lock_output!;", linkageName: "lock_output!", scope: !85, file: !85, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!467 = !DILocation(line: 191, scope: !455)
!468 = !DILocation(line: 264, scope: !469, inlinedAt: !470)
!469 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !267, file: !267, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!470 = !DILocation(line: 264, scope: !471, inlinedAt: !472)
!471 = distinct !DISubprogram(name: "llvm_cmpxchg!;", linkageName: "llvm_cmpxchg!", scope: !267, file: !267, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!472 = !DILocation(line: 147, scope: !473, inlinedAt: !474)
!473 = distinct !DISubprogram(name: "#cas!#22;", linkageName: "#cas!#22", scope: !272, file: !272, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!474 = !DILocation(line: 147, scope: !475, inlinedAt: !476)
!475 = distinct !DISubprogram(name: "cas!;", linkageName: "cas!", scope: !272, file: !272, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!476 = !DILocation(line: 67, scope: !477, inlinedAt: !478)
!477 = distinct !DISubprogram(name: "atomic_cas!;", linkageName: "atomic_cas!", scope: !277, file: !277, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!478 = !DILocation(line: 63, scope: !477, inlinedAt: !479)
!479 = !DILocation(line: 122, scope: !466, inlinedAt: !467)
!480 = !DILocation(line: 641, scope: !481, inlinedAt: !482)
!481 = distinct !DISubprogram(name: "==;", linkageName: "==", scope: !151, file: !151, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!482 = !DILocation(line: 123, scope: !466, inlinedAt: !467)
!483 = !DILocation(line: 8, scope: !484, inlinedAt: !485)
!484 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!485 = !DILocation(line: 8, scope: !486, inlinedAt: !487)
!486 = distinct !DISubprogram(name: "_index;", linkageName: "_index", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!487 = !DILocation(line: 44, scope: !488, inlinedAt: !489)
!488 = distinct !DISubprogram(name: "threadIdx_x;", linkageName: "threadIdx_x", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!489 = !DILocation(line: 90, scope: !490, inlinedAt: !491)
!490 = distinct !DISubprogram(name: "threadIdx;", linkageName: "threadIdx", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!491 = !DILocation(line: 126, scope: !466, inlinedAt: !467)
!492 = !DILocation(line: 87, scope: !493, inlinedAt: !487)
!493 = distinct !DISubprogram(name: "+;", linkageName: "+", scope: !130, file: !130, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!494 = !DILocation(line: 8, scope: !484, inlinedAt: !495)
!495 = !DILocation(line: 8, scope: !486, inlinedAt: !496)
!496 = !DILocation(line: 44, scope: !497, inlinedAt: !489)
!497 = distinct !DISubprogram(name: "threadIdx_y;", linkageName: "threadIdx_y", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!498 = !DILocation(line: 87, scope: !493, inlinedAt: !496)
!499 = !DILocation(line: 8, scope: !484, inlinedAt: !500)
!500 = !DILocation(line: 8, scope: !486, inlinedAt: !501)
!501 = !DILocation(line: 44, scope: !502, inlinedAt: !489)
!502 = distinct !DISubprogram(name: "threadIdx_z;", linkageName: "threadIdx_z", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!503 = !DILocation(line: 87, scope: !493, inlinedAt: !501)
!504 = !DILocation(line: 8, scope: !484, inlinedAt: !505)
!505 = !DILocation(line: 8, scope: !486, inlinedAt: !506)
!506 = !DILocation(line: 54, scope: !507, inlinedAt: !508)
!507 = distinct !DISubprogram(name: "blockIdx_x;", linkageName: "blockIdx_x", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!508 = !DILocation(line: 106, scope: !509, inlinedAt: !491)
!509 = distinct !DISubprogram(name: "blockIdx;", linkageName: "blockIdx", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!510 = !DILocation(line: 87, scope: !493, inlinedAt: !506)
!511 = !DILocation(line: 8, scope: !484, inlinedAt: !512)
!512 = !DILocation(line: 8, scope: !486, inlinedAt: !513)
!513 = !DILocation(line: 54, scope: !514, inlinedAt: !508)
!514 = distinct !DISubprogram(name: "blockIdx_y;", linkageName: "blockIdx_y", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!515 = !DILocation(line: 87, scope: !493, inlinedAt: !513)
!516 = !DILocation(line: 8, scope: !484, inlinedAt: !517)
!517 = !DILocation(line: 8, scope: !486, inlinedAt: !518)
!518 = !DILocation(line: 54, scope: !519, inlinedAt: !508)
!519 = distinct !DISubprogram(name: "blockIdx_z;", linkageName: "blockIdx_z", scope: !112, file: !112, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!520 = !DILocation(line: 87, scope: !493, inlinedAt: !518)
!521 = !DILocation(line: 314, scope: !462, inlinedAt: !522)
!522 = !DILocation(line: 90, scope: !523, inlinedAt: !491)
!523 = distinct !DISubprogram(name: "setproperty!;", linkageName: "setproperty!", scope: !85, file: !85, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!524 = !DILocation(line: 178, scope: !525, inlinedAt: !526)
!525 = distinct !DISubprogram(name: "unsafe_store!;", linkageName: "unsafe_store!", scope: !82, file: !82, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!526 = !DILocation(line: 178, scope: !525, inlinedAt: !522)
!527 = !DILocation(line: 314, scope: !462, inlinedAt: !528)
!528 = !DILocation(line: 92, scope: !523, inlinedAt: !491)
!529 = !DILocation(line: 178, scope: !525, inlinedAt: !530)
!530 = !DILocation(line: 178, scope: !525, inlinedAt: !528)
!531 = !DILocation(line: 245, scope: !469, inlinedAt: !532)
!532 = !DILocation(line: 245, scope: !533, inlinedAt: !534)
!533 = distinct !DISubprogram(name: "llvm_fence;", linkageName: "llvm_fence", scope: !267, file: !267, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!534 = !DILocation(line: 122, scope: !535, inlinedAt: !536)
!535 = distinct !DISubprogram(name: "fence_in;", linkageName: "fence_in", scope: !272, file: !272, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!536 = !DILocation(line: 117, scope: !537, inlinedAt: !538)
!537 = distinct !DISubprogram(name: "fence;", linkageName: "fence", scope: !272, file: !272, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!538 = !DILocation(line: 203, scope: !539, inlinedAt: !540)
!539 = distinct !DISubprogram(name: "threadfence;", linkageName: "threadfence", scope: !343, file: !343, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!540 = !DILocation(line: 127, scope: !466, inlinedAt: !467)
!541 = !DILocation(line: 253, scope: !469, inlinedAt: !542)
!542 = !DILocation(line: 253, scope: !543, inlinedAt: !544)
!543 = distinct !DISubprogram(name: "llvm_store!;", linkageName: "llvm_store!", scope: !267, file: !267, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!544 = !DILocation(line: 136, scope: !545, inlinedAt: !546)
!545 = distinct !DISubprogram(name: "#store!#21;", linkageName: "#store!#21", scope: !272, file: !272, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!546 = !DILocation(line: 136, scope: !547, inlinedAt: !548)
!547 = distinct !DISubprogram(name: "store!;", linkageName: "store!", scope: !272, file: !272, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!548 = !DILocation(line: 128, scope: !466, inlinedAt: !467)
!549 = !DILocation(line: 641, scope: !481, inlinedAt: !550)
!550 = !DILocation(line: 130, scope: !466, inlinedAt: !467)
!551 = !DILocation(line: 245, scope: !469, inlinedAt: !552)
!552 = !DILocation(line: 245, scope: !533, inlinedAt: !553)
!553 = !DILocation(line: 122, scope: !535, inlinedAt: !554)
!554 = !DILocation(line: 117, scope: !537, inlinedAt: !555)
!555 = !DILocation(line: 203, scope: !539, inlinedAt: !556)
!556 = !DILocation(line: 132, scope: !466, inlinedAt: !467)
!557 = !DILocation(line: 314, scope: !462, inlinedAt: !558)
!558 = !DILocation(line: 69, scope: !464, inlinedAt: !559)
!559 = !DILocation(line: 133, scope: !466, inlinedAt: !467)
!560 = !DILocation(line: 151, scope: !561, inlinedAt: !562)
!561 = distinct !DISubprogram(name: "unsafe_load;", linkageName: "unsafe_load", scope: !82, file: !82, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!562 = !DILocation(line: 151, scope: !561, inlinedAt: !558)
!563 = !DILocation(line: 8, scope: !484, inlinedAt: !564)
!564 = !DILocation(line: 8, scope: !486, inlinedAt: !565)
!565 = !DILocation(line: 44, scope: !488, inlinedAt: !566)
!566 = !DILocation(line: 90, scope: !490, inlinedAt: !559)
!567 = !DILocation(line: 87, scope: !493, inlinedAt: !565)
!568 = !DILocation(line: 641, scope: !481, inlinedAt: !569)
!569 = !DILocation(line: 544, scope: !570, inlinedAt: !571)
!570 = distinct !DISubprogram(name: "_eq;", linkageName: "_eq", scope: !230, file: !230, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!571 = !DILocation(line: 540, scope: !572, inlinedAt: !573)
!572 = distinct !DISubprogram(name: "==;", linkageName: "==", scope: !230, file: !230, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!573 = !DILocation(line: 241, scope: !574, inlinedAt: !559)
!574 = distinct !DISubprogram(name: "==;", linkageName: "==", scope: !379, file: !379, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!575 = !DILocation(line: 545, scope: !570, inlinedAt: !571)
!576 = !DILocation(line: 8, scope: !484, inlinedAt: !577)
!577 = !DILocation(line: 8, scope: !486, inlinedAt: !578)
!578 = !DILocation(line: 44, scope: !502, inlinedAt: !566)
!579 = !DILocation(line: 87, scope: !493, inlinedAt: !578)
!580 = !DILocation(line: 8, scope: !484, inlinedAt: !581)
!581 = !DILocation(line: 8, scope: !486, inlinedAt: !582)
!582 = !DILocation(line: 44, scope: !497, inlinedAt: !566)
!583 = !DILocation(line: 87, scope: !493, inlinedAt: !582)
!584 = !DILocation(line: 641, scope: !481, inlinedAt: !585)
!585 = !DILocation(line: 544, scope: !570, inlinedAt: !586)
!586 = !DILocation(line: 550, scope: !570, inlinedAt: !571)
!587 = !DILocation(line: 545, scope: !570, inlinedAt: !586)
!588 = !DILocation(line: 314, scope: !462, inlinedAt: !589)
!589 = !DILocation(line: 71, scope: !464, inlinedAt: !559)
!590 = !DILocation(line: 151, scope: !561, inlinedAt: !591)
!591 = !DILocation(line: 151, scope: !561, inlinedAt: !589)
!592 = !DILocation(line: 8, scope: !484, inlinedAt: !593)
!593 = !DILocation(line: 8, scope: !486, inlinedAt: !594)
!594 = !DILocation(line: 54, scope: !507, inlinedAt: !595)
!595 = !DILocation(line: 106, scope: !509, inlinedAt: !559)
!596 = !DILocation(line: 87, scope: !493, inlinedAt: !594)
!597 = !DILocation(line: 8, scope: !484, inlinedAt: !598)
!598 = !DILocation(line: 8, scope: !486, inlinedAt: !599)
!599 = !DILocation(line: 54, scope: !519, inlinedAt: !595)
!600 = !DILocation(line: 87, scope: !493, inlinedAt: !599)
!601 = !DILocation(line: 8, scope: !484, inlinedAt: !602)
!602 = !DILocation(line: 8, scope: !486, inlinedAt: !603)
!603 = !DILocation(line: 54, scope: !514, inlinedAt: !595)
!604 = !DILocation(line: 87, scope: !493, inlinedAt: !603)
!605 = !DILocation(line: 38, scope: !606, inlinedAt: !607)
!606 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !437, file: !437, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!607 = !DILocation(line: 38, scope: !608, inlinedAt: !609)
!608 = distinct !DISubprogram(name: "_cuprintf;", linkageName: "_cuprintf", scope: !437, file: !437, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!609 = !DILocation(line: 192, scope: !455)
!610 = !DILocation(line: 253, scope: !469, inlinedAt: !611)
!611 = !DILocation(line: 253, scope: !543, inlinedAt: !612)
!612 = !DILocation(line: 136, scope: !545, inlinedAt: !613)
!613 = !DILocation(line: 136, scope: !547, inlinedAt: !614)
!614 = !DILocation(line: 193, scope: !455)
!615 = !DILocation(line: 253, scope: !469, inlinedAt: !616)
!616 = !DILocation(line: 253, scope: !543, inlinedAt: !617)
!617 = !DILocation(line: 136, scope: !545, inlinedAt: !618)
!618 = !DILocation(line: 136, scope: !547, inlinedAt: !619)
!619 = !DILocation(line: 198, scope: !455)
!620 = !DILocation(line: 86, scope: !621, inlinedAt: !622)
!621 = distinct !DISubprogram(name: "system_fence;", linkageName: "system_fence", scope: !272, file: !272, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!622 = !DILocation(line: 119, scope: !535, inlinedAt: !623)
!623 = !DILocation(line: 117, scope: !537, inlinedAt: !624)
!624 = !DILocation(line: 214, scope: !625, inlinedAt: !626)
!625 = distinct !DISubprogram(name: "threadfence_system;", linkageName: "threadfence_system", scope: !343, file: !343, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!626 = !DILocation(line: 200, scope: !455)
!627 = !DILocation(line: 69, scope: !628, inlinedAt: !630)
!628 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !629, file: !629, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!629 = !DIFile(filename: "/depot/packages/LLVM/JAJT6/src/interop/asmcall.jl", directory: ".")
!630 = !DILocation(line: 69, scope: !631, inlinedAt: !632)
!631 = distinct !DISubprogram(name: "_asmcall;", linkageName: "_asmcall", scope: !629, file: !629, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!632 = !DILocation(line: 9, scope: !633, inlinedAt: !635)
!633 = distinct !DISubprogram(name: "exit;", linkageName: "exit", scope: !634, file: !634, type: !72, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !25)
!634 = !DIFile(filename: "/depot/packages/CUDACore/gfTex/src/device/intrinsics/misc.jl", directory: ".")
!635 = !DILocation(line: 203, scope: !455)
!636 = !DILocation(line: 205, scope: !455)
