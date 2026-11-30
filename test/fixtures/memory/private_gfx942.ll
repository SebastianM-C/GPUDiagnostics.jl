; ModuleID = 'start'
source_filename = "start"
target datalayout = "e-p:64:64-p1:64:64-p2:32:32-p3:32:32-p4:64:64-p5:32:32-p6:32:32-p7:160:256:256:32-p8:128:128-p9:192:256:256:32-i64:64-v16:16-v24:32-v32:32-v48:64-v96:128-v192:256-v256:256-v512:512-v1024:1024-v2048:2048-n32:64-S32-A5-G1-i128:128-ni:10:11:12:13"
target triple = "amdgcn-amd-amdhsa"

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.amdgcn.workitem.id.x() #0

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef align 4 ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr() #0

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.amdgcn.workgroup.id.z() #0

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.amdgcn.workgroup.id.y() #0

; Function Attrs: mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare noundef i32 @llvm.amdgcn.workgroup.id.x() #0

; Function Attrs: cold convergent nocallback nofree noreturn nounwind
declare void @llvm.amdgcn.endpgm() #1

; Function Attrs: nocallback nofree nosync nounwind speculatable willreturn memory(none)
declare i32 @llvm.smax.i32(i32, i32) #2

; Function Attrs: norecurse
define amdgpu_kernel void @_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_([5 x ptr] %state, ptr addrspace(4) nocapture noundef nonnull readonly byref({ [1 x i64], ptr addrspace(1), i64, i64 }) align 8 dereferenceable(32) %"out::ROCDeviceArray", ptr addrspace(4) nocapture noundef nonnull readonly byref({ [1 x i64], ptr addrspace(1), i64, i64 }) align 8 dereferenceable(32) %"x::ROCDeviceArray", ptr addrspace(4) nocapture noundef nonnull readonly byref({ [1 x i64], ptr addrspace(1), i64, i64 }) align 8 dereferenceable(32) %"idx::ROCDeviceArray", i32 signext %"n::Int32") local_unnamed_addr #3 !dbg !76 {
conversion:
 %"new::Tuple389" = alloca [64 x float], align 4, addrspace(5)
 %0 = call i32 @llvm.amdgcn.workgroup.id.x(), !dbg !80, !range !90
 %1 = call ptr addrspace(4) @llvm.amdgcn.implicitarg.ptr(), !dbg !91
 %2 = getelementptr inbounds nuw i8, ptr addrspace(4) %1, i64 12, !dbg !91
 %3 = load i16, ptr addrspace(4) %2, align 4, !dbg !91, !range !98, !invariant.load !79
 %4 = zext nneg i16 %3 to i32, !dbg !91
 %5 = mul i32 %0, %4, !dbg !99
 %6 = call i32 @llvm.amdgcn.workitem.id.x(), !dbg !102, !range !108
 %7 = add nuw nsw i32 %6, 1, !dbg !109
 %8 = add i32 %7, %5, !dbg !112
 %"out::ROCDeviceArray.len_ptr" = getelementptr inbounds nuw i8, ptr addrspace(4) %"out::ROCDeviceArray", i64 16, !dbg !113
 %"out::ROCDeviceArray.len_ptr.unbox" = load i64, ptr addrspace(4) %"out::ROCDeviceArray.len_ptr", align 8, !dbg !120, !tbaa !126, !alias.scope !130, !noalias !133
 %9 = icmp slt i64 %"out::ROCDeviceArray.len_ptr.unbox", 0, !dbg !120
 %10 = zext i32 %8 to i64, !dbg !138
 %11 = icmp ult i64 %"out::ROCDeviceArray.len_ptr.unbox", %10, !dbg !153
 %.not2 = or i1 %9, %11, !dbg !119
 br i1 %.not2, label %L1788, label %L33, !dbg !119

L33: ; preds = %conversion
 %12 = icmp eq i32 %8, 0, !dbg !154
 %"x::ROCDeviceArray.unbox" = load i64, ptr addrspace(4) %"x::ROCDeviceArray", align 8, !dbg !173, !tbaa !126, !alias.scope !130, !noalias !133
 %13 = icmp slt i64 %"x::ROCDeviceArray.unbox", 0, !dbg !173
 %14 = icmp ult i64 %"x::ROCDeviceArray.unbox", %10, !dbg !176
 %.not6 = or i1 %13, %14, !dbg !178
 %.not4 = or i1 %12, %.not6, !dbg !162
 br i1 %.not4, label %L55, label %L48, !dbg !162

L48: ; preds = %L33
 %"x::ROCDeviceArray.ptr_ptr" = getelementptr inbounds nuw i8, ptr addrspace(4) %"x::ROCDeviceArray", i64 8, !dbg !181
 %15 = add nsw i64 %10, -1, !dbg !189
 %"x::ROCDeviceArray.ptr_ptr.unbox" = load ptr addrspace(1), ptr addrspace(4) %"x::ROCDeviceArray.ptr_ptr", align 8, !dbg !197, !tbaa !126, !alias.scope !130, !noalias !133
 %16 = getelementptr inbounds float, ptr addrspace(1) %"x::ROCDeviceArray.ptr_ptr.unbox", i64 %15, !dbg !197
 %17 = load float, ptr addrspace(1) %16, align 4, !dbg !197, !tbaa !201
 %18 = fmul float %17, 6.400000e+01, !dbg !204
 store float %17, ptr addrspace(5) %"new::Tuple389", align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %19 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 4, !dbg !167
 %20 = insertelement <2 x float> poison, float %17, i64 0, !dbg !204
 %21 = shufflevector <2 x float> %20, <2 x float> poison, <2 x i32> zeroinitializer, !dbg !204
 %22 = fmul <2 x float> %21, <float 2.000000e+00, float 3.000000e+00>, !dbg !204
 store <2 x float> %22, ptr addrspace(5) %19, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %23 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 12, !dbg !167
 %24 = fmul <2 x float> %21, <float 4.000000e+00, float 5.000000e+00>, !dbg !204
 store <2 x float> %24, ptr addrspace(5) %23, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %25 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 20, !dbg !167
 %26 = fmul <2 x float> %21, <float 6.000000e+00, float 7.000000e+00>, !dbg !204
 store <2 x float> %26, ptr addrspace(5) %25, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %27 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 28, !dbg !167
 %28 = fmul <2 x float> %21, <float 8.000000e+00, float 9.000000e+00>, !dbg !204
 store <2 x float> %28, ptr addrspace(5) %27, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %29 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 36, !dbg !167
 %30 = fmul <2 x float> %21, <float 1.000000e+01, float 1.100000e+01>, !dbg !204
 store <2 x float> %30, ptr addrspace(5) %29, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %31 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 44, !dbg !167
 %32 = fmul <2 x float> %21, <float 1.200000e+01, float 1.300000e+01>, !dbg !204
 store <2 x float> %32, ptr addrspace(5) %31, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %33 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 52, !dbg !167
 %34 = fmul <2 x float> %21, <float 1.400000e+01, float 1.500000e+01>, !dbg !204
 store <2 x float> %34, ptr addrspace(5) %33, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %35 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 60, !dbg !167
 %36 = fmul <2 x float> %21, <float 1.600000e+01, float 1.700000e+01>, !dbg !204
 store <2 x float> %36, ptr addrspace(5) %35, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %37 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 68, !dbg !167
 %38 = fmul <2 x float> %21, <float 1.800000e+01, float 1.900000e+01>, !dbg !204
 store <2 x float> %38, ptr addrspace(5) %37, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %39 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 76, !dbg !167
 %40 = fmul <2 x float> %21, <float 2.000000e+01, float 2.100000e+01>, !dbg !204
 store <2 x float> %40, ptr addrspace(5) %39, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %41 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 84, !dbg !167
 %42 = fmul <2 x float> %21, <float 2.200000e+01, float 2.300000e+01>, !dbg !204
 store <2 x float> %42, ptr addrspace(5) %41, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %43 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 92, !dbg !167
 %44 = fmul <2 x float> %21, <float 2.400000e+01, float 2.500000e+01>, !dbg !204
 store <2 x float> %44, ptr addrspace(5) %43, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %45 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 100, !dbg !167
 %46 = fmul <2 x float> %21, <float 2.600000e+01, float 2.700000e+01>, !dbg !204
 store <2 x float> %46, ptr addrspace(5) %45, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %47 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 108, !dbg !167
 %48 = fmul <2 x float> %21, <float 2.800000e+01, float 2.900000e+01>, !dbg !204
 store <2 x float> %48, ptr addrspace(5) %47, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %49 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 116, !dbg !167
 %50 = fmul <2 x float> %21, <float 3.000000e+01, float 3.100000e+01>, !dbg !204
 store <2 x float> %50, ptr addrspace(5) %49, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %51 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 124, !dbg !167
 %52 = fmul <2 x float> %21, <float 3.200000e+01, float 3.300000e+01>, !dbg !204
 store <2 x float> %52, ptr addrspace(5) %51, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %53 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 132, !dbg !167
 %54 = fmul <2 x float> %21, <float 3.400000e+01, float 3.500000e+01>, !dbg !204
 store <2 x float> %54, ptr addrspace(5) %53, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %55 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 140, !dbg !167
 %56 = fmul <2 x float> %21, <float 3.600000e+01, float 3.700000e+01>, !dbg !204
 store <2 x float> %56, ptr addrspace(5) %55, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %57 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 148, !dbg !167
 %58 = fmul <2 x float> %21, <float 3.800000e+01, float 3.900000e+01>, !dbg !204
 store <2 x float> %58, ptr addrspace(5) %57, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %59 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 156, !dbg !167
 %60 = fmul <2 x float> %21, <float 4.000000e+01, float 4.100000e+01>, !dbg !204
 store <2 x float> %60, ptr addrspace(5) %59, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %61 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 164, !dbg !167
 %62 = fmul <2 x float> %21, <float 4.200000e+01, float 4.300000e+01>, !dbg !204
 store <2 x float> %62, ptr addrspace(5) %61, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %63 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 172, !dbg !167
 %64 = fmul <2 x float> %21, <float 4.400000e+01, float 4.500000e+01>, !dbg !204
 store <2 x float> %64, ptr addrspace(5) %63, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %65 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 180, !dbg !167
 %66 = fmul <2 x float> %21, <float 4.600000e+01, float 4.700000e+01>, !dbg !204
 store <2 x float> %66, ptr addrspace(5) %65, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %67 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 188, !dbg !167
 %68 = fmul <2 x float> %21, <float 4.800000e+01, float 4.900000e+01>, !dbg !204
 store <2 x float> %68, ptr addrspace(5) %67, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %69 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 196, !dbg !167
 %70 = fmul <2 x float> %21, <float 5.000000e+01, float 5.100000e+01>, !dbg !204
 store <2 x float> %70, ptr addrspace(5) %69, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %71 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 204, !dbg !167
 %72 = fmul <2 x float> %21, <float 5.200000e+01, float 5.300000e+01>, !dbg !204
 store <2 x float> %72, ptr addrspace(5) %71, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %73 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 212, !dbg !167
 %74 = fmul <2 x float> %21, <float 5.400000e+01, float 5.500000e+01>, !dbg !204
 store <2 x float> %74, ptr addrspace(5) %73, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %75 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 220, !dbg !167
 %76 = fmul <2 x float> %21, <float 5.600000e+01, float 5.700000e+01>, !dbg !204
 store <2 x float> %76, ptr addrspace(5) %75, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %77 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 228, !dbg !167
 %78 = fmul <2 x float> %21, <float 5.800000e+01, float 5.900000e+01>, !dbg !204
 store <2 x float> %78, ptr addrspace(5) %77, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %79 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 236, !dbg !167
 %80 = fmul <2 x float> %21, <float 6.000000e+01, float 6.100000e+01>, !dbg !204
 store <2 x float> %80, ptr addrspace(5) %79, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %81 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 244, !dbg !167
 %82 = fmul <2 x float> %21, <float 6.200000e+01, float 6.300000e+01>, !dbg !204
 store <2 x float> %82, ptr addrspace(5) %81, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %83 = getelementptr inbounds nuw i8, ptr addrspace(5) %"new::Tuple389", i32 252, !dbg !167
 store float %18, ptr addrspace(5) %83, align 4, !dbg !167, !tbaa !209, !alias.scope !211, !noalias !212
 %value_phi = call i32 @llvm.smax.i32(i32 %"n::Int32", i32 0), !dbg !213
 %84 = icmp slt i32 %"n::Int32", 1, !dbg !221
 br i1 %84, label %L1780, label %L1712.preheader, !dbg !220

L55: ; preds = %L33
 %state.i.fca.0.extract.i = extractvalue [5 x ptr] %state, 0, !dbg !229
 %85 = call i32 @llvm.amdgcn.workgroup.id.y(), !dbg !238, !range !90
 %86 = call i32 @llvm.amdgcn.workgroup.id.z(), !dbg !252, !range !90
 %narrow.i = add nuw nsw i32 %0, 1, !dbg !256
 %87 = zext nneg i32 %narrow.i to i64, !dbg !259
 %88 = shl i64 %87, 48, !dbg !263
 %narrow1.i = add nuw nsw i32 %85, 1, !dbg !266
 %89 = and i32 %narrow1.i, 65535, !dbg !268
 %90 = zext nneg i32 %89 to i64, !dbg !268
 %91 = shl nuw nsw i64 %90, 32, !dbg !270
 %narrow2.i = shl i32 %86, 16, !dbg !272
 %92 = add i32 %narrow2.i, 65536, !dbg !272
 %93 = zext i32 %92 to i64, !dbg !272
 %94 = or disjoint i64 %91, %88, !dbg !275
 %95 = or disjoint i64 %94, %93, !dbg !275
 %96 = or disjoint i64 %95, 1, !dbg !275
 %97 = cmpxchg ptr %state.i.fca.0.extract.i, i64 0, i64 %96 acq_rel acquire, align 8, !dbg !278
 call void @llvm.amdgcn.endpgm(), !dbg !283
 unreachable, !dbg !287

L1712.preheader: ; preds = %L48
 %"idx::ROCDeviceArray.ptr_ptr" = getelementptr inbounds nuw i8, ptr addrspace(4) %"idx::ROCDeviceArray", i64 8
 %"idx::ROCDeviceArray.ptr_ptr.unbox" = load ptr addrspace(1), ptr addrspace(4) %"idx::ROCDeviceArray.ptr_ptr", align 8, !tbaa !126, !alias.scope !130, !noalias !133
 %98 = getelementptr inbounds i32, ptr addrspace(1) %"idx::ROCDeviceArray.ptr_ptr.unbox", i64 %15
 %99 = load i32, ptr addrspace(1) %98, align 4, !tbaa !201
 br label %L1712, !dbg !288

L1712: ; preds = %L1712, %L1712.preheader
 %value_phi393 = phi i32 [ %104, %L1712 ], [ 1, %L1712.preheader ]
 %value_phi395 = phi float [ %103, %L1712 ], [ 0.000000e+00, %L1712.preheader ]
 %100 = add i32 %99, %value_phi393, !dbg !289
 %101 = and i32 %100, 63, !dbg !291
 %102 = getelementptr inbounds nuw float, ptr addrspace(5) %"new::Tuple389", i32 %101, !dbg !293
 %.unbox = load float, ptr addrspace(5) %102, align 4, !dbg !296, !tbaa !209, !alias.scope !211, !noalias !212
 %103 = fadd float %value_phi395, %.unbox, !dbg !296
 %.not = icmp eq i32 %value_phi393, %value_phi, !dbg !298
 %104 = add nuw i32 %value_phi393, 1, !dbg !300
 br i1 %.not, label %L1780, label %L1712, !dbg !288

L1780: ; preds = %L1712, %L48
 %value_phi402 = phi float [ 0.000000e+00, %L48 ], [ %103, %L1712 ]
 %"out::ROCDeviceArray.ptr_ptr" = getelementptr inbounds nuw i8, ptr addrspace(4) %"out::ROCDeviceArray", i64 8, !dbg !301
 %"out::ROCDeviceArray.ptr_ptr.unbox" = load ptr addrspace(1), ptr addrspace(4) %"out::ROCDeviceArray.ptr_ptr", align 8, !dbg !309, !tbaa !126, !alias.scope !130, !noalias !133
 %105 = getelementptr inbounds float, ptr addrspace(1) %"out::ROCDeviceArray.ptr_ptr.unbox", i64 %15, !dbg !309
 store float %value_phi402, ptr addrspace(1) %105, align 4, !dbg !309, !tbaa !201
 br label %L1788, !dbg !317

L1788: ; preds = %L1780, %conversion
 ret void, !dbg !318
}

attributes #0 = { mustprogress nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #1 = { cold convergent nocallback nofree noreturn nounwind }
attributes #2 = { nocallback nofree nosync nounwind speculatable willreturn memory(none) }
attributes #3 = { norecurse "amdgpu-flat-work-group-size"="1,256" "amdgpu-implicitarg-num-bytes"="256" "amdgpu-no-agpr" "amdgpu-no-completion-action" "amdgpu-no-default-queue" "amdgpu-no-dispatch-id" "amdgpu-no-dispatch-ptr" "amdgpu-no-flat-scratch-init" "amdgpu-no-heap-ptr" "amdgpu-no-hostcall-ptr" "amdgpu-no-lds-kernel-id" "amdgpu-no-multigrid-sync-arg" "amdgpu-no-queue-ptr" "amdgpu-no-workgroup-id-x" "amdgpu-no-workitem-id-x" "amdgpu-no-workitem-id-y" "amdgpu-no-workitem-id-z" "amdgpu-unsafe-fp-atomics"="true" "frame-pointer"="all" "target-cpu"="gfx942" "target-features"="-wavefrontsize32,+wavefrontsize64" "uniform-work-group-size"="false" }

!llvm.module.flags = !{!0, !1, !2, !3, !4, !5}
!llvm.dbg.cu = !{!6, !8, !9, !10, !11, !12, !13, !14, !15, !16, !17, !18, !19, !20, !21, !22, !23, !24, !25, !26, !27, !28, !29, !30, !31, !32, !33, !34, !35, !36, !37, !38, !39, !40, !41, !42, !43, !44, !45, !46, !47, !48, !49, !50, !51, !52, !53, !54, !55, !56, !57, !58, !59, !60, !61, !62, !63, !64, !65, !66, !67}
!llvm.errno.tbaa = !{!68, !68, !68, !68, !68, !68, !68, !68, !68, !68, !68, !68, !68, !68, !68}
!julia.kernel = !{!73}
!opencl.ocl.version = !{!74, !74, !74, !74, !74, !74}
!llvm.ident = !{!75, !75, !75, !75, !75, !75}

!0 = !{i32 2, !"Dwarf Version", i32 4}
!1 = !{i32 2, !"Debug Info Version", i32 3}
!2 = !{i32 1, !"stack-protector-guard", !""}
!3 = !{i32 1, !"override-stack-alignment", i32 0}
!4 = !{i32 8, !"PIC Level", i32 0}
!5 = !{i32 7, !"uwtable", i32 2}
!6 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!7 = !DIFile(filename: "julia", directory: ".")
!8 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!9 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!10 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!11 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!12 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!13 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!14 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!15 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!16 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!17 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!18 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!19 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!20 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!21 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!22 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!23 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!24 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!25 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!26 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!27 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!28 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!29 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!30 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!31 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!32 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!33 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!34 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!35 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!36 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!37 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!38 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!39 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!40 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!41 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!42 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!43 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!44 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!45 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!46 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!47 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!48 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!49 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!50 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!51 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!52 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!53 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!54 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!55 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!56 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!57 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!58 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!59 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!60 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!61 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!62 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!63 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!64 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!65 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!66 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!67 = distinct !DICompileUnit(language: DW_LANG_Julia, file: !7, producer: "julia", isOptimized: true, runtimeVersion: 0, emissionKind: LineTablesOnly, nameTableKind: None)
!68 = !{!69, !70, i64 0}
!69 = !{!"__libc_errno", !70, i64 0}
!70 = !{!"int", !71, i64 0}
!71 = !{!"omnipotent char", !72, i64 0}
!72 = !{!"Simple C/C++ TBAA"}
!73 = !{ptr @_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_}
!74 = !{i32 2, i32 0}
!75 = !{!"clang version 23.1.3"}
!76 = distinct !DISubprogram(name: "k_private", linkageName: "julia_k_private_4133", scope: null, file: !77, line: 23, type: !78, scopeLine: 23, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!77 = !DIFile(filename: "/example/kernels_amdgpu.jl", directory: ".")
!78 = !DISubroutineType(types: !79)
!79 = !{}
!80 = !DILocation(line: 11, scope: !81, inlinedAt: !83)
!81 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!82 = !DIFile(filename: "/depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl", directory: ".")
!83 = !DILocation(line: 11, scope: !84, inlinedAt: !85)
!84 = distinct !DISubprogram(name: "_index;", linkageName: "_index", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!85 = !DILocation(line: 76, scope: !86, inlinedAt: !87)
!86 = distinct !DISubprogram(name: "workgroupIdx_x;", linkageName: "workgroupIdx_x", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!87 = !DILocation(line: 114, scope: !88, inlinedAt: !89)
!88 = distinct !DISubprogram(name: "workgroupIdx;", linkageName: "workgroupIdx", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!89 = !DILocation(line: 24, scope: !76)
!90 = !{i32 0, i32 2147483647}
!91 = !DILocation(line: 29, scope: !81, inlinedAt: !92)
!92 = !DILocation(line: 29, scope: !93, inlinedAt: !94)
!93 = distinct !DISubprogram(name: "_dim;", linkageName: "_dim", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!94 = !DILocation(line: 84, scope: !95, inlinedAt: !96)
!95 = distinct !DISubprogram(name: "workgroupDim_x;", linkageName: "workgroupDim_x", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!96 = !DILocation(line: 122, scope: !97, inlinedAt: !89)
!97 = distinct !DISubprogram(name: "workgroupDim;", linkageName: "workgroupDim", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!98 = !{i16 1, i16 1025}
!99 = !DILocation(line: 88, scope: !100, inlinedAt: !89)
!100 = distinct !DISubprogram(name: "*;", linkageName: "*", scope: !101, file: !101, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!101 = !DIFile(filename: "int.jl", directory: ".")
!102 = !DILocation(line: 11, scope: !81, inlinedAt: !103)
!103 = !DILocation(line: 11, scope: !84, inlinedAt: !104)
!104 = !DILocation(line: 70, scope: !105, inlinedAt: !106)
!105 = distinct !DISubprogram(name: "workitemIdx_x;", linkageName: "workitemIdx_x", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!106 = !DILocation(line: 106, scope: !107, inlinedAt: !89)
!107 = distinct !DISubprogram(name: "workitemIdx;", linkageName: "workitemIdx", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!108 = !{i32 0, i32 1024}
!109 = !DILocation(line: 87, scope: !110, inlinedAt: !111)
!110 = distinct !DISubprogram(name: "+;", linkageName: "+", scope: !101, file: !101, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!111 = !DILocation(line: 1063, scope: !110, inlinedAt: !104)
!112 = !DILocation(line: 87, scope: !110, inlinedAt: !89)
!113 = !DILocation(line: 57, scope: !114, inlinedAt: !116)
!114 = distinct !DISubprogram(name: "getproperty;", linkageName: "getproperty", scope: !115, file: !115, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!115 = !DIFile(filename: "Base_compiler.jl", directory: ".")
!116 = !DILocation(line: 88, scope: !117, inlinedAt: !119)
!117 = distinct !DISubprogram(name: "length;", linkageName: "length", scope: !118, file: !118, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!118 = !DIFile(filename: "/depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl", directory: ".")
!119 = !DILocation(line: 25, scope: !76)
!120 = !DILocation(line: 565, scope: !121, inlinedAt: !122)
!121 = distinct !DISubprogram(name: "<=;", linkageName: "<=", scope: !101, file: !101, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!122 = !DILocation(line: 481, scope: !123, inlinedAt: !125)
!123 = distinct !DISubprogram(name: ">=;", linkageName: ">=", scope: !124, file: !124, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!124 = !DIFile(filename: "operators.jl", directory: ".")
!125 = !DILocation(line: 573, scope: !121, inlinedAt: !119)
!126 = !{!127, !127, i64 0}
!127 = !{!"jtbaa_const", !128, i64 0}
!128 = !{!"jtbaa", !129, i64 0}
!129 = !{!"jtbaa"}
!130 = !{!131}
!131 = !{!"jnoalias_const", !132}
!132 = !{!"jnoalias"}
!133 = !{!134, !135, !136, !137}
!134 = !{!"jnoalias_gcframe", !132}
!135 = !{!"jnoalias_stack", !132}
!136 = !{!"jnoalias_data", !132}
!137 = !{!"jnoalias_typemd", !132}
!138 = !DILocation(line: 989, scope: !139, inlinedAt: !141)
!139 = distinct !DISubprogram(name: "toUInt64;", linkageName: "toUInt64", scope: !140, file: !140, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!140 = !DIFile(filename: "boot.jl", directory: ".")
!141 = !DILocation(line: 1015, scope: !142, inlinedAt: !143)
!142 = distinct !DISubprogram(name: "UInt64;", linkageName: "UInt64", scope: !140, file: !140, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!143 = !DILocation(line: 7, scope: !144, inlinedAt: !146)
!144 = distinct !DISubprogram(name: "convert;", linkageName: "convert", scope: !145, file: !145, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!145 = !DIFile(filename: "number.jl", directory: ".")
!146 = !DILocation(line: 379, scope: !147, inlinedAt: !149)
!147 = distinct !DISubprogram(name: "_promote;", linkageName: "_promote", scope: !148, file: !148, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!148 = !DIFile(filename: "promotion.jl", directory: ".")
!149 = !DILocation(line: 404, scope: !150, inlinedAt: !151)
!150 = distinct !DISubprogram(name: "promote;", linkageName: "promote", scope: !148, file: !148, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!151 = !DILocation(line: 493, scope: !152, inlinedAt: !125)
!152 = distinct !DISubprogram(name: "<=;", linkageName: "<=", scope: !148, file: !148, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!153 = !DILocation(line: 566, scope: !121, inlinedAt: !151)
!154 = !DILocation(line: 566, scope: !121, inlinedAt: !155)
!155 = !DILocation(line: 493, scope: !152, inlinedAt: !156)
!156 = !DILocation(line: 572, scope: !121, inlinedAt: !157)
!157 = !DILocation(line: 755, scope: !158, inlinedAt: !160)
!158 = distinct !DISubprogram(name: "checkindex;", linkageName: "checkindex", scope: !159, file: !159, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!159 = !DIFile(filename: "abstractarray.jl", directory: ".")
!160 = !DILocation(line: 692, scope: !161, inlinedAt: !162)
!161 = distinct !DISubprogram(name: "checkbounds;", linkageName: "checkbounds", scope: !159, file: !159, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!162 = !DILocation(line: 702, scope: !161, inlinedAt: !163)
!163 = !DILocation(line: 162, scope: !164, inlinedAt: !165)
!164 = distinct !DISubprogram(name: "getindex;", linkageName: "getindex", scope: !118, file: !118, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!165 = !DILocation(line: 26, scope: !166, inlinedAt: !167)
!166 = distinct !DISubprogram(name: "#k_private##0;", linkageName: "#k_private##0", scope: !77, file: !77, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!167 = !DILocation(line: 68, scope: !168, inlinedAt: !170)
!168 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !169, file: !169, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!169 = !DIFile(filename: "ntuple.jl", directory: ".")
!170 = !DILocation(line: 65, scope: !171, inlinedAt: !172)
!171 = distinct !DISubprogram(name: "ntuple;", linkageName: "ntuple", scope: !169, file: !169, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!172 = !DILocation(line: 26, scope: !76)
!173 = !DILocation(line: 565, scope: !121, inlinedAt: !174)
!174 = !DILocation(line: 481, scope: !123, inlinedAt: !175)
!175 = !DILocation(line: 573, scope: !121, inlinedAt: !157)
!176 = !DILocation(line: 566, scope: !121, inlinedAt: !177)
!177 = !DILocation(line: 493, scope: !152, inlinedAt: !175)
!178 = !DILocation(line: 40, scope: !179, inlinedAt: !157)
!179 = distinct !DISubprogram(name: "&;", linkageName: "&", scope: !180, file: !180, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!180 = !DIFile(filename: "bool.jl", directory: ".")
!181 = !DILocation(line: 57, scope: !114, inlinedAt: !182)
!182 = !DILocation(line: 79, scope: !183, inlinedAt: !184)
!183 = distinct !DISubprogram(name: "unsafe_convert;", linkageName: "unsafe_convert", scope: !118, file: !118, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!184 = !DILocation(line: 74, scope: !185, inlinedAt: !186)
!185 = distinct !DISubprogram(name: "pointer;", linkageName: "pointer", scope: !118, file: !118, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!186 = !DILocation(line: 109, scope: !187, inlinedAt: !188)
!187 = distinct !DISubprogram(name: "arrayref;", linkageName: "arrayref", scope: !118, file: !118, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!188 = !DILocation(line: 163, scope: !164, inlinedAt: !165)
!189 = !DILocation(line: 86, scope: !190, inlinedAt: !191)
!190 = distinct !DISubprogram(name: "-;", linkageName: "-", scope: !101, file: !101, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!191 = !DILocation(line: 13, scope: !192, inlinedAt: !194)
!192 = distinct !DISubprogram(name: "pointerref;", linkageName: "pointerref", scope: !193, file: !193, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!193 = !DIFile(filename: "/depot/packages/LLVM/JAJT6/src/interop/pointer.jl", directory: ".")
!194 = !DILocation(line: 11, scope: !192, inlinedAt: !195)
!195 = !DILocation(line: 56, scope: !196, inlinedAt: !186)
!196 = distinct !DISubprogram(name: "unsafe_load;", linkageName: "unsafe_load", scope: !193, file: !193, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!197 = !DILocation(line: 16, scope: !198, inlinedAt: !199)
!198 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !193, file: !193, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!199 = !DILocation(line: 16, scope: !200, inlinedAt: !191)
!200 = distinct !DISubprogram(name: "_pointerref;", linkageName: "_pointerref", scope: !193, file: !193, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!201 = !{!202, !202, i64 0, i64 0}
!202 = !{!"custom_tbaa_addrspace(1)", !203, i64 0}
!203 = !{!"custom_tbaa"}
!204 = !DILocation(line: 494, scope: !205, inlinedAt: !207)
!205 = distinct !DISubprogram(name: "*;", linkageName: "*", scope: !206, file: !206, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!206 = !DIFile(filename: "float.jl", directory: ".")
!207 = !DILocation(line: 434, scope: !208, inlinedAt: !165)
!208 = distinct !DISubprogram(name: "*;", linkageName: "*", scope: !148, file: !148, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!209 = !{!210, !210, i64 0}
!210 = !{!"jtbaa_stack", !128, i64 0}
!211 = !{!135}
!212 = !{!134, !136, !137, !131}
!213 = !DILocation(line: 428, scope: !214, inlinedAt: !216)
!214 = distinct !DISubprogram(name: "unitrange_last;", linkageName: "unitrange_last", scope: !215, file: !215, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!215 = !DIFile(filename: "range.jl", directory: ".")
!216 = !DILocation(line: 417, scope: !217, inlinedAt: !218)
!217 = distinct !DISubprogram(name: "UnitRange;", linkageName: "UnitRange", scope: !215, file: !215, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!218 = !DILocation(line: 5, scope: !219, inlinedAt: !220)
!219 = distinct !DISubprogram(name: "Colon;", linkageName: "Colon", scope: !215, file: !215, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!220 = !DILocation(line: 28, scope: !76)
!221 = !DILocation(line: 83, scope: !222, inlinedAt: !223)
!222 = distinct !DISubprogram(name: "<;", linkageName: "<", scope: !101, file: !101, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!223 = !DILocation(line: 425, scope: !224, inlinedAt: !225)
!224 = distinct !DISubprogram(name: ">;", linkageName: ">", scope: !124, file: !124, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!225 = !DILocation(line: 700, scope: !226, inlinedAt: !227)
!226 = distinct !DISubprogram(name: "isempty;", linkageName: "isempty", scope: !215, file: !215, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!227 = !DILocation(line: 924, scope: !228, inlinedAt: !220)
!228 = distinct !DISubprogram(name: "iterate;", linkageName: "iterate", scope: !215, file: !215, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!229 = !DILocation(line: 4294967295, scope: !230, inlinedAt: !232)
!230 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !231, file: !231, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!231 = !DIFile(filename: "none", directory: ".")
!232 = distinct !DILocation(line: 0, scope: !233, inlinedAt: !234)
!233 = distinct !DISubprogram(name: "kernel_state;", linkageName: "kernel_state", scope: !231, file: !231, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!234 = distinct !DILocation(line: 57, scope: !235, inlinedAt: !237)
!235 = distinct !DISubprogram(name: "signal_exception", linkageName: "julia_signal_exception_4049", scope: null, file: !236, line: 56, type: !78, scopeLine: 56, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!236 = !DIFile(filename: "/depot/packages/AMDGPU/emR7l/src/device/runtime.jl", directory: ".")
!237 = distinct !DILocation(line: 702, scope: !161, inlinedAt: !163)
!238 = !DILocation(line: 11, scope: !239, inlinedAt: !240)
!239 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!240 = distinct !DILocation(line: 11, scope: !241, inlinedAt: !242)
!241 = distinct !DISubprogram(name: "_index;", linkageName: "_index", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!242 = distinct !DILocation(line: 76, scope: !243, inlinedAt: !244)
!243 = distinct !DISubprogram(name: "workgroupIdx_y;", linkageName: "workgroupIdx_y", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!244 = distinct !DILocation(line: 114, scope: !245, inlinedAt: !246)
!245 = distinct !DISubprogram(name: "workgroupIdx;", linkageName: "workgroupIdx", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!246 = distinct !DILocation(line: 35, scope: !247, inlinedAt: !249)
!247 = distinct !DISubprogram(name: "pack_exception;", linkageName: "pack_exception", scope: !248, file: !248, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!248 = !DIFile(filename: "/depot/packages/AMDGPU/emR7l/src/device/exceptions.jl", directory: ".")
!249 = distinct !DILocation(line: 62, scope: !250, inlinedAt: !251)
!250 = distinct !DISubprogram(name: "signal_exception!;", linkageName: "signal_exception!", scope: !248, file: !248, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!251 = distinct !DILocation(line: 58, scope: !235, inlinedAt: !237)
!252 = !DILocation(line: 11, scope: !239, inlinedAt: !253)
!253 = distinct !DILocation(line: 11, scope: !241, inlinedAt: !254)
!254 = distinct !DILocation(line: 76, scope: !255, inlinedAt: !244)
!255 = distinct !DISubprogram(name: "workgroupIdx_z;", linkageName: "workgroupIdx_z", scope: !82, file: !82, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!256 = !DILocation(line: 595, scope: !257, inlinedAt: !258)
!257 = distinct !DISubprogram(name: "rem;", linkageName: "rem", scope: !101, file: !101, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!258 = distinct !DILocation(line: 36, scope: !247, inlinedAt: !249)
!259 = !DILocation(line: 988, scope: !260, inlinedAt: !261)
!260 = distinct !DISubprogram(name: "toUInt64;", linkageName: "toUInt64", scope: !140, file: !140, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!261 = distinct !DILocation(line: 1015, scope: !262, inlinedAt: !258)
!262 = distinct !DISubprogram(name: "UInt64;", linkageName: "UInt64", scope: !140, file: !140, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!263 = !DILocation(line: 580, scope: !264, inlinedAt: !265)
!264 = distinct !DISubprogram(name: "<<;", linkageName: "<<", scope: !101, file: !101, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!265 = distinct !DILocation(line: 587, scope: !264, inlinedAt: !258)
!266 = !DILocation(line: 595, scope: !257, inlinedAt: !267)
!267 = distinct !DILocation(line: 37, scope: !247, inlinedAt: !249)
!268 = !DILocation(line: 988, scope: !260, inlinedAt: !269)
!269 = distinct !DILocation(line: 1015, scope: !262, inlinedAt: !267)
!270 = !DILocation(line: 580, scope: !264, inlinedAt: !271)
!271 = distinct !DILocation(line: 587, scope: !264, inlinedAt: !267)
!272 = !DILocation(line: 580, scope: !264, inlinedAt: !273)
!273 = distinct !DILocation(line: 587, scope: !264, inlinedAt: !274)
!274 = distinct !DILocation(line: 38, scope: !247, inlinedAt: !249)
!275 = !DILocation(line: 423, scope: !276, inlinedAt: !277)
!276 = distinct !DISubprogram(name: "|;", linkageName: "|", scope: !101, file: !101, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!277 = distinct !DILocation(line: 39, scope: !247, inlinedAt: !249)
!278 = !DILocation(line: 7, scope: !279, inlinedAt: !280)
!279 = distinct !DISubprogram(name: "macro expansion;", linkageName: "macro expansion", scope: !236, file: !236, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!280 = distinct !DILocation(line: 7, scope: !281, inlinedAt: !282)
!281 = distinct !DISubprogram(name: "llvm_atomic_cas;", linkageName: "llvm_atomic_cas", scope: !236, file: !236, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!282 = distinct !DILocation(line: 65, scope: !250, inlinedAt: !251)
!283 = !DILocation(line: 6, scope: !284, inlinedAt: !286)
!284 = distinct !DISubprogram(name: "endpgm;", linkageName: "endpgm", scope: !285, file: !285, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !27)
!285 = !DIFile(filename: "/depot/packages/AMDGPU/emR7l/src/device/gcn/execution_control.jl", directory: ".")
!286 = distinct !DILocation(line: 66, scope: !250, inlinedAt: !251)
!287 = !DILocation(line: 59, scope: !235, inlinedAt: !237)
!288 = !DILocation(line: 30, scope: !76)
!289 = !DILocation(line: 87, scope: !110, inlinedAt: !290)
!290 = !DILocation(line: 29, scope: !76)
!291 = !DILocation(line: 398, scope: !292, inlinedAt: !290)
!292 = distinct !DISubprogram(name: "&;", linkageName: "&", scope: !101, file: !101, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!293 = !DILocation(line: 34, scope: !294, inlinedAt: !290)
!294 = distinct !DISubprogram(name: "getindex;", linkageName: "getindex", scope: !295, file: !295, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!295 = !DIFile(filename: "tuple.jl", directory: ".")
!296 = !DILocation(line: 492, scope: !297, inlinedAt: !290)
!297 = distinct !DISubprogram(name: "+;", linkageName: "+", scope: !206, file: !206, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!298 = !DILocation(line: 641, scope: !299, inlinedAt: !300)
!299 = distinct !DISubprogram(name: "==;", linkageName: "==", scope: !148, file: !148, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!300 = !DILocation(line: 928, scope: !228, inlinedAt: !288)
!301 = !DILocation(line: 57, scope: !114, inlinedAt: !302)
!302 = !DILocation(line: 79, scope: !183, inlinedAt: !303)
!303 = !DILocation(line: 74, scope: !185, inlinedAt: !304)
!304 = !DILocation(line: 142, scope: !305, inlinedAt: !306)
!305 = distinct !DISubprogram(name: "arrayset;", linkageName: "arrayset", scope: !118, file: !118, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!306 = !DILocation(line: 168, scope: !307, inlinedAt: !308)
!307 = distinct !DISubprogram(name: "setindex!;", linkageName: "setindex!", scope: !118, file: !118, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!308 = !DILocation(line: 31, scope: !76)
!309 = !DILocation(line: 37, scope: !198, inlinedAt: !310)
!310 = !DILocation(line: 37, scope: !311, inlinedAt: !312)
!311 = distinct !DISubprogram(name: "_pointerset;", linkageName: "_pointerset", scope: !193, file: !193, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!312 = !DILocation(line: 33, scope: !313, inlinedAt: !314)
!313 = distinct !DISubprogram(name: "pointerset;", linkageName: "pointerset", scope: !193, file: !193, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!314 = !DILocation(line: 31, scope: !313, inlinedAt: !315)
!315 = !DILocation(line: 61, scope: !316, inlinedAt: !304)
!316 = distinct !DISubprogram(name: "unsafe_store!;", linkageName: "unsafe_store!", scope: !193, file: !193, type: !78, spFlags: DISPFlagDefinition | DISPFlagOptimized, unit: !6)
!317 = !DILocation(line: 169, scope: !307, inlinedAt: !308)
!318 = !DILocation(line: 33, scope: !76)
