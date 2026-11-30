	.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx950:sramecc+"
	.amdhsa_code_object_version 6
	.text
	.p2align	6 ; -- Begin function julia_p_callee_8756
	.type	julia_p_callee_8756,@function
julia_p_callee_8756: ; @julia_p_callee_8756
.Lfunc_begin0:
	.file	1 "." "/example/amd_probe.jl"
	.loc	1 31 0 ; /example/amd_probe.jl:31:0
	.cfi_sections .debug_frame
	.cfi_startproc
; %bb.0: ; %top
	.cfi_llvm_def_aspace_cfa 64, 0, 6
	.cfi_llvm_register_pair 16, 62, 32, 63, 32
	.cfi_undefined 2560
	.cfi_undefined 2561
	s_waitcnt vmcnt(0) expcnt(0) lgkmcnt(0)
	s_mov_b32 s0, s33
	.cfi_register 65, 32
	s_mov_b32 s33, s32
	.cfi_def_cfa_register 65
.Ltmp0:
	.file	2 "." "int.jl"
	.loc	2 398 0 prologue_end ; int.jl:398 @[ /example/amd_probe.jl:31 ]
	v_and_b32_e32 v1, 15, v2
.Ltmp1:
	.file	3 "." "tuple.jl"
	.loc	3 34 0 ; tuple.jl:34 @[ /example/amd_probe.jl:31 ]
	v_lshl_add_u32 v0, v1, 3, v0
.Ltmp2:
	.file	4 "." "float.jl"
	.loc	4 494 0 ; float.jl:494 @[ /example/amd_probe.jl:31 ]
	scratch_load_dwordx2 v[0:1], v0, off
	s_waitcnt vmcnt(0)
	v_add_f64 v[0:1], v[0:1], v[0:1]
	.cfi_def_cfa_register 64
	s_mov_b32 s33, s0
	s_setpc_b64 s[30:31]
.Ltmp3:
.Lfunc_end0:
	.size	julia_p_callee_8756, .Lfunc_end0-julia_p_callee_8756
	.cfi_endproc
 ; -- End function
	.set .Ljulia_p_callee_8756.num_vgpr, 3
	.set .Ljulia_p_callee_8756.num_agpr, 0
	.set .Ljulia_p_callee_8756.numbered_sgpr, 34
	.set .Ljulia_p_callee_8756.num_named_barrier, 0
	.set .Ljulia_p_callee_8756.private_seg_size, 0
	.set .Ljulia_p_callee_8756.uses_vcc, 0
	.set .Ljulia_p_callee_8756.uses_flat_scratch, 0
	.set .Ljulia_p_callee_8756.has_dyn_sized_stack, 0
	.set .Ljulia_p_callee_8756.has_recursion, 0
	.set .Ljulia_p_callee_8756.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Function info:
; codeLenInByte = 52
; TotalNumSgprs: 40
; NumVgprs: 3
; NumAgprs: 0
; TotalNumVgprs: 3
; ScratchSize: 0
; MemoryBound: 0
	.text
	.globl	_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE ; -- Begin function _Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE
	.p2align	8
	.type	_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE,@function
_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE: ; @_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE
.Lfunc_begin1:
	.cfi_startproc
; %bb.0: ; %conversion
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	.loc	2 595 0 prologue_end ; int.jl:595 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:218 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:347 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:367 @[ /depot/packages/KernelAbstractions/msuwu/src/KernelAbstractions.jl:678 @[ /example/amd_probe.jl:32 ] ] ] ] ]
	s_load_dword s6, s[0:1], 0x28
.Ltmp4:
	.file	5 "." "/depot/packages/KernelAbstractions/msuwu/src/launch.jl"
	.loc	5 238 0 ; /depot/packages/KernelAbstractions/msuwu/src/launch.jl:238 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:297 @[ tuple.jl:405 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:296 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:347 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:367 @[ /depot/packages/KernelAbstractions/msuwu/src/KernelAbstractions.jl:678 @[ /example/amd_probe.jl:32 ] ] ] ] ] ] ]
	s_lshl_b32 s5, s2, 8
.Ltmp5:
	.loc	2 87 0 ; int.jl:87 @[ int.jl:1063 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:70 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:106 @[ /depot/packages/AMDGPU/emR7l/src/ROCKernels.jl:220 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:281 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:296 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:347 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:367 @[ /depot/packages/KernelAbstractions/msuwu/src/KernelAbstractions.jl:678 @[ /example/amd_probe.jl:32 ] ] ] ] ] ] ] ] ] ]
	v_or_b32_e32 v1, s5, v0
.Ltmp6:
	.loc	5 238 0 ; /depot/packages/KernelAbstractions/msuwu/src/launch.jl:238 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:297 @[ tuple.jl:405 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:296 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:347 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:367 @[ /depot/packages/KernelAbstractions/msuwu/src/KernelAbstractions.jl:678 @[ /example/amd_probe.jl:32 ] ] ] ] ] ] ]
	v_add_u32_e32 v2, 1, v1
	s_mov_b32 s33, 0
.Ltmp7:
	.loc	2 565 0 ; int.jl:565 @[ tuple.jl:381 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:347 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:367 @[ /depot/packages/KernelAbstractions/msuwu/src/KernelAbstractions.jl:678 @[ /example/amd_probe.jl:32 ] ] ] ] ]
	s_waitcnt lgkmcnt(0)
	v_cmp_ge_i32_e32 vcc, s6, v2
	s_movk_i32 s32, 0x90
.Ltmp8:
	.loc	1 32 0 ; /example/amd_probe.jl:32
	s_and_saveexec_b64 s[6:7], vcc
	s_cbranch_execz .LBB1_4
; %bb.1: ; %L71
.Ltmp9:
	.file	6 "." "essentials.jl"
	.loc	6 788 0 ; essentials.jl:788 @[ essentials.jl:718 @[ abstractarray.jl:757 @[ abstractarray.jl:692 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ] ]
	s_load_dwordx2 s[6:7], s[0:1], 0x58
.Ltmp10:
	.file	7 "." "boot.jl"
	.loc	7 934 0 ; boot.jl:934 @[ boot.jl:1010 @[ number.jl:7 @[ int.jl:602 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:222 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:336 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:365 @[ /depot/packages/KernelAbstractions/msuwu/src/KernelAbstractions.jl:462 @[ /example/amd_probe.jl:33 ] ] ] ] ] ] ] ]
	v_mov_b32_e32 v3, 0
.Ltmp11:
	.loc	2 86 0 ; int.jl:86 @[ abstractarray.jl:757 @[ abstractarray.jl:692 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ]
	v_lshl_add_u64 v[2:3], v[2:3], 0, -1
	s_mov_b64 s[10:11], -1
.Ltmp12:
	.loc	2 564 0 ; int.jl:564 @[ abstractarray.jl:757 @[ abstractarray.jl:692 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ]
	s_waitcnt lgkmcnt(0)
	v_cmp_le_u64_e32 vcc, s[6:7], v[2:3]
.Ltmp13:
	.file	8 "." "abstractarray.jl"
	.loc	8 702 0 ; abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ]
	s_and_saveexec_b64 s[6:7], vcc
	s_xor_b64 s[6:7], exec, s[6:7]
	s_cbranch_execnz .LBB1_5
.Ltmp14:
; %bb.2: ; %Flow8
	.loc	8 0 0 is_stmt 0 ; abstractarray.jl:0:0
	s_andn2_saveexec_b64 s[6:7], s[6:7]
	s_cbranch_execz .LBB1_4
.LBB1_3: ; %L154
.Ltmp15:
	.file	9 "." "/depot/packages/LLVM/JAJT6/src/interop/pointer.jl"
	.loc	9 16 0 is_stmt 1 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:13 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:11 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:56 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:109 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:163 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ] ] ]
	s_load_dwordx2 s[8:9], s[0:1], 0x60
.Ltmp16:
	.loc	9 16 0 is_stmt 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:13 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:11 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:56 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:109 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:163 @[ /example/amd_probe.jl:36 ] ] ] ] ] ] ]
	s_load_dwordx2 s[10:11], s[0:1], 0x80
	v_add_u32_e32 v0, s5, v0
	v_mov_b32_e32 v1, 0
	v_lshl_add_u64 v[0:1], v[0:1], 0, -1
.Ltmp17:
	.loc	9 16 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:13 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:11 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:56 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:109 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:163 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ] ] ]
	v_lshlrev_b64 v[36:37], 3, v[0:1]
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], s[8:9], 0, v[36:37]
	global_load_dwordx2 v[4:5], v[2:3], off offset:8
.Ltmp18:
	.loc	9 37 0 is_stmt 1 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:37 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:37 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:33 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:31 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:61 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:142 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:168 @[ /example/amd_probe.jl:36 ] ] ] ] ] ] ]
	s_load_dwordx2 s[8:9], s[0:1], 0x40
.Ltmp19:
	.loc	9 16 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:13 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:11 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:56 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:109 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:163 @[ /example/amd_probe.jl:36 ] ] ] ] ] ] ]
	v_lshl_add_u64 v[0:1], v[0:1], 2, s[10:11]
	global_load_dword v2, v[0:1], off offset:4
.Ltmp20:
	.loc	1 36 0 ; /example/amd_probe.jl:36
	s_mov_b64 s[6:7], src_private_base
	s_mov_b32 s12, 0
	s_mov_b32 s13, 0x40180000
	s_mov_b32 s14, 0
	s_mov_b32 s15, 0x401c0000
	s_mov_b32 s0, 0
	s_mov_b32 s1, 0x40080000
	s_mov_b32 s10, 0
	s_mov_b32 s11, 0x40140000
	s_mov_b32 s16, 0
	s_mov_b32 s17, 0x40220000
	s_mov_b32 s18, 0
	s_mov_b32 s19, 0x40240000
	s_mov_b32 s20, 0
	s_mov_b32 s21, 0x40260000
	s_mov_b32 s22, 0
	s_mov_b32 s23, 0x40280000
	s_mov_b32 s24, 0
	s_mov_b32 s25, 0x402a0000
	s_mov_b32 s26, 0
	s_mov_b32 s27, 0x402c0000
	s_mov_b32 s28, 0
	s_mov_b32 s29, 0x402e0000
	s_getpc_b64 s[30:31]
	s_add_u32 s30, s30, julia_p_callee_8756@rel32@lo+4
	s_addc_u32 s31, s31, julia_p_callee_8756@rel32@hi+12
	v_mov_b32_e32 v0, s33
	v_mov_b32_e32 v1, s7
.Ltmp21:
	.loc	4 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ]
	s_waitcnt vmcnt(1)
	v_add_f64 v[6:7], v[4:5], v[4:5]
	v_mul_f64 v[14:15], v[4:5], s[12:13]
	v_mul_f64 v[16:17], v[4:5], s[14:15]
.Ltmp22:
	.loc	1 36 0 ; /example/amd_probe.jl:36
	s_mov_b32 s12, s2
	s_mov_b32 s13, s3
	s_mov_b32 s14, s4
.Ltmp23:
	.loc	4 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ]
	v_mul_f64 v[8:9], v[4:5], s[0:1]
	v_mul_f64 v[10:11], v[4:5], 4.0
	v_mul_f64 v[12:13], v[4:5], s[10:11]
	v_ldexp_f64 v[18:19], v[4:5], 3
	v_mul_f64 v[20:21], v[4:5], s[16:17]
	v_mul_f64 v[22:23], v[4:5], s[18:19]
	v_mul_f64 v[24:25], v[4:5], s[20:21]
	v_mul_f64 v[26:27], v[4:5], s[22:23]
	v_mul_f64 v[28:29], v[4:5], s[24:25]
	v_mul_f64 v[30:31], v[4:5], s[26:27]
	v_mul_f64 v[32:33], v[4:5], s[28:29]
	v_ldexp_f64 v[34:35], v[4:5], 4
.Ltmp24:
	.file	10 "." "ntuple.jl"
	.loc	10 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ]
	scratch_store_dwordx4 off, v[4:7], s33
	scratch_store_dwordx4 off, v[8:11], s33 offset:16
	scratch_store_dwordx4 off, v[12:15], s33 offset:32
	scratch_store_dwordx4 off, v[16:19], s33 offset:48
	scratch_store_dwordx4 off, v[20:23], s33 offset:64
	scratch_store_dwordx4 off, v[24:27], s33 offset:80
	scratch_store_dwordx4 off, v[28:31], s33 offset:96
	scratch_store_dwordx4 off, v[32:35], s33 offset:112
.Ltmp25:
	.loc	1 36 0 ; /example/amd_probe.jl:36
	s_swappc_b64 s[30:31], s[30:31]
.Ltmp26:
	.loc	9 37 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:37 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:37 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:33 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:31 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:61 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:142 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:168 @[ /example/amd_probe.jl:36 ] ] ] ] ] ] ]
	v_lshl_add_u64 v[2:3], s[8:9], 0, v[36:37]
	global_store_dwordx2 v[2:3], v[0:1], off offset:8
.Ltmp27:
.LBB1_4:
	.loc	9 0 0 is_stmt 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:0:0
	s_endpgm
.LBB1_5: ; %L160
.Ltmp28:
	.file	11 "." "/depot/packages/AMDGPU/emR7l/src/device/runtime.jl"
	.loc	11 7 0 is_stmt 1 ; /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:65 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ] ]
	s_mov_b64 s[14:15], src_private_base
.Ltmp29:
	.file	12 "." "Base_compiler.jl"
	.loc	12 57 0 ; Base_compiler.jl:57 @[ /depot/packages/KernelAbstractions/msuwu/src/compiler.jl:37 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:276 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:296 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:347 @[ /depot/packages/KernelAbstractions/msuwu/src/launch.jl:367 @[ /depot/packages/KernelAbstractions/msuwu/src/KernelAbstractions.jl:678 @[ /example/amd_probe.jl:32 ] ] ] ] ] ] ]
	s_load_dwordx2 s[8:9], s[0:1], 0x0
.Ltmp30:
	.loc	2 595 0 ; int.jl:595 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:36 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ] ]
	s_lshl_b32 s12, s2, 16
.Ltmp31:
	.loc	2 580 0 ; int.jl:580 @[ int.jl:587 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:36 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ] ] ]
	s_add_i32 s13, s12, 0x10000
	s_mov_b32 s12, 0
.Ltmp32:
	.loc	2 595 0 ; int.jl:595 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:37 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ] ]
	s_add_i32 s14, s3, 1
.Ltmp33:
	.loc	7 988 0 ; boot.jl:988 @[ boot.jl:1015 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:37 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ] ] ]
	s_and_b32 s17, s14, 0xffff
.Ltmp34:
	.loc	2 580 0 ; int.jl:580 @[ int.jl:587 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:37 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ] ] ]
	s_mov_b32 s16, s12
.Ltmp35:
	.loc	2 580 0 is_stmt 0 ; int.jl:580 @[ int.jl:587 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:38 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ] ] ]
	s_lshl_b32 s14, s4, 16
.Ltmp36:
	.loc	2 423 0 is_stmt 1 ; int.jl:423 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:39 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ] ]
	s_or_b64 s[12:13], s[16:17], s[12:13]
	s_add_i32 s12, s14, 0x10001
.Ltmp37:
	.loc	11 7 0 ; /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:65 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ] ]
	s_waitcnt lgkmcnt(0)
	s_cmp_eq_u32 s9, s15
	s_cselect_b32 s14, 1, 0
	s_cmp_lg_u32 s14, 1
	s_cbranch_scc0 .LBB1_7
; %bb.6: ; %atomicrmw.global
	v_mov_b32_e32 v4, 0
	v_mov_b32_e32 v2, s12
	v_mov_b32_e32 v3, s13
	v_mov_b32_e32 v5, v4
	v_mov_b64_e32 v[0:1], s[8:9]
	buffer_wbl2 sc0 sc1
	s_waitcnt vmcnt(0)
	flat_atomic_cmpswap_x2 v[0:1], v[2:5] sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc0 sc1
	s_mov_b64 s[10:11], 0
.LBB1_7: ; %Flow
	.loc	11 0 0 is_stmt 0 ; /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:0:0
	s_and_b64 s[10:11], s[10:11], exec
	s_cselect_b32 s10, 1, 0
	s_cmp_lg_u32 s10, 1
	s_cbranch_scc1 .LBB1_9
; %bb.8: ; %atomicrmw.private
	.loc	11 7 0 is_stmt 1 ; /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:65 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/amd_probe.jl:35 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/amd_probe.jl:35 ] ] ] ] ] ] ] ] ]
	s_cmp_lg_u64 s[8:9], 0
	s_cselect_b32 s8, s8, -1
	scratch_load_dwordx2 v[0:1], off, s8
	v_mov_b32_e32 v2, s13
	s_waitcnt vmcnt(0)
	v_cmp_eq_u64_e32 vcc, 0, v[0:1]
	s_nop 1
	v_cndmask_b32_e32 v1, v1, v2, vcc
	v_mov_b32_e32 v2, s12
	v_cndmask_b32_e32 v0, v0, v2, vcc
	scratch_store_dwordx2 off, v[0:1], s8
.Ltmp38:
.LBB1_9: ; %atomicrmw.phi
	.loc	11 0 0 is_stmt 0 ; /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:0:0
	s_cbranch_execnz .LBB1_4
; %bb.10: ; %atomicrmw.phi
	; divergent unreachable
 ; implicit-def: $vgpr0
	s_andn2_saveexec_b64 s[6:7], s[6:7]
	s_cbranch_execnz .LBB1_3
	s_branch .LBB1_4
.Lfunc_end1:
	.size	_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE, .Lfunc_end1-_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 144
		.amdhsa_kernarg_size 152
		.amdhsa_user_sgpr_count 2
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_enable_private_segment 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 1
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 38
		.amdhsa_next_free_sgpr 34
		.amdhsa_accum_offset 40
		.amdhsa_reserve_vcc 1
		.amdhsa_float_round_mode_32 0
		.amdhsa_float_round_mode_16_64 0
		.amdhsa_float_denorm_mode_32 3
		.amdhsa_float_denorm_mode_16_64 3
		.amdhsa_dx10_clamp 1
		.amdhsa_ieee_mode 1
		.amdhsa_fp16_overflow 0
		.amdhsa_tg_split 0
		.amdhsa_exception_fp_ieee_invalid_op 0
		.amdhsa_exception_fp_denorm_src 0
		.amdhsa_exception_fp_ieee_div_zero 0
		.amdhsa_exception_fp_ieee_overflow 0
		.amdhsa_exception_fp_ieee_underflow 0
		.amdhsa_exception_fp_ieee_inexact 0
		.amdhsa_exception_int_div_zero 0
	.end_amdhsa_kernel
	.text
	.file	13 "." "/depot/packages/KernelAbstractions/msuwu/src/KernelAbstractions.jl"
	.file	14 "." "/depot/packages/AMDGPU/emR7l/src/ROCKernels.jl"
	.file	15 "." "/depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl"
	.file	16 "." "/depot/packages/KernelAbstractions/msuwu/src/compiler.jl"
	.file	17 "." "/depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl"
	.file	18 "." "/depot/packages/AMDGPU/emR7l/src/device/exceptions.jl"
	.file	19 "." "promotion.jl"
	.file	20 "." "number.jl"
 ; -- End function
	.set .L_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE.num_vgpr, max(38, .Ljulia_p_callee_8756.num_vgpr)
	.set .L_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE.num_agpr, max(0, .Ljulia_p_callee_8756.num_agpr)
	.set .L_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE.numbered_sgpr, max(34, .Ljulia_p_callee_8756.numbered_sgpr)
	.set .L_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE.num_named_barrier, max(0, .Ljulia_p_callee_8756.num_named_barrier)
	.set .L_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE.private_seg_size, 144+max(.Ljulia_p_callee_8756.private_seg_size)
	.set .L_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE.uses_vcc, or(1, .Ljulia_p_callee_8756.uses_vcc)
	.set .L_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE.uses_flat_scratch, or(0, .Ljulia_p_callee_8756.uses_flat_scratch)
	.set .L_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE.has_dyn_sized_stack, or(0, .Ljulia_p_callee_8756.has_dyn_sized_stack)
	.set .L_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE.has_recursion, or(0, .Ljulia_p_callee_8756.has_recursion)
	.set .L_Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE.has_indirect_call, or(0, .Ljulia_p_callee_8756.has_indirect_call)
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 788
; TotalNumSgprs: 40
; NumVgprs: 38
; NumAgprs: 0
; TotalNumVgprs: 38
; ScratchSize: 144
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 4
; VGPRBlocks: 4
; NumSGPRsForWavesPerEU: 40
; NumVGPRsForWavesPerEU: 38
; AccumOffset: 40
; Occupancy: 8
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 1
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 1
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 9
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.p2alignl 6, 3212836864
	.fill 256, 4, 3212836864
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 3
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 34
	.set amdgpu.max_num_named_barrier, 0
	.text
	.section	".note.GNU-stack","",@progbits
	.amdgpu_metadata
---
amdhsa.kernels:
 - .agpr_count: 0
 .args:
 - .name: state
 .offset: 0
 .size: 40
 .value_kind: by_value
 - .name: '__ctx__::CompilerMetadata'
 .offset: 40
 .size: 16
 .value_kind: by_value
 - .name: 'out::ROCDeviceArray'
 .offset: 56
 .size: 32
 .value_kind: by_value
 - .name: 'x::ROCDeviceArray'
 .offset: 88
 .size: 32
 .value_kind: by_value
 - .name: 'idx::ROCDeviceArray'
 .offset: 120
 .size: 32
 .value_kind: by_value
 .group_segment_fixed_size: 0
 .kernarg_segment_align: 8
 .kernarg_segment_size: 152
 .language: OpenCL C
 .language_version:
 - 2
 - 0
 .max_flat_workgroup_size: 256
 .name: _Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE
 .private_segment_fixed_size: 144
 .sgpr_count: 40
 .sgpr_spill_count: 0
 .symbol: _Z11gpu_p_call_16CompilerMetadataI11DynamicSize12DynamicCheckv16CartesianIndicesILi1E5TupleI5OneToI5Int64EEE7NDRangeILi1ES0_10StaticSizeI6_256__ES8_vvE8NDLaunchI5Int32EvE14ROCDeviceArrayI7Float64Li1ELi1EESH_ISI_Li1ELi4EESH_ISE_Li1ELi4EE.kd
 .uses_dynamic_stack: false
 .vgpr_count: 38
 .vgpr_spill_count: 0
 .wavefront_size: 64
amdhsa.target: 'amdgcn-amd-amdhsa-unknown-gfx950:sramecc+'
amdhsa.version:
 - 1
 - 2
...

	.end_amdgpu_metadata