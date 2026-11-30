	.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx942"
	.amdhsa_code_object_version 6
	.text
	.globl	_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_ ; -- Begin function _Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_
	.p2align	8
	.type	_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_,@function
_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_: ; @_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_
.Lfunc_begin0:
	.cfi_sections .debug_frame
	.cfi_startproc
; %bb.0: ; %conversion
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	.file	1 "." "/depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl"
	.loc	1 29 0 prologue_end ; /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:29 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:29 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:84 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:122 @[ /example/kernels_amdgpu.jl:24 ] ] ] ]
	s_load_dword s5, s[0:1], 0x9c
.Ltmp0:
	.file	2 "." "int.jl"
	.loc	2 565 0 ; int.jl:565 @[ operators.jl:481 @[ int.jl:573 @[ /example/kernels_amdgpu.jl:25 ] ] ]
	s_load_dwordx2 s[6:7], s[0:1], 0x38
.Ltmp1:
	.file	3 "." "boot.jl"
	.loc	3 989 0 ; boot.jl:989 @[ boot.jl:1015 @[ number.jl:7 @[ promotion.jl:379 @[ promotion.jl:404 @[ promotion.jl:493 @[ int.jl:573 @[ /example/kernels_amdgpu.jl:25 ] ] ] ] ] ] ]
	v_mov_b32_e32 v5, 0
	s_mov_b32 s33, 0
.Ltmp2:
	.loc	1 29 0 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:29 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:29 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:84 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:122 @[ /example/kernels_amdgpu.jl:24 ] ] ] ]
	s_waitcnt lgkmcnt(0)
	s_and_b32 s5, s5, 0xffff
.Ltmp3:
	.loc	2 88 0 ; int.jl:88 @[ /example/kernels_amdgpu.jl:24 ]
	s_mul_i32 s5, s2, s5
.Ltmp4:
	.loc	2 87 0 ; int.jl:87 @[ /example/kernels_amdgpu.jl:24 ]
	v_add3_u32 v4, v0, s5, 1
.Ltmp5:
	.loc	2 565 0 ; int.jl:565 @[ operators.jl:481 @[ int.jl:573 @[ /example/kernels_amdgpu.jl:25 ] ] ]
	s_cmp_gt_i32 s7, -1
	s_cselect_b64 s[8:9], -1, 0
.Ltmp6:
	.loc	2 566 0 ; int.jl:566 @[ promotion.jl:493 @[ int.jl:573 @[ /example/kernels_amdgpu.jl:25 ] ] ]
	v_cmp_ge_u64_e32 vcc, s[6:7], v[4:5]
	s_and_b64 s[6:7], s[8:9], vcc
.Ltmp7:
	.file	4 "." "/example/kernels_amdgpu.jl"
	.loc	4 25 0 ; /example/kernels_amdgpu.jl:25
	s_and_saveexec_b64 s[8:9], s[6:7]
	s_cbranch_execz .LBB0_8
; %bb.1: ; %L33
.Ltmp8:
	.loc	2 565 0 ; int.jl:565 @[ operators.jl:481 @[ int.jl:573 @[ abstractarray.jl:755 @[ abstractarray.jl:692 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_load_dwordx2 s[6:7], s[0:1], 0x48
.Ltmp9:
	.loc	2 566 0 ; int.jl:566 @[ promotion.jl:493 @[ int.jl:572 @[ abstractarray.jl:755 @[ abstractarray.jl:692 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	v_cmp_ne_u32_e32 vcc, 0, v4
.Ltmp10:
	.loc	2 565 0 ; int.jl:565 @[ operators.jl:481 @[ int.jl:573 @[ abstractarray.jl:755 @[ abstractarray.jl:692 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_waitcnt lgkmcnt(0)
	s_cmp_gt_i32 s7, -1
	s_cselect_b64 s[8:9], -1, 0
.Ltmp11:
	.loc	2 566 0 ; int.jl:566 @[ promotion.jl:493 @[ int.jl:573 @[ abstractarray.jl:755 @[ abstractarray.jl:692 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	v_cmp_ge_u64_e64 s[6:7], s[6:7], v[4:5]
.Ltmp12:
	.file	5 "." "bool.jl"
	.loc	5 40 0 ; bool.jl:40 @[ abstractarray.jl:755 @[ abstractarray.jl:692 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ]
	s_and_b64 s[6:7], s[8:9], s[6:7]
	s_and_b64 s[6:7], vcc, s[6:7]
.Ltmp13:
	.file	6 "." "abstractarray.jl"
	.loc	6 702 0 ; abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	s_and_saveexec_b64 s[8:9], s[6:7]
	s_xor_b64 s[6:7], exec, s[8:9]
	s_cbranch_execz .LBB0_7
.Ltmp14:
; %bb.2: ; %L48
	.file	7 "." "/depot/packages/LLVM/JAJT6/src/interop/pointer.jl"
	.loc	7 16 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:13 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:11 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:56 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:109 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:163 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_load_dwordx2 s[8:9], s[0:1], 0x50
.Ltmp15:
	.loc	1 11 0 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:11 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:11 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:76 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:114 @[ /example/kernels_amdgpu.jl:24 ] ] ] ]
	s_load_dword s5, s[0:1], 0x88
	s_mov_b32 s56, 2.0
	s_mov_b32 s57, 0x40400000
	s_mov_b32 s10, 4.0
.Ltmp16:
	.loc	7 16 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:13 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:11 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:56 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:109 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:163 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[0:1], v[4:5], 2, s[8:9]
	global_load_dword v0, v[0:1], off offset:-4
	s_mov_b32 s11, 0x40a00000
	s_mov_b32 s12, 0x40c00000
	s_mov_b32 s13, 0x40e00000
	s_mov_b32 s14, 0x41000000
	s_mov_b32 s15, 0x41100000
	s_mov_b32 s16, 0x41200000
	s_mov_b32 s17, 0x41300000
	s_mov_b32 s18, 0x41400000
	s_mov_b32 s19, 0x41500000
	s_mov_b32 s20, 0x41600000
	s_mov_b32 s21, 0x41700000
	s_mov_b32 s22, 0x41800000
	s_mov_b32 s23, 0x41880000
	s_mov_b32 s24, 0x41900000
	s_mov_b32 s25, 0x41980000
	s_mov_b32 s26, 0x41a00000
	s_mov_b32 s27, 0x41a80000
	s_mov_b32 s28, 0x41b00000
	s_mov_b32 s29, 0x41b80000
	s_mov_b32 s30, 0x41c00000
	s_mov_b32 s31, 0x41c80000
	s_mov_b32 s34, 0x41d00000
	s_mov_b32 s35, 0x41d80000
	s_mov_b32 s36, 0x41e00000
	s_mov_b32 s37, 0x41e80000
	s_mov_b32 s38, 0x41f00000
	s_mov_b32 s39, 0x41f80000
	s_mov_b32 s40, 0x42000000
	s_mov_b32 s41, 0x42040000
	s_mov_b32 s42, 0x42080000
	s_mov_b32 s43, 0x420c0000
	s_mov_b32 s44, 0x42100000
	s_mov_b32 s45, 0x42140000
	s_mov_b32 s46, 0x42180000
	s_mov_b32 s47, 0x421c0000
	s_mov_b32 s48, 0x42200000
	s_mov_b32 s49, 0x42240000
	s_mov_b32 s50, 0x42280000
	s_mov_b32 s51, 0x422c0000
	s_mov_b32 s52, 0x42300000
	s_mov_b32 s53, 0x42340000
	s_mov_b32 s54, 0x42380000
	s_mov_b32 s55, 0x423c0000
	s_mov_b32 s8, 0x42400000
	s_mov_b32 s9, 0x42440000
.Ltmp17:
	.loc	2 83 0 ; int.jl:83 @[ operators.jl:425 @[ range.jl:700 @[ range.jl:924 @[ /example/kernels_amdgpu.jl:28 ] ] ] ]
	s_cmp_gt_i32 s5, 0
.Ltmp18:
	.file	8 "." "float.jl"
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	s_waitcnt vmcnt(0)
	v_pk_mul_f32 v[2:3], v[0:1], s[56:57] op_sel_hi:[0,1]
.Ltmp19:
	.file	9 "." "ntuple.jl"
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	v_mov_b32_e32 v1, v2
	v_mov_b32_e32 v2, v3
.Ltmp20:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[6:7], v[0:1], s[10:11] op_sel_hi:[0,1]
	v_pk_mul_f32 v[8:9], v[0:1], s[12:13] op_sel_hi:[0,1]
	v_pk_mul_f32 v[10:11], v[0:1], s[14:15] op_sel_hi:[0,1]
	v_pk_mul_f32 v[12:13], v[0:1], s[16:17] op_sel_hi:[0,1]
	v_pk_mul_f32 v[14:15], v[0:1], s[18:19] op_sel_hi:[0,1]
	v_pk_mul_f32 v[16:17], v[0:1], s[20:21] op_sel_hi:[0,1]
	v_pk_mul_f32 v[18:19], v[0:1], s[22:23] op_sel_hi:[0,1]
	v_pk_mul_f32 v[20:21], v[0:1], s[24:25] op_sel_hi:[0,1]
	v_pk_mul_f32 v[22:23], v[0:1], s[26:27] op_sel_hi:[0,1]
	v_pk_mul_f32 v[24:25], v[0:1], s[28:29] op_sel_hi:[0,1]
	v_pk_mul_f32 v[26:27], v[0:1], s[30:31] op_sel_hi:[0,1]
	v_pk_mul_f32 v[28:29], v[0:1], s[34:35] op_sel_hi:[0,1]
	v_pk_mul_f32 v[30:31], v[0:1], s[36:37] op_sel_hi:[0,1]
	v_pk_mul_f32 v[32:33], v[0:1], s[38:39] op_sel_hi:[0,1]
	v_pk_mul_f32 v[34:35], v[0:1], s[40:41] op_sel_hi:[0,1]
	v_pk_mul_f32 v[36:37], v[0:1], s[42:43] op_sel_hi:[0,1]
	v_pk_mul_f32 v[38:39], v[0:1], s[44:45] op_sel_hi:[0,1]
	v_pk_mul_f32 v[40:41], v[0:1], s[46:47] op_sel_hi:[0,1]
	v_pk_mul_f32 v[42:43], v[0:1], s[48:49] op_sel_hi:[0,1]
	v_pk_mul_f32 v[44:45], v[0:1], s[50:51] op_sel_hi:[0,1]
	v_pk_mul_f32 v[46:47], v[0:1], s[52:53] op_sel_hi:[0,1]
	v_pk_mul_f32 v[48:49], v[0:1], s[54:55] op_sel_hi:[0,1]
.Ltmp21:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	scratch_store_dwordx3 off, v[0:2], s33
	scratch_store_dwordx4 off, v[6:9], s33 offset:12
	scratch_store_dwordx4 off, v[10:13], s33 offset:28
	scratch_store_dwordx4 off, v[14:17], s33 offset:44
	scratch_store_dwordx4 off, v[18:21], s33 offset:60
	scratch_store_dwordx4 off, v[22:25], s33 offset:76
	scratch_store_dwordx4 off, v[26:29], s33 offset:92
	scratch_store_dwordx4 off, v[30:33], s33 offset:108
	scratch_store_dwordx4 off, v[34:37], s33 offset:124
	scratch_store_dwordx4 off, v[38:41], s33 offset:140
	scratch_store_dwordx4 off, v[42:45], s33 offset:156
	scratch_store_dwordx4 off, v[46:49], s33 offset:172
.Ltmp22:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[6:7], v[0:1], s[8:9] op_sel_hi:[0,1]
	s_mov_b32 s8, 0x42480000
	s_mov_b32 s9, 0x424c0000
	v_pk_mul_f32 v[8:9], v[0:1], s[8:9] op_sel_hi:[0,1]
	s_mov_b32 s8, 0x42500000
	s_mov_b32 s9, 0x42540000
.Ltmp23:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	scratch_store_dwordx4 off, v[6:9], s33 offset:188
.Ltmp24:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_mul_f32_e32 v50, 0x42800000, v0
.Ltmp25:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	scratch_store_dword off, v50, s33 offset:252
.Ltmp26:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[6:7], v[0:1], s[8:9] op_sel_hi:[0,1]
	s_mov_b32 s8, 0x42580000
	s_mov_b32 s9, 0x425c0000
	v_pk_mul_f32 v[8:9], v[0:1], s[8:9] op_sel_hi:[0,1]
	s_mov_b32 s8, 0x42600000
	s_mov_b32 s9, 0x42640000
.Ltmp27:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	scratch_store_dwordx4 off, v[6:9], s33 offset:204
.Ltmp28:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	s_nop 1
	v_pk_mul_f32 v[6:7], v[0:1], s[8:9] op_sel_hi:[0,1]
	s_mov_b32 s8, 0x42680000
	s_mov_b32 s9, 0x426c0000
	v_pk_mul_f32 v[8:9], v[0:1], s[8:9] op_sel_hi:[0,1]
	s_mov_b32 s8, 0x42700000
	s_mov_b32 s9, 0x42740000
.Ltmp29:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	scratch_store_dwordx4 off, v[6:9], s33 offset:220
.Ltmp30:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	s_nop 1
	v_pk_mul_f32 v[6:7], v[0:1], s[8:9] op_sel_hi:[0,1]
	s_mov_b32 s8, 0x42780000
	s_mov_b32 s9, 0x427c0000
	v_pk_mul_f32 v[8:9], v[0:1], s[8:9] op_sel_hi:[0,1]
.Ltmp31:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	scratch_store_dwordx4 off, v[6:9], s33 offset:236
.Ltmp32:
	.loc	4 28 0 ; /example/kernels_amdgpu.jl:28
	s_cbranch_scc0 .LBB0_5
; %bb.3: ; %L1712.preheader
	.loc	4 0 0 is_stmt 0 ; /example/kernels_amdgpu.jl:0:0
	s_load_dwordx2 s[8:9], s[0:1], 0x70
.Ltmp33:
	.file	10 "." "range.jl"
	.loc	10 428 0 is_stmt 1 ; range.jl:428 @[ range.jl:417 @[ range.jl:5 @[ /example/kernels_amdgpu.jl:28 ] ] ]
	s_max_i32 s5, s5, 0
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[0:1], v[4:5], 2, s[8:9]
	global_load_dword v0, v[0:1], off offset:-4
.Ltmp34:
	.loc	4 30 0 ; /example/kernels_amdgpu.jl:30
	s_waitcnt vmcnt(0)
	v_add_u32_e32 v1, 1, v0
	v_mov_b32_e32 v0, 0
.LBB0_4: ; %L1712
 ; =>This Inner Loop Header: Depth=1
.Ltmp35:
	.loc	2 398 0 ; int.jl:398 @[ /example/kernels_amdgpu.jl:29 ]
	v_and_b32_e32 v2, 63, v1
.Ltmp36:
	.file	11 "." "tuple.jl"
	.loc	11 34 0 ; tuple.jl:34 @[ /example/kernels_amdgpu.jl:29 ]
	v_lshlrev_b32_e32 v2, 2, v2
.Ltmp37:
	.loc	8 492 0 ; float.jl:492 @[ /example/kernels_amdgpu.jl:29 ]
	scratch_load_dword v2, v2, s33
.Ltmp38:
	.file	12 "." "promotion.jl"
	.loc	12 641 0 ; promotion.jl:641 @[ range.jl:928 @[ /example/kernels_amdgpu.jl:30 ] ]
	s_add_i32 s5, s5, -1
	v_add_u32_e32 v1, 1, v1
	s_cmp_lg_u32 s5, 0
.Ltmp39:
	.loc	8 492 0 ; float.jl:492 @[ /example/kernels_amdgpu.jl:29 ]
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v0, v0, v2
.Ltmp40:
	.loc	4 30 0 ; /example/kernels_amdgpu.jl:30
	s_cbranch_scc1 .LBB0_4
	s_branch .LBB0_6
.LBB0_5:
	.loc	4 0 0 is_stmt 0 ; /example/kernels_amdgpu.jl:0:0
	v_mov_b32_e32 v0, 0
.LBB0_6: ; %L1780
.Ltmp41:
	.loc	7 37 0 is_stmt 1 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:37 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:37 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:33 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:31 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:61 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:142 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:168 @[ /example/kernels_amdgpu.jl:31 ] ] ] ] ] ] ]
	s_load_dwordx2 s[8:9], s[0:1], 0x30
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[4:5], 2, s[8:9]
	global_store_dword v[2:3], v0, off offset:-4
.Ltmp42:
.LBB0_7: ; %Flow9
	.loc	7 0 0 is_stmt 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:0:0
	s_andn2_saveexec_b64 s[6:7], s[6:7]
	s_cbranch_execnz .LBB0_9
.LBB0_8:
	s_endpgm
.LBB0_9: ; %L55
.Ltmp43:
	.loc	1 11 0 is_stmt 1 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:11 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:11 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:76 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:114 @[ /example/kernels_amdgpu.jl:24 ] ] ] ]
	s_load_dwordx2 s[0:1], s[0:1], 0x0
.Ltmp44:
	.loc	2 595 0 ; int.jl:595 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:36 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_lshl_b32 s2, s2, 16
	s_mov_b32 s8, 0
.Ltmp45:
	.loc	2 595 0 is_stmt 0 ; int.jl:595 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:37 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_add_i32 s3, s3, 1
.Ltmp46:
	.loc	2 580 0 is_stmt 1 ; int.jl:580 @[ int.jl:587 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:36 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_add_i32 s9, s2, 0x10000
.Ltmp47:
	.loc	3 988 0 ; boot.jl:988 @[ boot.jl:1015 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:37 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_and_b32 s3, s3, 0xffff
.Ltmp48:
	.loc	2 580 0 ; int.jl:580 @[ int.jl:587 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:37 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_mov_b32 s2, s8
.Ltmp49:
	.loc	2 580 0 is_stmt 0 ; int.jl:580 @[ int.jl:587 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:38 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_lshl_b32 s4, s4, 16
.Ltmp50:
	.loc	2 423 0 is_stmt 1 ; int.jl:423 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:39 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_or_b64 s[2:3], s[2:3], s[8:9]
.Ltmp51:
	.file	13 "." "/depot/packages/AMDGPU/emR7l/src/device/runtime.jl"
	.loc	13 7 0 ; /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:65 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_mov_b64 s[6:7], src_private_base
.Ltmp52:
	.loc	2 423 0 ; int.jl:423 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:39 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_add_i32 s2, s4, 0x10001
.Ltmp53:
	.loc	13 7 0 ; /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:65 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_waitcnt lgkmcnt(0)
	s_cmp_eq_u32 s1, s7
	s_cselect_b32 s4, 1, 0
	s_cmp_lg_u32 s4, 1
	s_mov_b64 s[4:5], -1
	s_cbranch_scc0 .LBB0_11
; %bb.10: ; %atomicrmw.global
	v_mov_b32_e32 v4, 0
	v_mov_b32_e32 v2, s2
	v_mov_b32_e32 v3, s3
	v_mov_b32_e32 v5, v4
	v_mov_b64_e32 v[0:1], s[0:1]
	buffer_wbl2 sc0 sc1
	s_waitcnt vmcnt(0)
	flat_atomic_cmpswap_x2 v[0:1], v[2:5] sc1
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_inv sc0 sc1
	s_mov_b64 s[4:5], 0
.LBB0_11: ; %Flow8
	.loc	13 0 0 is_stmt 0 ; /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:0:0
	s_and_b64 s[4:5], s[4:5], exec
	s_cselect_b32 s4, 1, 0
	s_cmp_lg_u32 s4, 1
	s_cbranch_scc1 .LBB0_13
; %bb.12: ; %atomicrmw.private
	.loc	13 7 0 is_stmt 1 ; /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:65 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_cmp_lg_u64 s[0:1], 0
	s_cselect_b32 s0, s0, -1
	scratch_load_dwordx2 v[0:1], off, s0
	v_mov_b32_e32 v2, s3
	s_waitcnt vmcnt(0)
	v_cmp_eq_u64_e32 vcc, 0, v[0:1]
	s_nop 1
	v_cndmask_b32_e32 v1, v1, v2, vcc
	v_mov_b32_e32 v2, s2
	v_cndmask_b32_e32 v0, v0, v2, vcc
	scratch_store_dwordx2 off, v[0:1], s0
.Ltmp54:
.LBB0_13: ; %atomicrmw.phi
	.file	14 "." "/depot/packages/AMDGPU/emR7l/src/device/gcn/execution_control.jl"
	.loc	14 6 0 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/execution_control.jl:6 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:66 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ]
	s_cbranch_execnz .LBB0_8
.Ltmp55:
; %bb.14: ; %atomicrmw.phi
	; divergent unreachable
	.loc	14 0 0 is_stmt 0 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/execution_control.jl:0:0
	s_endpgm
.Lfunc_end0:
	.size	_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_, .Lfunc_end0-_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 260
		.amdhsa_kernarg_size 400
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
		.amdhsa_next_free_vgpr 51
		.amdhsa_next_free_sgpr 58
		.amdhsa_accum_offset 52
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
	.file	15 "." "operators.jl"
	.file	16 "." "number.jl"
	.file	17 "." "/depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl"
	.file	18 "." "/depot/packages/AMDGPU/emR7l/src/device/exceptions.jl"
 ; -- End function
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.num_vgpr, 51
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.num_agpr, 0
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.numbered_sgpr, 58
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.num_named_barrier, 0
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.private_seg_size, 260
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.uses_vcc, 1
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.uses_flat_scratch, 0
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.has_dyn_sized_stack, 0
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.has_recursion, 0
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1416
; TotalNumSgprs: 64
; NumVgprs: 51
; NumAgprs: 0
; TotalNumVgprs: 51
; ScratchSize: 260
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 7
; VGPRBlocks: 6
; NumSGPRsForWavesPerEU: 64
; NumVGPRsForWavesPerEU: 51
; AccumOffset: 52
; Occupancy: 8
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 1
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 1
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 12
; COMPUTE_PGM_RSRC3_GFX90A:TG_SPLIT: 0
	.text
	.p2alignl 6, 3212836864
	.fill 256, 4, 3212836864
	.section	.AMDGPU.gpr_maximums,"",@progbits
	.set amdgpu.max_num_vgpr, 0
	.set amdgpu.max_num_agpr, 0
	.set amdgpu.max_num_sgpr, 0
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
 - .name: 'out::ROCDeviceArray'
 .offset: 40
 .size: 32
 .value_kind: by_value
 - .name: 'x::ROCDeviceArray'
 .offset: 72
 .size: 32
 .value_kind: by_value
 - .name: 'idx::ROCDeviceArray'
 .offset: 104
 .size: 32
 .value_kind: by_value
 - .name: 'n::Int32'
 .offset: 136
 .size: 4
 .value_kind: by_value
 - .offset: 144
 .size: 4
 .value_kind: hidden_block_count_x
 - .offset: 148
 .size: 4
 .value_kind: hidden_block_count_y
 - .offset: 152
 .size: 4
 .value_kind: hidden_block_count_z
 - .offset: 156
 .size: 2
 .value_kind: hidden_group_size_x
 - .offset: 158
 .size: 2
 .value_kind: hidden_group_size_y
 - .offset: 160
 .size: 2
 .value_kind: hidden_group_size_z
 - .offset: 162
 .size: 2
 .value_kind: hidden_remainder_x
 - .offset: 164
 .size: 2
 .value_kind: hidden_remainder_y
 - .offset: 166
 .size: 2
 .value_kind: hidden_remainder_z
 - .offset: 184
 .size: 8
 .value_kind: hidden_global_offset_x
 - .offset: 192
 .size: 8
 .value_kind: hidden_global_offset_y
 - .offset: 200
 .size: 8
 .value_kind: hidden_global_offset_z
 - .offset: 208
 .size: 2
 .value_kind: hidden_grid_dims
 .group_segment_fixed_size: 0
 .kernarg_segment_align: 8
 .kernarg_segment_size: 400
 .language: OpenCL C
 .language_version:
 - 2
 - 0
 .max_flat_workgroup_size: 256
 .name: _Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_
 .private_segment_fixed_size: 260
 .sgpr_count: 64
 .sgpr_spill_count: 0
 .symbol: _Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.kd
 .uses_dynamic_stack: false
 .vgpr_count: 51
 .vgpr_spill_count: 0
 .wavefront_size: 64
amdhsa.target: amdgcn-amd-amdhsa-unknown-gfx942
amdhsa.version:
 - 1
 - 2
...

	.end_amdgpu_metadata
