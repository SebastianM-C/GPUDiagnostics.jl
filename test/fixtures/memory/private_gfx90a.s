	.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx90a"
	.amdhsa_code_object_version 6
	.text
	.globl	_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_ ; -- Begin function _Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_
	.p2align	8
	.type	_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_,@function
_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_: ; @_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_
.Lfunc_begin0:
	.file	1 "." "/example/kernels_amdgpu.jl"
	.loc	1 23 0 ; /example/kernels_amdgpu.jl:23:0
	.cfi_sections .debug_frame
	.cfi_startproc
; %bb.0: ; %conversion
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	s_add_u32 s0, s0, s9
.Ltmp0:
	.file	2 "." "/depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl"
	.loc	2 29 0 prologue_end ; /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:29 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:29 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:84 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:122 @[ /example/kernels_amdgpu.jl:24 ] ] ] ]
	s_load_dword s9, s[4:5], 0x9c
.Ltmp1:
	.file	3 "." "int.jl"
	.loc	3 565 0 ; int.jl:565 @[ operators.jl:481 @[ int.jl:573 @[ /example/kernels_amdgpu.jl:25 ] ] ]
	s_load_dwordx2 s[10:11], s[4:5], 0x38
	s_addc_u32 s1, s1, 0
.Ltmp2:
	.file	4 "." "boot.jl"
	.loc	4 989 0 ; boot.jl:989 @[ boot.jl:1015 @[ number.jl:7 @[ promotion.jl:379 @[ promotion.jl:404 @[ promotion.jl:493 @[ int.jl:573 @[ /example/kernels_amdgpu.jl:25 ] ] ] ] ] ] ]
	v_mov_b32_e32 v1, 0
	s_mov_b32 s33, 0
.Ltmp3:
	.loc	2 29 0 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:29 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:29 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:84 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:122 @[ /example/kernels_amdgpu.jl:24 ] ] ] ]
	s_waitcnt lgkmcnt(0)
	s_and_b32 s9, s9, 0xffff
.Ltmp4:
	.loc	3 88 0 ; int.jl:88 @[ /example/kernels_amdgpu.jl:24 ]
	s_mul_i32 s9, s6, s9
.Ltmp5:
	.loc	3 87 0 ; int.jl:87 @[ /example/kernels_amdgpu.jl:24 ]
	v_add3_u32 v0, v0, s9, 1
.Ltmp6:
	.loc	3 565 0 ; int.jl:565 @[ operators.jl:481 @[ int.jl:573 @[ /example/kernels_amdgpu.jl:25 ] ] ]
	s_cmp_gt_i32 s11, -1
	s_cselect_b64 s[12:13], -1, 0
.Ltmp7:
	.loc	3 566 0 ; int.jl:566 @[ promotion.jl:493 @[ int.jl:573 @[ /example/kernels_amdgpu.jl:25 ] ] ]
	v_cmp_ge_u64_e32 vcc, s[10:11], v[0:1]
	s_and_b64 s[10:11], s[12:13], vcc
.Ltmp8:
	.loc	1 25 0 ; /example/kernels_amdgpu.jl:25
	s_and_saveexec_b64 s[12:13], s[10:11]
	s_cbranch_execz .LBB0_8
; %bb.1: ; %L33
.Ltmp9:
	.loc	3 565 0 ; int.jl:565 @[ operators.jl:481 @[ int.jl:573 @[ abstractarray.jl:755 @[ abstractarray.jl:692 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_load_dwordx2 s[10:11], s[4:5], 0x48
.Ltmp10:
	.loc	3 566 0 ; int.jl:566 @[ promotion.jl:493 @[ int.jl:572 @[ abstractarray.jl:755 @[ abstractarray.jl:692 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	v_cmp_ne_u32_e32 vcc, 0, v0
.Ltmp11:
	.loc	3 565 0 ; int.jl:565 @[ operators.jl:481 @[ int.jl:573 @[ abstractarray.jl:755 @[ abstractarray.jl:692 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_waitcnt lgkmcnt(0)
	s_cmp_gt_i32 s11, -1
	s_cselect_b64 s[12:13], -1, 0
.Ltmp12:
	.loc	3 566 0 ; int.jl:566 @[ promotion.jl:493 @[ int.jl:573 @[ abstractarray.jl:755 @[ abstractarray.jl:692 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	v_cmp_ge_u64_e64 s[10:11], s[10:11], v[0:1]
.Ltmp13:
	.file	5 "." "bool.jl"
	.loc	5 40 0 ; bool.jl:40 @[ abstractarray.jl:755 @[ abstractarray.jl:692 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ]
	s_and_b64 s[10:11], s[12:13], s[10:11]
	s_and_b64 s[10:11], vcc, s[10:11]
.Ltmp14:
	.file	6 "." "abstractarray.jl"
	.loc	6 702 0 ; abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	s_and_saveexec_b64 s[12:13], s[10:11]
	s_xor_b64 s[10:11], exec, s[12:13]
	s_cbranch_execz .LBB0_7
.Ltmp15:
; %bb.2: ; %L48
	.file	7 "." "/depot/packages/LLVM/JAJT6/src/interop/pointer.jl"
	.loc	7 16 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:13 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:11 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:56 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:109 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:163 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_load_dwordx2 s[12:13], s[4:5], 0x50
.Ltmp16:
	.loc	2 11 0 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:11 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:11 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:76 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:114 @[ /example/kernels_amdgpu.jl:24 ] ] ] ]
	s_load_dword s9, s[4:5], 0x88
.Ltmp17:
	.loc	7 16 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:13 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:11 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:56 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:109 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:163 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	v_lshlrev_b64 v[0:1], 2, v[0:1]
	s_mov_b32 s14, 2.0
	s_mov_b32 s15, 0x40400000
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v3, s13
	v_add_co_u32_e32 v2, vcc, s12, v0
	v_addc_co_u32_e32 v3, vcc, v3, v1, vcc
	global_load_dword v2, v[2:3], off offset:-4
	s_mov_b32 s12, 0x42000000
	s_mov_b32 s13, 0x42040000
	s_mov_b32 s16, 4.0
	s_mov_b32 s17, 0x40a00000
	s_mov_b32 s18, 0x40c00000
	s_mov_b32 s19, 0x40e00000
	s_mov_b32 s20, 0x41000000
	s_mov_b32 s21, 0x41100000
	s_mov_b32 s22, 0x41200000
	s_mov_b32 s23, 0x41300000
	s_mov_b32 s24, 0x41400000
	s_mov_b32 s25, 0x41500000
	s_mov_b32 s26, 0x41600000
	s_mov_b32 s27, 0x41700000
	s_mov_b32 s28, 0x41800000
	s_mov_b32 s29, 0x41880000
	s_mov_b32 s30, 0x41900000
	s_mov_b32 s31, 0x41980000
	s_mov_b32 s34, 0x41a00000
	s_mov_b32 s35, 0x41a80000
	s_mov_b32 s36, 0x41b00000
	s_mov_b32 s37, 0x41b80000
	s_mov_b32 s38, 0x41c00000
	s_mov_b32 s39, 0x41c80000
	s_mov_b32 s40, 0x41d00000
	s_mov_b32 s41, 0x41d80000
	s_mov_b32 s42, 0x41e00000
	s_mov_b32 s43, 0x41e80000
	s_mov_b32 s44, 0x41f00000
	s_mov_b32 s45, 0x41f80000
.Ltmp18:
	.loc	3 83 0 ; int.jl:83 @[ operators.jl:425 @[ range.jl:700 @[ range.jl:924 @[ /example/kernels_amdgpu.jl:28 ] ] ] ]
	s_cmp_gt_i32 s9, 0
.Ltmp19:
	.file	8 "." "float.jl"
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	s_waitcnt vmcnt(0)
	v_pk_mul_f32 v[4:5], v[2:3], s[14:15] op_sel_hi:[0,1]
	v_pk_mul_f32 v[34:35], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42080000
	s_mov_b32 s13, 0x420c0000
.Ltmp20:
	.file	9 "." "ntuple.jl"
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v2, off, s[0:3], s33
.Ltmp21:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[6:7], v[2:3], s[16:17] op_sel_hi:[0,1]
	v_pk_mul_f32 v[8:9], v[2:3], s[18:19] op_sel_hi:[0,1]
	v_pk_mul_f32 v[10:11], v[2:3], s[20:21] op_sel_hi:[0,1]
	v_pk_mul_f32 v[12:13], v[2:3], s[22:23] op_sel_hi:[0,1]
	v_pk_mul_f32 v[14:15], v[2:3], s[24:25] op_sel_hi:[0,1]
	v_pk_mul_f32 v[16:17], v[2:3], s[26:27] op_sel_hi:[0,1]
	v_pk_mul_f32 v[18:19], v[2:3], s[28:29] op_sel_hi:[0,1]
	v_pk_mul_f32 v[20:21], v[2:3], s[30:31] op_sel_hi:[0,1]
	v_pk_mul_f32 v[22:23], v[2:3], s[34:35] op_sel_hi:[0,1]
	v_pk_mul_f32 v[24:25], v[2:3], s[36:37] op_sel_hi:[0,1]
	v_pk_mul_f32 v[26:27], v[2:3], s[38:39] op_sel_hi:[0,1]
	v_pk_mul_f32 v[28:29], v[2:3], s[40:41] op_sel_hi:[0,1]
	v_pk_mul_f32 v[30:31], v[2:3], s[42:43] op_sel_hi:[0,1]
	v_pk_mul_f32 v[32:33], v[2:3], s[44:45] op_sel_hi:[0,1]
.Ltmp22:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:8
	buffer_store_dword v4, off, s[0:3], s33 offset:4
	buffer_store_dword v7, off, s[0:3], s33 offset:16
	buffer_store_dword v6, off, s[0:3], s33 offset:12
	buffer_store_dword v9, off, s[0:3], s33 offset:24
	buffer_store_dword v8, off, s[0:3], s33 offset:20
	buffer_store_dword v11, off, s[0:3], s33 offset:32
	buffer_store_dword v10, off, s[0:3], s33 offset:28
	buffer_store_dword v13, off, s[0:3], s33 offset:40
	buffer_store_dword v12, off, s[0:3], s33 offset:36
	buffer_store_dword v15, off, s[0:3], s33 offset:48
	buffer_store_dword v14, off, s[0:3], s33 offset:44
	buffer_store_dword v17, off, s[0:3], s33 offset:56
	buffer_store_dword v16, off, s[0:3], s33 offset:52
	buffer_store_dword v19, off, s[0:3], s33 offset:64
	buffer_store_dword v18, off, s[0:3], s33 offset:60
	buffer_store_dword v21, off, s[0:3], s33 offset:72
	buffer_store_dword v20, off, s[0:3], s33 offset:68
	buffer_store_dword v23, off, s[0:3], s33 offset:80
	buffer_store_dword v22, off, s[0:3], s33 offset:76
	buffer_store_dword v25, off, s[0:3], s33 offset:88
	buffer_store_dword v24, off, s[0:3], s33 offset:84
	buffer_store_dword v27, off, s[0:3], s33 offset:96
	buffer_store_dword v26, off, s[0:3], s33 offset:92
	buffer_store_dword v29, off, s[0:3], s33 offset:104
	buffer_store_dword v28, off, s[0:3], s33 offset:100
	buffer_store_dword v31, off, s[0:3], s33 offset:112
	buffer_store_dword v30, off, s[0:3], s33 offset:108
	buffer_store_dword v33, off, s[0:3], s33 offset:120
	buffer_store_dword v32, off, s[0:3], s33 offset:116
	buffer_store_dword v35, off, s[0:3], s33 offset:128
	buffer_store_dword v34, off, s[0:3], s33 offset:124
.Ltmp23:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42100000
	s_mov_b32 s13, 0x42140000
.Ltmp24:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:136
	buffer_store_dword v4, off, s[0:3], s33 offset:132
.Ltmp25:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42180000
	s_mov_b32 s13, 0x421c0000
.Ltmp26:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:144
	buffer_store_dword v4, off, s[0:3], s33 offset:140
.Ltmp27:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42200000
	s_mov_b32 s13, 0x42240000
.Ltmp28:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:152
	buffer_store_dword v4, off, s[0:3], s33 offset:148
.Ltmp29:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42280000
	s_mov_b32 s13, 0x422c0000
.Ltmp30:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:160
	buffer_store_dword v4, off, s[0:3], s33 offset:156
.Ltmp31:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42300000
	s_mov_b32 s13, 0x42340000
.Ltmp32:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:168
	buffer_store_dword v4, off, s[0:3], s33 offset:164
.Ltmp33:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42380000
	s_mov_b32 s13, 0x423c0000
.Ltmp34:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:176
	buffer_store_dword v4, off, s[0:3], s33 offset:172
.Ltmp35:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42400000
	s_mov_b32 s13, 0x42440000
.Ltmp36:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:184
	buffer_store_dword v4, off, s[0:3], s33 offset:180
.Ltmp37:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42480000
	s_mov_b32 s13, 0x424c0000
.Ltmp38:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:192
	buffer_store_dword v4, off, s[0:3], s33 offset:188
.Ltmp39:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42500000
	s_mov_b32 s13, 0x42540000
.Ltmp40:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:200
	buffer_store_dword v4, off, s[0:3], s33 offset:196
.Ltmp41:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42580000
	s_mov_b32 s13, 0x425c0000
.Ltmp42:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:208
	buffer_store_dword v4, off, s[0:3], s33 offset:204
.Ltmp43:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42600000
	s_mov_b32 s13, 0x42640000
.Ltmp44:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:216
	buffer_store_dword v4, off, s[0:3], s33 offset:212
.Ltmp45:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42680000
	s_mov_b32 s13, 0x426c0000
.Ltmp46:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:224
	buffer_store_dword v4, off, s[0:3], s33 offset:220
.Ltmp47:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42700000
	s_mov_b32 s13, 0x42740000
.Ltmp48:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:232
	buffer_store_dword v4, off, s[0:3], s33 offset:228
.Ltmp49:
	.loc	8 494 0 ; float.jl:494 @[ promotion.jl:434 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ]
	v_pk_mul_f32 v[4:5], v[2:3], s[12:13] op_sel_hi:[0,1]
	s_mov_b32 s12, 0x42780000
	s_mov_b32 s13, 0x427c0000
	v_mul_f32_e32 v36, 0x42800000, v2
	v_pk_mul_f32 v[2:3], v[2:3], s[12:13] op_sel_hi:[0,1]
.Ltmp50:
	.loc	9 68 0 ; ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ]
	buffer_store_dword v5, off, s[0:3], s33 offset:240
	buffer_store_dword v4, off, s[0:3], s33 offset:236
	buffer_store_dword v3, off, s[0:3], s33 offset:248
	buffer_store_dword v2, off, s[0:3], s33 offset:244
	buffer_store_dword v36, off, s[0:3], s33 offset:252
.Ltmp51:
	.loc	1 28 0 ; /example/kernels_amdgpu.jl:28
	s_cbranch_scc0 .LBB0_5
; %bb.3: ; %L1712.preheader
	.loc	1 0 0 is_stmt 0 ; /example/kernels_amdgpu.jl:0:0
	s_load_dwordx2 s[12:13], s[4:5], 0x70
.Ltmp52:
	.file	10 "." "range.jl"
	.loc	10 428 0 is_stmt 1 ; range.jl:428 @[ range.jl:417 @[ range.jl:5 @[ /example/kernels_amdgpu.jl:28 ] ] ]
	s_max_i32 s9, s9, 0
	v_mov_b32_e32 v4, 0
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v3, s13
	v_add_co_u32_e32 v2, vcc, s12, v0
	v_addc_co_u32_e32 v3, vcc, v3, v1, vcc
	global_load_dword v3, v[2:3], off offset:-4
	v_mov_b32_e32 v2, 0
.Ltmp53:
	.loc	1 30 0 ; /example/kernels_amdgpu.jl:30
	s_waitcnt vmcnt(0)
	v_add_u32_e32 v3, 1, v3
.LBB0_4: ; %L1712
 ; =>This Inner Loop Header: Depth=1
.Ltmp54:
	.loc	3 398 0 ; int.jl:398 @[ /example/kernels_amdgpu.jl:29 ]
	v_and_b32_e32 v5, 63, v3
.Ltmp55:
	.file	11 "." "tuple.jl"
	.loc	11 34 0 ; tuple.jl:34 @[ /example/kernels_amdgpu.jl:29 ]
	v_lshl_add_u32 v5, v5, 2, v4
.Ltmp56:
	.loc	8 492 0 ; float.jl:492 @[ /example/kernels_amdgpu.jl:29 ]
	buffer_load_dword v5, v5, s[0:3], 0 offen
.Ltmp57:
	.file	12 "." "promotion.jl"
	.loc	12 641 0 ; promotion.jl:641 @[ range.jl:928 @[ /example/kernels_amdgpu.jl:30 ] ]
	s_add_i32 s9, s9, -1
	v_add_u32_e32 v3, 1, v3
	s_cmp_lg_u32 s9, 0
.Ltmp58:
	.loc	8 492 0 ; float.jl:492 @[ /example/kernels_amdgpu.jl:29 ]
	s_waitcnt vmcnt(0)
	v_add_f32_e32 v2, v2, v5
.Ltmp59:
	.loc	1 30 0 ; /example/kernels_amdgpu.jl:30
	s_cbranch_scc1 .LBB0_4
	s_branch .LBB0_6
.LBB0_5:
	.loc	1 0 0 is_stmt 0 ; /example/kernels_amdgpu.jl:0:0
	v_mov_b32_e32 v2, 0
.LBB0_6: ; %L1780
.Ltmp60:
	.loc	7 37 0 is_stmt 1 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:37 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:37 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:33 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:31 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:61 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:142 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:168 @[ /example/kernels_amdgpu.jl:31 ] ] ] ] ] ] ]
	s_load_dwordx2 s[12:13], s[4:5], 0x30
	s_waitcnt lgkmcnt(0)
	v_mov_b32_e32 v3, s13
	v_add_co_u32_e32 v0, vcc, s12, v0
	v_addc_co_u32_e32 v1, vcc, v3, v1, vcc
	global_store_dword v[0:1], v2, off offset:-4
.Ltmp61:
.LBB0_7: ; %Flow9
	.loc	7 0 0 is_stmt 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:0:0
	s_andn2_saveexec_b64 s[10:11], s[10:11]
	s_cbranch_execnz .LBB0_9
.LBB0_8:
	s_endpgm
.LBB0_9: ; %L55
.Ltmp62:
	.loc	2 11 0 is_stmt 1 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:11 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:11 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:76 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:114 @[ /example/kernels_amdgpu.jl:24 ] ] ] ]
	s_load_dwordx2 s[4:5], s[4:5], 0x0
.Ltmp63:
	.loc	3 595 0 ; int.jl:595 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:36 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_lshl_b32 s6, s6, 16
	s_mov_b32 s12, 0
.Ltmp64:
	.loc	3 595 0 is_stmt 0 ; int.jl:595 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:37 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_add_i32 s7, s7, 1
.Ltmp65:
	.loc	3 580 0 is_stmt 1 ; int.jl:580 @[ int.jl:587 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:36 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_add_i32 s13, s6, 0x10000
.Ltmp66:
	.loc	4 988 0 ; boot.jl:988 @[ boot.jl:1015 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:37 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_and_b32 s7, s7, 0xffff
.Ltmp67:
	.loc	3 580 0 ; int.jl:580 @[ int.jl:587 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:37 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_mov_b32 s6, s12
.Ltmp68:
	.loc	3 580 0 is_stmt 0 ; int.jl:580 @[ int.jl:587 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:38 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ] ]
	s_lshl_b32 s8, s8, 16
.Ltmp69:
	.loc	3 423 0 is_stmt 1 ; int.jl:423 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:39 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_or_b64 s[6:7], s[6:7], s[12:13]
.Ltmp70:
	.file	13 "." "/depot/packages/AMDGPU/emR7l/src/device/runtime.jl"
	.loc	13 7 0 ; /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:65 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_mov_b64 s[10:11], src_private_base
.Ltmp71:
	.loc	3 423 0 ; int.jl:423 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:39 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:62 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_add_i32 s6, s8, 0x10001
.Ltmp72:
	.loc	13 7 0 ; /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:65 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_waitcnt lgkmcnt(0)
	s_cmp_eq_u32 s5, s11
	s_cselect_b32 s8, 1, 0
	s_cmp_lg_u32 s8, 1
	s_mov_b64 s[8:9], -1
	s_cbranch_scc0 .LBB0_11
; %bb.10: ; %atomicrmw.global
	v_mov_b32_e32 v4, 0
	v_mov_b32_e32 v2, s6
	v_mov_b32_e32 v3, s7
	v_mov_b32_e32 v5, v4
	v_pk_mov_b32 v[0:1], s[4:5], s[4:5] op_sel:[0,1]
	buffer_wbl2
	s_waitcnt vmcnt(0)
	flat_atomic_cmpswap_x2 v[0:1], v[2:5]
	s_waitcnt vmcnt(0) lgkmcnt(0)
	buffer_invl2
	buffer_wbinvl1_vol
	s_mov_b64 s[8:9], 0
.LBB0_11: ; %Flow8
	.loc	13 0 0 is_stmt 0 ; /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:0:0
	s_and_b64 s[8:9], s[8:9], exec
	s_cselect_b32 s8, 1, 0
	s_cmp_lg_u32 s8, 1
	s_cbranch_scc1 .LBB0_13
; %bb.12: ; %atomicrmw.private
	.loc	13 7 0 is_stmt 1 ; /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:7 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:65 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ] ]
	s_cmp_lg_u64 s[4:5], 0
	s_cselect_b32 s4, s4, -1
	v_mov_b32_e32 v2, s4
	buffer_load_dword v0, v2, s[0:3], 0 offen
	buffer_load_dword v1, v2, s[0:3], 0 offen offset:4
	v_mov_b32_e32 v4, s6
	v_mov_b32_e32 v3, s7
	s_waitcnt vmcnt(0)
	v_cmp_eq_u64_e32 vcc, 0, v[0:1]
	v_cndmask_b32_e32 v0, v0, v4, vcc
	v_cndmask_b32_e32 v1, v1, v3, vcc
	buffer_store_dword v0, v2, s[0:3], 0 offen
	buffer_store_dword v1, v2, s[0:3], 0 offen offset:4
.Ltmp73:
.LBB0_13: ; %atomicrmw.phi
	.file	14 "." "/depot/packages/AMDGPU/emR7l/src/device/gcn/execution_control.jl"
	.loc	14 6 0 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/execution_control.jl:6 @[ /depot/packages/AMDGPU/emR7l/src/device/exceptions.jl:66 @[ /depot/packages/AMDGPU/emR7l/src/device/runtime.jl:58 @[ abstractarray.jl:702 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:162 @[ /example/kernels_amdgpu.jl:26 @[ ntuple.jl:68 @[ ntuple.jl:65 @[ /example/kernels_amdgpu.jl:26 ] ] ] ] ] ] ] ]
	s_cbranch_execnz .LBB0_8
.Ltmp74:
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
		.amdhsa_user_sgpr_count 6
		.amdhsa_user_sgpr_private_segment_buffer 1
		.amdhsa_user_sgpr_dispatch_ptr 0
		.amdhsa_user_sgpr_queue_ptr 0
		.amdhsa_user_sgpr_kernarg_segment_ptr 1
		.amdhsa_user_sgpr_dispatch_id 0
		.amdhsa_user_sgpr_flat_scratch_init 0
		.amdhsa_user_sgpr_kernarg_preload_length 0
		.amdhsa_user_sgpr_kernarg_preload_offset 0
		.amdhsa_user_sgpr_private_segment_size 0
		.amdhsa_uses_dynamic_stack 0
		.amdhsa_system_sgpr_private_segment_wavefront_offset 1
		.amdhsa_system_sgpr_workgroup_id_x 1
		.amdhsa_system_sgpr_workgroup_id_y 1
		.amdhsa_system_sgpr_workgroup_id_z 1
		.amdhsa_system_sgpr_workgroup_info 0
		.amdhsa_system_vgpr_workitem_id 0
		.amdhsa_next_free_vgpr 37
		.amdhsa_next_free_sgpr 46
		.amdhsa_accum_offset 40
		.amdhsa_reserve_vcc 1
		.amdhsa_reserve_flat_scratch 0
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
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.num_vgpr, 37
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.num_agpr, 0
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.numbered_sgpr, 46
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.num_named_barrier, 0
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.private_seg_size, 260
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.uses_vcc, 1
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.uses_flat_scratch, 0
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.has_dyn_sized_stack, 0
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.has_recursion, 0
	.set .L_Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 1840
; TotalNumSgprs: 50
; NumVgprs: 37
; NumAgprs: 0
; TotalNumVgprs: 37
; ScratchSize: 260
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 6
; VGPRBlocks: 4
; NumSGPRsForWavesPerEU: 50
; NumVGPRsForWavesPerEU: 37
; AccumOffset: 40
; Occupancy: 8
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 1
; COMPUTE_PGM_RSRC2:USER_SGPR: 6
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
 .sgpr_count: 50
 .sgpr_spill_count: 0
 .symbol: _Z9k_private14ROCDeviceArrayI7Float32Li1ELi1EES1_S_I5Int32Li1ELi1EES2_.kd
 .uses_dynamic_stack: false
 .vgpr_count: 37
 .vgpr_spill_count: 0
 .wavefront_size: 64
amdhsa.target: amdgcn-amd-amdhsa-unknown-gfx90a
amdhsa.version:
 - 1
 - 2
...

	.end_amdgpu_metadata
