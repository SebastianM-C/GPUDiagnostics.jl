	.amdgcn_target "amdgcn-amd-amdhsa-unknown-gfx942"
	.amdhsa_code_object_version 6
	.text
	.globl	_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32 ; -- Begin function _Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32
	.p2align	8
	.type	_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32,@function
_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32: ; @_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32
.Lfunc_begin0:
	.cfi_sections .debug_frame
	.cfi_startproc
; %bb.0: ; %conversion
	.cfi_escape 0x0f, 0x04, 0x30, 0x36, 0xe9, 0x02 ; CFA is 0 in private_wave aspace
	.cfi_undefined 16
	.file	1 "." "/depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl"
	.loc	1 29 0 prologue_end ; /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:29 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:29 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:84 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:122 @[ /example/kernels_amdgpu.jl:6 ] ] ] ]
	s_load_dword s3, s[0:1], 0x7c
.Ltmp0:
	.file	2 "." "int.jl"
	.loc	2 565 0 ; int.jl:565 @[ operators.jl:481 @[ int.jl:573 @[ /example/kernels_amdgpu.jl:7 ] ] ]
	s_load_dwordx2 s[4:5], s[0:1], 0x38
.Ltmp1:
	.file	3 "." "boot.jl"
	.loc	3 989 0 ; boot.jl:989 @[ boot.jl:1015 @[ number.jl:7 @[ promotion.jl:379 @[ promotion.jl:404 @[ promotion.jl:493 @[ int.jl:573 @[ /example/kernels_amdgpu.jl:7 ] ] ] ] ] ] ]
	v_mov_b32_e32 v1, 0
	s_mov_b32 s33, 0
.Ltmp2:
	.loc	1 29 0 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:29 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:29 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:84 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:122 @[ /example/kernels_amdgpu.jl:6 ] ] ] ]
	s_waitcnt lgkmcnt(0)
	s_and_b32 s3, s3, 0xffff
.Ltmp3:
	.loc	2 88 0 ; int.jl:88 @[ /example/kernels_amdgpu.jl:6 ]
	s_mul_i32 s2, s2, s3
.Ltmp4:
	.loc	2 565 0 ; int.jl:565 @[ operators.jl:481 @[ int.jl:573 @[ /example/kernels_amdgpu.jl:7 ] ] ]
	s_cmp_gt_i32 s5, -1
.Ltmp5:
	.loc	2 87 0 ; int.jl:87 @[ /example/kernels_amdgpu.jl:6 ]
	v_add3_u32 v0, v0, s2, 1
.Ltmp6:
	.loc	2 565 0 ; int.jl:565 @[ operators.jl:481 @[ int.jl:573 @[ /example/kernels_amdgpu.jl:7 ] ] ]
	s_cselect_b64 s[2:3], -1, 0
.Ltmp7:
	.loc	2 566 0 ; int.jl:566 @[ promotion.jl:493 @[ int.jl:573 @[ /example/kernels_amdgpu.jl:7 ] ] ]
	v_cmp_ge_u64_e32 vcc, s[4:5], v[0:1]
	s_and_b64 s[2:3], s[2:3], vcc
.Ltmp8:
	.file	4 "." "/example/kernels_amdgpu.jl"
	.loc	4 7 0 ; /example/kernels_amdgpu.jl:7
	s_and_saveexec_b64 s[4:5], s[2:3]
	s_cbranch_execz .LBB0_7
; %bb.1: ; %L51
.Ltmp9:
	.file	5 "." "/depot/packages/LLVM/JAJT6/src/interop/pointer.jl"
	.loc	5 16 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:13 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:11 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:56 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:109 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:163 @[ /example/kernels_amdgpu.jl:8 ] ] ] ] ] ] ]
	s_load_dwordx2 s[2:3], s[0:1], 0x50
.Ltmp10:
	.loc	1 11 0 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:11 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:11 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:76 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/indexing.jl:114 @[ /example/kernels_amdgpu.jl:6 ] ] ] ]
	s_load_dword s12, s[0:1], 0x68
	scratch_store_dwordx2 off, v[0:1], s33 offset:632 ; 8-byte Folded Spill
	s_mov_b32 s5, 0x3fb99999
	s_mov_b32 s4, 0x9999999a
.Ltmp11:
	.loc	5 16 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:16 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:13 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:11 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:56 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:109 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:163 @[ /example/kernels_amdgpu.jl:8 ] ] ] ] ] ] ]
	s_waitcnt lgkmcnt(0)
	v_lshl_add_u64 v[0:1], v[0:1], 3, s[2:3]
	global_load_dwordx2 v[48:49], v[0:1], off offset:-8
	s_mov_b32 s3, 0x3fd33333
	s_mov_b32 s2, 0x33333334
	s_mov_b32 s7, 0x3feccccc
	s_mov_b32 s6, 0xcccccccd
	s_mov_b32 s10, 0
	s_mov_b32 s11, 0x3ff80000
	s_mov_b32 s9, 0x3fe66666
	s_mov_b32 s8, 0x66666667
	s_mov_b32 s14, 0
	s_mov_b32 s15, 0x40120000
.Ltmp12:
	.loc	2 83 0 ; int.jl:83 @[ operators.jl:425 @[ range.jl:700 @[ range.jl:924 @[ /example/kernels_amdgpu.jl:9 ] ] ] ]
	s_cmp_lt_i32 s12, 1
.Ltmp13:
	.file	6 "." "float.jl"
	.loc	6 494 0 ; float.jl:494 @[ /example/kernels_amdgpu.jl:8 ]
	s_waitcnt vmcnt(0)
	v_mul_f64 v[6:7], v[48:49], s[4:5]
	s_mov_b32 s5, 0x3fc99999
	v_mul_f64 v[0:1], v[48:49], s[4:5]
	scratch_store_dwordx2 off, v[0:1], s33 offset:648 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[2:3]
	s_mov_b32 s5, 0x3fd99999
	v_accvgpr_write_b32 a43, v1
	v_accvgpr_write_b32 a42, v0
	v_mul_f64 v[0:1], v[48:49], s[4:5]
	v_accvgpr_write_b32 a7, v1
	v_accvgpr_write_b32 a6, v0
	v_mul_f64 v[0:1], v[48:49], 0.5
	s_mov_b32 s3, 0x3fe33333
	v_accvgpr_write_b32 a41, v1
	v_accvgpr_write_b32 a40, v0
	v_mul_f64 v[0:1], v[48:49], s[2:3]
	s_mov_b32 s5, 0x3fe99999
	v_accvgpr_write_b32 a45, v1
	v_accvgpr_write_b32 a44, v0
	v_mul_f64 v[0:1], v[48:49], s[4:5]
	scratch_store_dwordx2 off, v[0:1], s33 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[6:7]
	s_mov_b32 s5, 0x3ff19999
	scratch_store_dwordx2 off, v[0:1], s33 offset:640 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[4:5]
	s_mov_b32 s7, 0x3ff4cccc
	scratch_store_dwordx2 off, v[0:1], s33 offset:8 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[6:7]
	s_mov_b32 s3, 0x3ff33333
	scratch_store_dwordx2 off, v[0:1], s33 offset:16 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[10:11]
	s_mov_b32 s5, 0x3ff99999
	v_mul_f64 v[22:23], v[48:49], s[2:3]
	scratch_store_dwordx2 off, v[0:1], s33 offset:32 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[4:5]
	s_mov_b32 s3, 0x3ffb3333
	v_mul_f64 v[60:61], v[48:49], s[8:9]
	s_mov_b32 s9, 0x3ff66666
	scratch_store_dwordx2 off, v[0:1], s33 offset:40 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[2:3]
	s_mov_b32 s7, 0x3ffccccc
	v_mul_f64 v[62:63], v[48:49], s[8:9]
	scratch_store_dwordx2 off, v[0:1], s33 offset:24 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[6:7]
	s_mov_b32 s9, 0x3ffe6666
	scratch_store_dwordx2 off, v[0:1], s33 offset:48 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[8:9]
	scratch_store_dwordx2 off, v[0:1], s33 offset:56 ; 8-byte Folded Spill
	v_add_f64 v[0:1], v[48:49], v[48:49]
	s_mov_b32 s7, 0x4000cccc
	scratch_store_dwordx2 off, v[0:1], s33 offset:120 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[6:7]
	s_mov_b32 s5, 0x40019999
	scratch_store_dwordx2 off, v[0:1], s33 offset:64 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[4:5]
	s_mov_b32 s9, 0x40026666
	scratch_store_dwordx2 off, v[0:1], s33 offset:72 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[8:9]
	s_mov_b32 s3, 0x40033333
	scratch_store_dwordx2 off, v[0:1], s33 offset:80 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[2:3]
	s_mov_b32 s10, 0
	s_mov_b32 s11, 0x40040000
	scratch_store_dwordx2 off, v[0:1], s33 offset:88 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[10:11]
	s_mov_b32 s7, 0x4004cccc
	scratch_store_dwordx2 off, v[0:1], s33 offset:96 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[6:7]
	s_mov_b32 s5, 0x40059999
	scratch_store_dwordx2 off, v[0:1], s33 offset:104 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[4:5]
	s_mov_b32 s9, 0x40066666
	scratch_store_dwordx2 off, v[0:1], s33 offset:112 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[8:9]
	s_mov_b32 s3, 0x40073333
	s_mov_b32 s9, 0x400a6666
	v_mul_f64 v[8:9], v[48:49], s[2:3]
	s_mov_b32 s7, 0x4008cccc
	v_mul_f64 v[58:59], v[48:49], s[8:9]
	s_mov_b32 s3, 0x400b3333
	s_mov_b32 s9, 0x400e6666
	v_accvgpr_write_b32 a13, v1
	v_accvgpr_write_b32 a12, v0
	v_mul_f64 v[32:33], v[48:49], s[6:7]
	s_mov_b32 s5, 0x40099999
	v_mul_f64 v[0:1], v[48:49], s[2:3]
	s_mov_b32 s7, 0x400ccccc
	v_mul_f64 v[4:5], v[48:49], s[8:9]
	v_mul_f64 v[24:25], v[48:49], s[4:5]
	scratch_store_dwordx2 off, v[0:1], s33 offset:280 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[6:7]
	s_mov_b32 s5, 0x400d9999
	scratch_store_dwordx2 off, v[4:5], s33 offset:296 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], 4.0
	s_mov_b32 s7, 0x4010cccc
	scratch_store_dwordx2 off, v[0:1], s33 offset:288 ; 8-byte Folded Spill
	v_mul_f64 v[0:1], v[48:49], s[4:5]
	scratch_store_dwordx2 off, v[4:5], s33 offset:304 ; 8-byte Folded Spill
	s_mov_b32 s9, 0x40106666
	v_mul_f64 v[4:5], v[48:49], s[6:7]
	s_mov_b32 s5, 0x40119999
	s_mov_b32 s3, 0x400f3333
	v_mul_f64 v[52:53], v[48:49], s[8:9]
	scratch_store_dwordx2 off, v[4:5], s33 offset:312 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[4:5]
	s_mov_b32 s9, 0x40126666
	v_mul_f64 v[12:13], v[48:49], s[2:3]
	scratch_store_dwordx2 off, v[4:5], s33 offset:320 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[8:9]
	s_mov_b32 s3, 0x40133333
	v_mul_f64 v[18:19], v[48:49], s[14:15]
	scratch_store_dwordx2 off, v[4:5], s33 offset:328 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[2:3]
	s_mov_b32 s14, 0
	s_mov_b32 s15, 0x40140000
	scratch_store_dwordx2 off, v[4:5], s33 offset:336 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[14:15]
	s_mov_b32 s9, 0x40146666
	s_mov_b32 s7, 0x4012cccc
	scratch_store_dwordx2 off, v[4:5], s33 offset:344 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[8:9]
	s_mov_b32 s3, 0x40153333
	v_mul_f64 v[14:15], v[48:49], s[6:7]
	s_mov_b32 s5, 0x40139999
	scratch_store_dwordx2 off, v[4:5], s33 offset:352 ; 8-byte Folded Spill
	s_mov_b32 s7, 0x4014cccc
	v_mul_f64 v[4:5], v[48:49], s[2:3]
	s_mov_b32 s14, 0
	s_mov_b32 s15, 0x40160000
	v_mul_f64 v[26:27], v[48:49], s[4:5]
	v_mul_f64 v[34:35], v[48:49], s[6:7]
	scratch_store_dwordx2 off, v[4:5], s33 offset:360 ; 8-byte Folded Spill
	s_mov_b32 s5, 0x40159999
	v_mul_f64 v[4:5], v[48:49], s[14:15]
	s_mov_b32 s7, 0x4016cccc
	v_mul_f64 v[44:45], v[48:49], s[4:5]
	scratch_store_dwordx2 off, v[4:5], s33 offset:368 ; 8-byte Folded Spill
	s_mov_b32 s9, 0x40166666
	v_mul_f64 v[4:5], v[48:49], s[6:7]
	s_mov_b32 s5, 0x40179999
	v_mul_f64 v[56:57], v[48:49], s[8:9]
	scratch_store_dwordx2 off, v[4:5], s33 offset:376 ; 8-byte Folded Spill
	s_mov_b32 s3, 0x40173333
	v_mul_f64 v[4:5], v[48:49], s[4:5]
	s_mov_b32 s9, 0x40186666
	v_mul_f64 v[40:41], v[48:49], s[2:3]
	scratch_store_dwordx2 off, v[4:5], s33 offset:384 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[8:9]
	s_mov_b32 s3, 0x40193333
	s_mov_b32 s14, 0
	s_mov_b32 s15, 0x40180000
	scratch_store_dwordx2 off, v[4:5], s33 offset:392 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[2:3]
	s_mov_b32 s5, 0x40199999
	v_mul_f64 v[28:29], v[48:49], s[14:15]
	scratch_store_dwordx2 off, v[4:5], s33 offset:400 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[4:5]
	s_mov_b32 s14, 0
	s_mov_b32 s15, 0x401a0000
	s_mov_b32 s7, 0x4018cccc
	scratch_store_dwordx2 off, v[4:5], s33 offset:408 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[14:15]
	s_mov_b32 s9, 0x401a6666
	v_mul_f64 v[36:37], v[48:49], s[6:7]
	scratch_store_dwordx2 off, v[4:5], s33 offset:416 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[8:9]
	s_mov_b32 s7, 0x401acccc
	scratch_store_dwordx2 off, v[4:5], s33 offset:424 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[6:7]
	s_mov_b32 s3, 0x401b3333
	scratch_store_dwordx2 off, v[4:5], s33 offset:432 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[2:3]
	s_mov_b32 s5, 0x401b9999
	scratch_store_dwordx2 off, v[4:5], s33 offset:440 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[4:5]
	s_mov_b32 s14, 0
	s_mov_b32 s15, 0x401c0000
	scratch_store_dwordx2 off, v[4:5], s33 offset:448 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[14:15]
	s_mov_b32 s7, 0x401ccccc
	s_mov_b32 s3, 0x401d3333
	s_mov_b32 s10, 0
	s_mov_b32 s11, 0x40080000
	scratch_store_dwordx2 off, v[4:5], s33 offset:480 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[6:7]
	v_mul_f64 v[16:17], v[48:49], s[2:3]
	s_mov_b32 s5, 0x401d9999
	s_mov_b32 s3, 0x401f3333
	v_mul_f64 v[10:11], v[48:49], s[10:11]
	s_mov_b32 s10, 0
	s_mov_b32 s11, 0x400c0000
	scratch_store_dwordx2 off, v[4:5], s33 offset:488 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[4:5]
	v_mul_f64 v[38:39], v[48:49], s[2:3]
	s_mov_b32 s5, 0x401f9999
	v_mul_f64 v[2:3], v[48:49], s[10:11]
	s_mov_b32 s11, 0x40113333
	s_mov_b32 s10, 0x33333333
	s_mov_b32 s9, 0x401c6666
	s_mov_b32 s14, 0
	s_mov_b32 s15, 0x401e0000
	scratch_store_dwordx2 off, v[38:39], s33 offset:496 ; 8-byte Folded Spill
	v_mul_f64 v[38:39], v[48:49], s[4:5]
	v_mul_f64 v[30:31], v[48:49], s[10:11]
	v_mul_f64 v[20:21], v[48:49], s[8:9]
	scratch_store_dwordx2 off, v[4:5], s33 offset:456 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[14:15]
	s_mov_b32 s9, 0x401e6666
	scratch_store_dwordx2 off, v[38:39], s33 offset:504 ; 8-byte Folded Spill
	v_ldexp_f64 v[38:39], v[48:49], 3
	s_mov_b32 s11, 0x40203333
	scratch_store_dwordx2 off, v[4:5], s33 offset:464 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[8:9]
	scratch_store_dwordx2 off, v[38:39], s33 offset:512 ; 8-byte Folded Spill
	v_mul_f64 v[38:39], v[48:49], s[10:11]
	s_mov_b32 s9, 0x40206666
	s_mov_b32 s7, 0x401ecccc
	scratch_store_dwordx2 off, v[38:39], s33 offset:520 ; 8-byte Folded Spill
	v_mul_f64 v[38:39], v[48:49], s[8:9]
	s_mov_b32 s5, 0x40209999
	scratch_store_dwordx2 off, v[4:5], s33 offset:472 ; 8-byte Folded Spill
	v_mul_f64 v[4:5], v[48:49], s[6:7]
	scratch_store_dwordx2 off, v[38:39], s33 offset:528 ; 8-byte Folded Spill
	v_mul_f64 v[38:39], v[48:49], s[4:5]
	s_mov_b32 s7, 0x4020cccc
	scratch_store_dwordx2 off, v[38:39], s33 offset:536 ; 8-byte Folded Spill
	v_mul_f64 v[38:39], v[48:49], s[6:7]
	s_mov_b32 s14, 0
	s_mov_b32 s15, 0x40210000
	s_mov_b32 s5, 0x40219999
	scratch_store_dwordx2 off, v[38:39], s33 offset:544 ; 8-byte Folded Spill
	v_mul_f64 v[38:39], v[48:49], s[14:15]
	s_mov_b32 s11, 0x40213333
	v_mul_f64 v[46:47], v[48:49], s[4:5]
	s_mov_b32 s14, 0
	s_mov_b32 s15, 0x40220000
	scratch_store_dwordx2 off, v[38:39], s33 offset:552 ; 8-byte Folded Spill
	v_mul_f64 v[38:39], v[48:49], s[10:11]
	s_mov_b32 s9, 0x40216666
	scratch_store_dwordx2 off, v[46:47], s33 offset:560 ; 8-byte Folded Spill
	v_mul_f64 v[46:47], v[48:49], s[14:15]
	s_mov_b32 s11, 0x40223333
	v_mul_f64 v[42:43], v[48:49], s[8:9]
	scratch_store_dwordx2 off, v[46:47], s33 offset:568 ; 8-byte Folded Spill
	v_mul_f64 v[46:47], v[48:49], s[10:11]
	s_mov_b32 s9, 0x40226666
	s_mov_b32 s7, 0x4021cccc
	scratch_store_dwordx2 off, v[46:47], s33 offset:576 ; 8-byte Folded Spill
	v_mul_f64 v[46:47], v[48:49], s[8:9]
	s_mov_b32 s5, 0x40229999
	v_mul_f64 v[50:51], v[48:49], s[6:7]
	scratch_store_dwordx2 off, v[46:47], s33 offset:584 ; 8-byte Folded Spill
	v_mul_f64 v[46:47], v[48:49], s[4:5]
	s_mov_b32 s7, 0x4022cccc
	scratch_store_dwordx2 off, v[46:47], s33 offset:592 ; 8-byte Folded Spill
	v_mul_f64 v[46:47], v[48:49], s[6:7]
	s_mov_b32 s4, 0
	s_mov_b32 s5, 0x40230000
	scratch_store_dwordx2 off, v[46:47], s33 offset:600 ; 8-byte Folded Spill
	v_mul_f64 v[46:47], v[48:49], s[4:5]
	s_mov_b32 s3, 0x40233333
	v_accvgpr_write_b32 a26, v42
	v_accvgpr_write_b32 a27, v43
	v_accvgpr_write_b32 a16, v50
	v_accvgpr_write_b32 a17, v51
	scratch_store_dwordx2 off, v[46:47], s33 offset:608 ; 8-byte Folded Spill
	v_mul_f64 v[46:47], v[48:49], s[2:3]
	scratch_store_dwordx2 off, v[38:39], s33 offset:624 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[46:47], s33 offset:616 ; 8-byte Folded Spill
.Ltmp14:
	.loc	4 9 0 ; /example/kernels_amdgpu.jl:9
	s_cbranch_scc1 .LBB0_5
; %bb.2: ; %L2637.preheader
	.loc	4 0 0 is_stmt 0 ; /example/kernels_amdgpu.jl:0:0
	v_accvgpr_write_b32 a33, v3
	v_accvgpr_write_b32 a32, v2
	v_accvgpr_write_b32 a37, v1
	v_accvgpr_write_b32 a36, v0
	scratch_store_dwordx2 off, v[12:13], s33 offset:128 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[52:53], s33 offset:144 ; 8-byte Folded Spill
	v_mov_b64_e32 v[54:55], v[6:7]
	scratch_store_dwordx2 off, v[30:31], s33 offset:192 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[18:19], s33 offset:136 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[14:15], s33 offset:184 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[26:27], s33 offset:152 ; 8-byte Folded Spill
	v_accvgpr_write_b32 a59, v49
	v_accvgpr_write_b32 a58, v48
	scratch_store_dwordx2 off, v[34:35], s33 offset:176 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[44:45], s33 offset:208 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[56:57], s33 offset:168 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[40:41], s33 offset:200 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[28:29], s33 offset:160 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[36:37], s33 offset:216 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[40:41], s33 offset:232 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[62:63], s33 offset:256 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[22:23], s33 offset:248 ; 8-byte Folded Spill
	v_accvgpr_read_b32 v6, a42
	v_accvgpr_read_b32 v7, a43
	scratch_store_dwordx2 off, a[6:7], s33 offset:224 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[44:45], s33 offset:240 ; 8-byte Folded Spill
	v_mov_b64_e32 v[2:3], v[60:61]
	scratch_store_dwordx2 off, a[12:13], s33 offset:264 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[8:9], s33 offset:272 ; 8-byte Folded Spill
	v_accvgpr_write_b32 a57, v11
	v_accvgpr_write_b32 a56, v10
	v_accvgpr_write_b32 a35, v33
	v_accvgpr_write_b32 a34, v32
	v_accvgpr_write_b32 a52, v58
	v_accvgpr_write_b32 a53, v59
	scratch_load_dwordx2 v[12:13], off, s33 offset:280 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[20:21], off, s33 offset:288 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[8:9], off, s33 offset:296 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[58:59], off, s33 offset:304 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[60:61], off, s33 offset:312 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[56:57], off, s33 offset:320 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[6:7], off, s33 offset:328 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[52:53], off, s33 offset:336 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[60:61], off, s33 offset:344 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[48:49], off, s33 offset:352 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[14:15], off, s33 offset:360 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[44:45], off, s33 offset:368 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[24:25], off, s33 offset:376 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[40:41], off, s33 offset:384 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[18:19], off, s33 offset:392 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[36:37], off, s33 offset:400 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[2:3], off, s33 offset:408 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[32:33], off, s33 offset:416 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[22:23], off, s33 offset:424 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[50:51], off, s33 offset:432 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[26:27], off, s33 offset:440 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[42:43], off, s33 offset:448 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[4:5], off, s33 offset:480 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[18:19], off, s33 offset:488 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[48:49], off, s33 offset:456 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[38:39], off, s33 offset:464 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[30:31], off, s33 offset:472 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[22:23], off, s33 offset:496 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[0:1], off, s33 offset:504 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[62:63], off, s33 offset:512 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[40:41], off, s33 offset:520 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[42:43], off, s33 offset:528 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[44:45], off, s33 offset:536 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[34:35], off, s33 offset:544 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[46:47], off, s33 offset:552 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[10:11], off, s33 offset:624 ; 8-byte Folded Reload
	v_accvgpr_read_b32 v29, a17
	v_accvgpr_read_b32 v28, a16
	scratch_load_dwordx2 v[62:63], off, s33 offset:568 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[50:51], off, s33 offset:576 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[16:17], off, s33 offset:584 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[54:55], off, s33 offset:592 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[8:9], off, s33 offset:600 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[10:11], off, s33 offset:608 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[12:13], off, s33 offset:616 ; 8-byte Folded Reload
	v_accvgpr_write_b32 a31, v5
	v_accvgpr_write_b32 a30, v4
	scratch_load_dwordx2 a[28:29], off, s33 offset:648 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[4:5], off, s33 offset:640 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[46:47], off, s33 offset:560 ; 8-byte Folded Reload
.Ltmp15:
	.file	7 "." "range.jl"
	.loc	7 428 0 is_stmt 1 ; range.jl:428 @[ range.jl:417 @[ range.jl:5 @[ /example/kernels_amdgpu.jl:9 ] ] ]
	s_max_i32 s2, s12, 0
	v_accvgpr_write_b32 a39, v25
	v_accvgpr_write_b32 a38, v24
	v_accvgpr_read_b32 v24, a26
	v_accvgpr_read_b32 v25, a27
.Ltmp16:
.LBB0_3: ; %L2637
 ; =>This Inner Loop Header: Depth=1
	.loc	7 0 0 is_stmt 0 ; range.jl:0:0
	s_waitcnt vmcnt(17)
	v_accvgpr_write_b32 a27, v1
	v_accvgpr_write_b32 a26, v0
	s_waitcnt vmcnt(2)
	v_accvgpr_read_b32 v0, a28
	v_accvgpr_read_b32 v1, a29
	v_accvgpr_write_b32 a0, v36
	v_accvgpr_write_b32 a1, v37
.Ltmp17:
	.file	8 "." "/depot/packages/AMDGPU/emR7l/src/device/gcn/math.jl"
	.loc	8 60 0 is_stmt 1 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/math.jl:60 @[ /example/kernels_amdgpu.jl:11 ]
	v_fma_f64 v[36:37], v[54:55], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[6:7], 0.5
	v_accvgpr_write_b32 a14, v36
	v_accvgpr_write_b32 a15, v37
	v_accvgpr_read_b32 v37, a1
	v_accvgpr_read_b32 v36, a0
	v_accvgpr_write_b32 a29, v1
	v_accvgpr_write_b32 a28, v0
	v_accvgpr_write_b32 a0, v2
	v_accvgpr_write_b32 a1, v3
	scratch_load_dwordx2 v[2:3], off, s33 offset:224 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[0:1], off, s33 offset:232 ; 8-byte Folded Reload
.Ltmp18:
	.file	9 "." "promotion.jl"
	.loc	9 641 0 ; promotion.jl:641 @[ range.jl:928 @[ /example/kernels_amdgpu.jl:13 ] ]
	s_add_i32 s2, s2, -1
	s_cmp_lg_u32 s2, 0
.Ltmp19:
	.loc	8 60 0 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/math.jl:60 @[ /example/kernels_amdgpu.jl:11 ]
	s_waitcnt vmcnt(1)
	v_fma_f64 v[6:7], v[6:7], v[2:3], 0.5
	s_waitcnt vmcnt(0)
	v_fma_f64 v[2:3], v[2:3], v[0:1], 0.5
	scratch_store_dwordx2 off, v[2:3], s33 offset:224 ; 8-byte Folded Spill
	v_accvgpr_read_b32 v3, a1
	v_accvgpr_read_b32 v2, a0
	v_accvgpr_write_b32 a0, v4
	v_accvgpr_write_b32 a1, v5
	scratch_load_dwordx2 v[4:5], off, s33 offset:240 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[0:1], v[0:1], v[4:5], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:232 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 ; 8-byte Folded Reload
	v_fma_f64 v[4:5], v[4:5], v[2:3], 0.5
	scratch_store_dwordx2 off, v[4:5], s33 offset:240 ; 8-byte Folded Spill
	v_accvgpr_read_b32 v5, a1
	v_accvgpr_read_b32 v4, a0
	v_accvgpr_write_b32 a0, v6
	v_accvgpr_write_b32 a1, v7
	scratch_load_dwordx2 v[6:7], off, s33 offset:8 ; 8-byte Folded Reload
	s_waitcnt vmcnt(2)
	v_fma_f64 v[2:3], v[2:3], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[4:5], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 ; 8-byte Folded Spill
	v_accvgpr_read_b32 v0, a58
	v_accvgpr_read_b32 v1, a59
	v_fma_f64 v[4:5], v[4:5], v[0:1], 0.5
	s_waitcnt vmcnt(1)
	v_fma_f64 v[0:1], v[0:1], v[6:7], 0.5
	v_accvgpr_write_b32 a59, v1
	v_accvgpr_write_b32 a58, v0
	scratch_load_dwordx2 v[0:1], off, s33 offset:248 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[6:7], v[6:7], v[0:1], 0.5
	scratch_store_dwordx2 off, v[6:7], s33 offset:8 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[6:7], off, s33 offset:16 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[0:1], v[0:1], v[6:7], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:248 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:256 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[6:7], v[6:7], v[0:1], 0.5
	scratch_store_dwordx2 off, v[6:7], s33 offset:16 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[6:7], off, s33 offset:32 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[0:1], v[0:1], v[6:7], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:256 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:40 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[6:7], v[6:7], v[0:1], 0.5
	scratch_store_dwordx2 off, v[6:7], s33 offset:32 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[6:7], off, s33 offset:24 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[0:1], v[0:1], v[6:7], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:40 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:48 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[6:7], v[6:7], v[0:1], 0.5
	scratch_store_dwordx2 off, v[6:7], s33 offset:24 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[6:7], off, s33 offset:56 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[0:1], v[0:1], v[6:7], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:48 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:120 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[6:7], v[6:7], v[0:1], 0.5
	scratch_store_dwordx2 off, v[6:7], s33 offset:56 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[6:7], off, s33 offset:64 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[0:1], v[0:1], v[6:7], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:120 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:72 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[6:7], v[6:7], v[0:1], 0.5
	scratch_store_dwordx2 off, v[6:7], s33 offset:64 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[6:7], off, s33 offset:80 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[0:1], v[0:1], v[6:7], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:72 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:88 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[6:7], v[6:7], v[0:1], 0.5
	scratch_store_dwordx2 off, v[6:7], s33 offset:80 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[6:7], off, s33 offset:96 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[0:1], v[0:1], v[6:7], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:88 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:104 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[6:7], v[6:7], v[0:1], 0.5
	scratch_store_dwordx2 off, v[6:7], s33 offset:96 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[6:7], off, s33 offset:112 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[0:1], v[0:1], v[6:7], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:104 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:264 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[6:7], v[6:7], v[0:1], 0.5
	scratch_store_dwordx2 off, v[6:7], s33 offset:112 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[6:7], off, s33 offset:272 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[0:1], v[0:1], v[6:7], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:264 ; 8-byte Folded Spill
	v_accvgpr_read_b32 v0, a56
	v_accvgpr_read_b32 v1, a57
	v_fma_f64 v[6:7], v[6:7], v[0:1], 0.5
	scratch_store_dwordx2 off, v[6:7], s33 offset:272 ; 8-byte Folded Spill
	v_accvgpr_read_b32 v6, a34
	v_accvgpr_read_b32 v7, a35
	v_fma_f64 v[0:1], v[0:1], v[6:7], 0.5
	v_accvgpr_write_b32 a57, v1
	v_accvgpr_write_b32 a56, v0
	v_accvgpr_read_b32 v0, a38
	v_accvgpr_read_b32 v1, a39
	v_fma_f64 v[6:7], v[6:7], v[0:1], 0.5
	v_accvgpr_write_b32 a35, v7
	v_accvgpr_write_b32 a34, v6
	v_accvgpr_read_b32 v6, a52
	v_accvgpr_read_b32 v7, a53
	v_fma_f64 v[0:1], v[0:1], v[6:7], 0.5
	v_fma_f64 v[6:7], v[6:7], v[12:13], 0.5
	v_accvgpr_write_b32 a39, v1
	v_accvgpr_write_b32 a38, v0
	v_accvgpr_write_b32 a53, v7
	v_accvgpr_write_b32 a52, v6
	v_accvgpr_read_b32 v7, a1
	v_accvgpr_read_b32 v6, a0
	v_accvgpr_read_b32 v0, a32
	v_accvgpr_read_b32 v1, a33
	v_accvgpr_write_b32 a0, v8
	v_accvgpr_write_b32 a1, v9
	v_accvgpr_read_b32 v8, a20
	v_accvgpr_read_b32 v9, a21
	v_fma_f64 v[12:13], v[12:13], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[8:9], 0.5
	v_accvgpr_write_b32 a33, v1
	v_accvgpr_write_b32 a32, v0
	v_accvgpr_read_b32 v0, a36
	v_accvgpr_read_b32 v1, a37
	v_fma_f64 v[8:9], v[8:9], v[0:1], 0.5
	v_accvgpr_write_b32 a21, v9
	v_accvgpr_write_b32 a20, v8
	v_accvgpr_read_b32 v9, a1
	v_accvgpr_read_b32 v8, a0
	v_fma_f64 v[0:1], v[0:1], v[8:9], 0.5
	v_accvgpr_write_b32 a37, v1
	v_accvgpr_write_b32 a36, v0
	scratch_load_dwordx2 v[0:1], off, s33 offset:128 ; 8-byte Folded Reload
	v_accvgpr_write_b32 a0, v12
	v_accvgpr_write_b32 a1, v13
	v_accvgpr_read_b32 v13, a7
	v_accvgpr_read_b32 v12, a6
	s_waitcnt vmcnt(0)
	v_fma_f64 v[8:9], v[8:9], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[58:59], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:128 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:144 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[58:59], v[58:59], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[60:61], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:144 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:192 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[60:61], v[60:61], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[56:57], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:192 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:136 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[56:57], v[56:57], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[12:13], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:136 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:184 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[12:13], v[12:13], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[52:53], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:184 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:152 ; 8-byte Folded Reload
	v_accvgpr_write_b32 a6, v12
	v_accvgpr_write_b32 a7, v13
	v_accvgpr_read_b32 v13, a1
	v_accvgpr_read_b32 v12, a0
	v_accvgpr_write_b32 a0, v14
	v_accvgpr_write_b32 a1, v15
	v_accvgpr_read_b32 v14, a60
	v_accvgpr_read_b32 v15, a61
	s_waitcnt vmcnt(0)
	v_fma_f64 v[52:53], v[52:53], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[14:15], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:152 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:176 ; 8-byte Folded Reload
	v_fma_f64 v[14:15], v[14:15], v[48:49], 0.5
	v_accvgpr_write_b32 a61, v15
	v_accvgpr_write_b32 a60, v14
	v_accvgpr_read_b32 v15, a1
	v_accvgpr_read_b32 v14, a0
	v_accvgpr_write_b32 a0, v18
	v_accvgpr_write_b32 a1, v19
	v_accvgpr_read_b32 v18, a24
	v_accvgpr_read_b32 v19, a25
	s_waitcnt vmcnt(0)
	v_fma_f64 v[48:49], v[48:49], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[14:15], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:176 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:208 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[14:15], v[14:15], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[44:45], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:208 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:168 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[44:45], v[44:45], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[18:19], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:168 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:200 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[18:19], v[18:19], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[40:41], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:200 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:160 ; 8-byte Folded Reload
	v_accvgpr_write_b32 a25, v19
	v_accvgpr_write_b32 a24, v18
	v_accvgpr_read_b32 v19, a1
	v_accvgpr_read_b32 v18, a0
	s_waitcnt vmcnt(0)
	v_fma_f64 v[40:41], v[40:41], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[18:19], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:160 ; 8-byte Folded Spill
	scratch_load_dwordx2 v[0:1], off, s33 offset:216 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_fma_f64 v[18:19], v[18:19], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[36:37], 0.5
	scratch_store_dwordx2 off, v[0:1], s33 offset:216 ; 8-byte Folded Spill
	v_accvgpr_read_b32 v0, a2
	v_accvgpr_read_b32 v1, a3
	v_fma_f64 v[36:37], v[36:37], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[32:33], 0.5
	v_accvgpr_write_b32 a3, v1
	v_accvgpr_write_b32 a2, v0
	v_accvgpr_read_b32 v0, a4
	v_accvgpr_read_b32 v1, a5
	v_fma_f64 v[32:33], v[32:33], v[22:23], 0.5
	v_fma_f64 v[22:23], v[22:23], v[50:51], 0.5
	v_fma_f64 v[50:51], v[50:51], v[26:27], 0.5
	v_fma_f64 v[26:27], v[26:27], v[42:43], 0.5
	v_fma_f64 v[42:43], v[42:43], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[20:21], 0.5
	v_accvgpr_write_b32 a5, v1
	v_accvgpr_write_b32 a4, v0
	v_accvgpr_read_b32 v0, a18
	v_accvgpr_read_b32 v1, a19
	v_fma_f64 v[20:21], v[20:21], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[16:17], 0.5
	v_accvgpr_write_b32 a19, v1
	v_accvgpr_write_b32 a18, v0
	v_accvgpr_read_b32 v0, a48
	v_accvgpr_read_b32 v1, a49
	v_fma_f64 v[16:17], v[16:17], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[38:39], 0.5
	v_accvgpr_write_b32 a49, v1
	v_accvgpr_write_b32 a48, v0
	v_accvgpr_read_b32 v0, a30
	v_accvgpr_read_b32 v1, a31
	v_accvgpr_write_b32 a0, v22
	v_accvgpr_write_b32 a1, v23
	v_accvgpr_read_b32 v22, a22
	v_accvgpr_read_b32 v23, a23
	v_fma_f64 v[38:39], v[38:39], v[30:31], 0.5
	v_fma_f64 v[30:31], v[30:31], v[0:1], 0.5
	v_fma_f64 v[0:1], v[0:1], v[22:23], 0.5
	v_accvgpr_write_b32 a31, v1
	v_accvgpr_write_b32 a30, v0
	v_accvgpr_read_b32 v0, a26
	v_accvgpr_read_b32 v1, a27
	v_fma_f64 v[22:23], v[22:23], v[0:1], 0.5
	v_accvgpr_write_b32 a22, v22
	v_accvgpr_write_b32 a23, v23
	v_accvgpr_read_b32 v23, a1
	v_accvgpr_read_b32 v22, a0
	v_accvgpr_write_b32 a0, v26
	v_accvgpr_write_b32 a1, v27
	v_accvgpr_read_b32 v26, a62
	v_accvgpr_read_b32 v27, a63
	v_accvgpr_write_b32 a26, v30
	v_accvgpr_write_b32 a27, v31
	v_accvgpr_read_b32 v30, a40
	v_accvgpr_read_b32 v31, a41
	v_fma_f64 v[0:1], v[0:1], v[26:27], 0.5
	v_fma_f64 v[26:27], v[26:27], v[30:31], 0.5
	v_accvgpr_write_b32 a63, v27
	v_accvgpr_write_b32 a62, v26
	v_accvgpr_read_b32 v27, a1
	v_accvgpr_read_b32 v26, a0
	v_accvgpr_write_b32 a0, v34
	v_accvgpr_write_b32 a1, v35
	v_accvgpr_read_b32 v34, a42
	v_accvgpr_read_b32 v35, a43
	v_fma_f64 v[30:31], v[30:31], v[34:35], 0.5
	v_accvgpr_write_b32 a41, v31
	v_accvgpr_write_b32 a40, v30
	v_accvgpr_read_b32 v31, a27
	v_accvgpr_read_b32 v30, a26
	v_accvgpr_write_b32 a26, v46
	v_accvgpr_write_b32 a27, v47
	v_accvgpr_read_b32 v47, a45
	v_accvgpr_read_b32 v46, a44
	v_fma_f64 v[34:35], v[34:35], v[46:47], 0.5
	v_accvgpr_write_b32 a43, v35
	v_accvgpr_write_b32 a42, v34
	v_accvgpr_read_b32 v35, a1
	v_accvgpr_read_b32 v34, a0
	v_fma_f64 v[46:47], v[46:47], v[34:35], 0.5
	v_accvgpr_write_b32 a44, v46
	v_accvgpr_write_b32 a45, v47
	v_accvgpr_read_b32 v47, a27
	v_accvgpr_read_b32 v46, a26
	v_accvgpr_write_b32 a0, v58
	v_accvgpr_write_b32 a1, v59
	v_accvgpr_read_b32 v59, a47
	v_accvgpr_read_b32 v58, a46
	v_fma_f64 v[34:35], v[34:35], v[46:47], 0.5
	v_fma_f64 v[46:47], v[46:47], v[10:11], 0.5
	v_fma_f64 v[10:11], v[10:11], v[24:25], 0.5
	v_fma_f64 v[24:25], v[24:25], v[58:59], 0.5
	v_fma_f64 v[58:59], v[58:59], v[28:29], 0.5
	v_accvgpr_write_b32 a46, v58
	v_accvgpr_write_b32 a47, v59
	v_accvgpr_read_b32 v59, a1
	v_accvgpr_read_b32 v58, a0
	v_accvgpr_write_b32 a0, v60
	v_accvgpr_write_b32 a1, v61
	v_accvgpr_read_b32 v61, a51
	v_accvgpr_read_b32 v60, a50
	v_fma_f64 v[28:29], v[28:29], v[62:63], 0.5
	v_fma_f64 v[62:63], v[62:63], v[60:61], 0.5
	v_accvgpr_write_b32 a26, v62
	v_accvgpr_write_b32 a27, v63
	v_accvgpr_read_b32 v63, a17
	v_accvgpr_read_b32 v62, a16
	v_fma_f64 v[60:61], v[60:61], v[62:63], 0.5
	v_accvgpr_write_b32 a50, v60
	v_accvgpr_write_b32 a51, v61
	v_accvgpr_read_b32 v61, a1
	v_accvgpr_read_b32 v60, a0
	v_accvgpr_write_b32 a0, v10
	v_accvgpr_write_b32 a1, v11
	v_accvgpr_read_b32 v10, a54
	v_accvgpr_read_b32 v11, a55
	v_fma_f64 v[62:63], v[62:63], v[10:11], 0.5
	v_accvgpr_write_b32 a16, v62
	v_accvgpr_write_b32 a17, v63
	v_accvgpr_read_b32 v63, a27
	v_accvgpr_read_b32 v62, a26
	v_accvgpr_write_b32 a27, v25
	v_accvgpr_write_b32 a26, v24
	v_accvgpr_read_b32 v25, a9
	v_accvgpr_read_b32 v24, a8
	v_fma_f64 v[10:11], v[10:11], v[24:25], 0.5
	v_accvgpr_write_b32 a55, v11
	v_accvgpr_write_b32 a54, v10
	v_accvgpr_read_b32 v11, a1
	v_accvgpr_read_b32 v10, a0
	v_accvgpr_write_b32 a0, v28
	v_accvgpr_write_b32 a1, v29
	v_accvgpr_read_b32 v29, a11
	v_accvgpr_read_b32 v28, a10
	v_fma_f64 v[24:25], v[24:25], v[28:29], 0.5
	v_accvgpr_write_b32 a8, v24
	v_accvgpr_write_b32 a9, v25
	v_accvgpr_read_b32 v24, a26
	v_accvgpr_read_b32 v25, a27
	v_accvgpr_write_b32 a26, v32
	v_accvgpr_write_b32 a27, v33
	v_accvgpr_read_b32 v33, a13
	v_accvgpr_read_b32 v32, a12
	v_fma_f64 v[28:29], v[28:29], v[32:33], 0.5
.Ltmp20:
	.loc	8 60 0 is_stmt 0 ; /depot/packages/AMDGPU/emR7l/src/device/gcn/math.jl:60 @[ /example/kernels_amdgpu.jl:12 ]
	v_fma_f64 v[32:33], v[32:33], v[54:55], 0.5
	v_accvgpr_write_b32 a10, v28
	v_accvgpr_write_b32 a11, v29
	v_accvgpr_read_b32 v29, a1
	v_accvgpr_read_b32 v28, a0
	v_accvgpr_write_b32 a12, v32
	v_accvgpr_write_b32 a13, v33
	v_accvgpr_read_b32 v33, a27
	v_accvgpr_read_b32 v32, a26
	v_accvgpr_read_b32 v55, a15
	v_accvgpr_read_b32 v54, a14
.Ltmp21:
	.loc	4 13 0 is_stmt 1 ; /example/kernels_amdgpu.jl:13
	s_cbranch_scc1 .LBB0_3
; %bb.4: ; %Flow
	.loc	4 0 0 is_stmt 0 ; /example/kernels_amdgpu.jl:0:0
	scratch_store_dwordx2 off, a[12:13], s33 offset:616 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[10:11], s33 offset:608 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[8:9], s33 offset:600 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[54:55], s33 offset:592 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[16:17], s33 offset:584 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[50:51], s33 offset:576 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[62:63], s33 offset:568 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[46:47], s33 offset:560 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[10:11], s33 offset:624 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[46:47], s33 offset:552 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[34:35], s33 offset:544 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[44:45], s33 offset:536 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[42:43], s33 offset:528 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[40:41], s33 offset:520 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[62:63], s33 offset:512 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[0:1], s33 offset:504 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[22:23], s33 offset:496 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[30:31], s33 offset:472 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[38:39], s33 offset:464 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[48:49], s33 offset:456 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[18:19], s33 offset:488 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[4:5], s33 offset:480 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[42:43], s33 offset:448 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[26:27], s33 offset:440 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[50:51], s33 offset:432 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[22:23], s33 offset:424 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[32:33], s33 offset:416 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[2:3], s33 offset:408 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[36:37], s33 offset:400 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[18:19], s33 offset:392 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[40:41], s33 offset:384 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[24:25], s33 offset:376 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[44:45], s33 offset:368 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[14:15], s33 offset:360 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[48:49], s33 offset:352 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[60:61], s33 offset:344 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[52:53], s33 offset:336 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, a[6:7], s33 offset:328 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[56:57], s33 offset:320 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[60:61], s33 offset:312 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[58:59], s33 offset:304 ; 8-byte Folded Spill
	scratch_store_dwordx2 off, v[8:9], s33 offset:296 ; 8-byte Folded Spill
	v_mov_b64_e32 v[40:41], v[6:7]
	v_accvgpr_read_b32 v6, a14
	v_accvgpr_read_b32 v7, a15
	scratch_load_dwordx2 v[22:23], off, s33 offset:248 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[62:63], off, s33 offset:256 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[0:1], off, s33 offset:24 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[40:41], off, s33 offset:48 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[42:43], off, s33 offset:56 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[44:45], off, s33 offset:120 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[46:47], off, s33 offset:64 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[48:49], off, s33 offset:72 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[50:51], off, s33 offset:80 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[54:55], off, s33 offset:88 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[10:11], off, s33 offset:96 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[10:11], off, s33 offset:104 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[8:9], off, s33 offset:112 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[12:13], off, s33 offset:264 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[14:15], off, s33 offset:272 ; 8-byte Folded Reload
	v_accvgpr_write_b32 a16, v28
	v_accvgpr_write_b32 a17, v29
	v_accvgpr_write_b32 a27, v25
	v_accvgpr_write_b32 a26, v24
	v_accvgpr_read_b32 v57, a37
	v_accvgpr_read_b32 v56, a36
	v_accvgpr_read_b32 v45, a33
	v_accvgpr_read_b32 v44, a32
	v_accvgpr_read_b32 v24, a34
	v_accvgpr_read_b32 v25, a35
	v_accvgpr_read_b32 v59, a39
	v_accvgpr_read_b32 v58, a38
	scratch_load_dwordx2 v[52:53], off, s33 offset:128 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[46:47], off, s33 offset:144 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[30:31], off, s33 offset:192 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[18:19], off, s33 offset:136 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[14:15], off, s33 offset:184 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[26:27], off, s33 offset:152 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[38:39], off, s33 offset:176 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[36:37], off, s33 offset:208 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[34:35], off, s33 offset:168 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[32:33], off, s33 offset:200 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[28:29], off, s33 offset:160 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[36:37], off, s33 offset:216 ; 8-byte Folded Reload
	v_accvgpr_read_b32 v35, a31
	scratch_store_dwordx2 off, v[12:13], s33 offset:280 ; 8-byte Folded Spill
	scratch_load_dwordx2 a[6:7], off, s33 offset:224 ; 8-byte Folded Reload
	s_nop 0
	scratch_load_dwordx2 v[12:13], off, s33 offset:232 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[0:1], off, s33 offset:240 ; 8-byte Folded Reload
	v_accvgpr_read_b32 v34, a30
	v_accvgpr_read_b32 v8, a28
	v_accvgpr_read_b32 v9, a29
	v_mov_b64_e32 v[54:55], v[2:3]
	v_mov_b64_e32 v[2:3], v[4:5]
	v_accvgpr_read_b32 v32, a56
	v_accvgpr_read_b32 v33, a57
	v_accvgpr_read_b32 v61, a53
	v_accvgpr_read_b32 v60, a52
	v_accvgpr_read_b32 v48, a58
	v_accvgpr_read_b32 v49, a59
	scratch_store_dwordx2 off, a[20:21], s33 offset:288 ; 8-byte Folded Spill
	s_branch .LBB0_6
.LBB0_5:
	scratch_load_dwordx2 a[54:55], off, s33 offset:88 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[50:51], off, s33 offset:80 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[48:49], off, s33 offset:72 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[46:47], off, s33 offset:64 ; 8-byte Folded Reload
	v_accvgpr_write_b32 a34, v56
	v_accvgpr_write_b32 a35, v57
	v_accvgpr_write_b32 a36, v44
	v_accvgpr_write_b32 a37, v45
	v_accvgpr_write_b32 a15, v9
	v_accvgpr_write_b32 a14, v8
	v_mov_b64_e32 v[56:57], v[0:1]
	v_mov_b64_e32 v[44:45], v[2:3]
	scratch_load_dwordx2 v[8:9], off, s33 offset:648 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[0:1], off, s33 offset:24 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[2:3], off, s33 offset:640 ; 8-byte Folded Reload
	v_accvgpr_write_b32 a32, v40
	v_accvgpr_write_b32 a33, v41
	v_mov_b64_e32 v[46:47], v[52:53]
	v_mov_b64_e32 v[52:53], v[12:13]
	scratch_load_dwordx2 a[10:11], off, s33 offset:104 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[8:9], off, s33 offset:112 ; 8-byte Folded Reload
	v_accvgpr_read_b32 v40, a42
	v_accvgpr_read_b32 v41, a43
	v_accvgpr_read_b32 v12, a40
	v_accvgpr_read_b32 v13, a41
	scratch_load_dwordx2 a[42:43], off, s33 offset:56 ; 8-byte Folded Reload
	scratch_load_dwordx2 a[40:41], off, s33 offset:48 ; 8-byte Folded Reload
	v_mov_b64_e32 v[54:55], v[60:61]
	v_mov_b64_e32 v[60:61], v[58:59]
	v_mov_b64_e32 v[58:59], v[24:25]
	v_mov_b64_e32 v[24:25], v[32:33]
	v_mov_b64_e32 v[32:33], v[10:11]
	scratch_load_dwordx2 v[10:11], off, s33 offset:96 ; 8-byte Folded Reload
	v_accvgpr_write_b32 a39, v35
	v_accvgpr_write_b32 a38, v34
	v_mov_b64_e32 v[34:35], v[4:5]
	v_add_f64 v[4:5], v[48:49], v[48:49]
	v_accvgpr_mov_b32 a0, a44
	v_accvgpr_mov_b32 a1, a45
	v_accvgpr_write_b32 a45, v5
	v_accvgpr_write_b32 a44, v4
.LBB0_6: ; %L2840
.Ltmp22:
	.loc	6 492 0 is_stmt 1 ; float.jl:492 @[ /example/kernels_amdgpu.jl:15 ]
	v_add_f64 v[6:7], v[6:7], 0
	s_waitcnt vmcnt(7)
	v_add_f64 v[6:7], v[8:9], v[6:7]
	v_add_f64 v[6:7], v[40:41], v[6:7]
	s_waitcnt vmcnt(3)
	v_accvgpr_read_b32 v9, a7
	v_accvgpr_read_b32 v8, a6
	v_add_f64 v[6:7], v[8:9], v[6:7]
	s_waitcnt vmcnt(2)
	v_add_f64 v[6:7], v[12:13], v[6:7]
	s_waitcnt vmcnt(1)
	v_accvgpr_read_b32 v9, a1
	v_accvgpr_read_b32 v8, a0
	v_add_f64 v[6:7], v[8:9], v[6:7]
	scratch_load_dwordx2 v[8:9], off, s33 ; 8-byte Folded Reload
	scratch_load_dwordx2 v[4:5], off, s33 offset:32 ; 8-byte Folded Reload
	v_add_f64 v[6:7], v[54:55], v[6:7]
	v_accvgpr_read_b32 v43, a27
	v_accvgpr_read_b32 v42, a26
	v_accvgpr_read_b32 v51, a17
	v_accvgpr_read_b32 v50, a16
.Ltmp23:
	.loc	5 37 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:37 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:37 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:33 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:31 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:61 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:142 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:168 @[ /example/kernels_amdgpu.jl:16 ] ] ] ] ] ] ]
	s_load_dwordx2 s[0:1], s[0:1], 0x30
.Ltmp24:
	.loc	6 492 0 ; float.jl:492 @[ /example/kernels_amdgpu.jl:15 ]
	s_waitcnt vmcnt(1)
	v_add_f64 v[6:7], v[8:9], v[6:7]
	v_add_f64 v[6:7], v[2:3], v[6:7]
	v_add_f64 v[2:3], v[48:49], v[6:7]
	scratch_load_dwordx2 v[6:7], off, s33 offset:8 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[6:7], v[2:3]
	scratch_load_dwordx2 v[6:7], off, s33 offset:16 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[22:23], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[6:7], v[2:3]
	v_add_f64 v[2:3], v[62:63], v[2:3]
	v_add_f64 v[2:3], v[4:5], v[2:3]
	scratch_load_dwordx2 v[4:5], off, s33 offset:40 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[4:5], v[2:3]
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a40
	v_accvgpr_read_b32 v1, a41
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a42
	v_accvgpr_read_b32 v1, a43
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a44
	v_accvgpr_read_b32 v1, a45
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a46
	v_accvgpr_read_b32 v1, a47
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a48
	v_accvgpr_read_b32 v1, a49
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a50
	v_accvgpr_read_b32 v1, a51
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a54
	v_accvgpr_read_b32 v1, a55
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_add_f64 v[2:3], v[10:11], v[2:3]
	v_accvgpr_read_b32 v0, a10
	v_accvgpr_read_b32 v1, a11
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a8
	v_accvgpr_read_b32 v1, a9
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a12
	v_accvgpr_read_b32 v1, a13
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a14
	v_accvgpr_read_b32 v1, a15
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:280 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[32:33], v[2:3]
	v_add_f64 v[2:3], v[24:25], v[2:3]
	v_add_f64 v[2:3], v[58:59], v[2:3]
	v_add_f64 v[2:3], v[60:61], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:288 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[44:45], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:296 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[56:57], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:304 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[52:53], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:312 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[46:47], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:320 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[30:31], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:328 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[18:19], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:336 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[14:15], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:344 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[26:27], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:352 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a38
	v_accvgpr_read_b32 v1, a39
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:360 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a36
	v_accvgpr_read_b32 v1, a37
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:368 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a34
	v_accvgpr_read_b32 v1, a35
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:376 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	v_accvgpr_read_b32 v0, a32
	v_accvgpr_read_b32 v1, a33
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:384 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:392 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[28:29], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:400 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[36:37], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:408 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:416 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:424 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:432 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:440 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:448 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:480 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:488 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[20:21], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:456 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[16:17], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:464 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:472 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:496 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[34:35], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:504 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:512 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:520 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:528 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:536 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:544 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:552 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:624 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:560 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[42:43], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:568 ; 8-byte Folded Reload
	v_add_f64 v[2:3], v[50:51], v[2:3]
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:576 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:584 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:592 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:600 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[2:3], v[0:1], v[2:3]
	scratch_load_dwordx2 v[0:1], off, s33 offset:608 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[0:1], v[0:1], v[2:3]
	scratch_load_dwordx2 v[2:3], off, s33 offset:616 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0)
	v_add_f64 v[0:1], v[2:3], v[0:1]
.Ltmp25:
	.loc	5 37 0 ; /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:37 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:37 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:33 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:31 @[ /depot/packages/LLVM/JAJT6/src/interop/pointer.jl:61 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:142 @[ /depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl:168 @[ /example/kernels_amdgpu.jl:16 ] ] ] ] ] ] ]
	scratch_load_dwordx2 v[2:3], off, s33 offset:632 ; 8-byte Folded Reload
	s_waitcnt vmcnt(0) lgkmcnt(0)
	v_lshl_add_u64 v[2:3], v[2:3], 3, s[0:1]
	global_store_dwordx2 v[2:3], v[0:1], off offset:-8
.Ltmp26:
.LBB0_7: ; %L3060
	.loc	4 18 0 ; /example/kernels_amdgpu.jl:18
	s_endpgm
.Ltmp27:
.Lfunc_end0:
	.size	_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32, .Lfunc_end0-_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32
	.cfi_endproc
	.section	.rodata,"a",@progbits
	.p2align	6, 0x0
	.amdhsa_kernel _Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32
		.amdhsa_group_segment_fixed_size 0
		.amdhsa_private_segment_fixed_size 660
		.amdhsa_kernarg_size 368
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
		.amdhsa_next_free_vgpr 128
		.amdhsa_next_free_sgpr 34
		.amdhsa_accum_offset 64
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
	.file	10 "." "operators.jl"
	.file	11 "." "number.jl"
	.file	12 "." "/depot/packages/AMDGPU/emR7l/src/device/gcn/array.jl"
 ; -- End function
	.set .L_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32.num_vgpr, 64
	.set .L_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32.num_agpr, 64
	.set .L_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32.numbered_sgpr, 34
	.set .L_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32.num_named_barrier, 0
	.set .L_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32.private_seg_size, 660
	.set .L_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32.uses_vcc, 1
	.set .L_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32.uses_flat_scratch, 0
	.set .L_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32.has_dyn_sized_stack, 0
	.set .L_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32.has_recursion, 0
	.set .L_Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32.has_indirect_call, 0
	.section	.AMDGPU.csdata,"",@progbits
; Kernel info:
; codeLenInByte = 8944
; TotalNumSgprs: 40
; NumVgprs: 64
; NumAgprs: 64
; TotalNumVgprs: 128
; ScratchSize: 660
; MemoryBound: 0
; FloatMode: 240
; IeeeMode: 1
; LDSByteSize: 0 bytes/workgroup (compile time only)
; SGPRBlocks: 4
; VGPRBlocks: 15
; NumSGPRsForWavesPerEU: 40
; NumVGPRsForWavesPerEU: 128
; AccumOffset: 64
; Occupancy: 4
; WaveLimiterHint : 0
; COMPUTE_PGM_RSRC2:SCRATCH_EN: 1
; COMPUTE_PGM_RSRC2:USER_SGPR: 2
; COMPUTE_PGM_RSRC2:TRAP_HANDLER: 0
; COMPUTE_PGM_RSRC2:TGID_X_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Y_EN: 1
; COMPUTE_PGM_RSRC2:TGID_Z_EN: 1
; COMPUTE_PGM_RSRC2:TIDIG_COMP_CNT: 0
; COMPUTE_PGM_RSRC3_GFX90A:ACCUM_OFFSET: 15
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
 - .agpr_count: 64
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
 - .name: 'n::Int32'
 .offset: 104
 .size: 4
 .value_kind: by_value
 - .offset: 112
 .size: 4
 .value_kind: hidden_block_count_x
 - .offset: 116
 .size: 4
 .value_kind: hidden_block_count_y
 - .offset: 120
 .size: 4
 .value_kind: hidden_block_count_z
 - .offset: 124
 .size: 2
 .value_kind: hidden_group_size_x
 - .offset: 126
 .size: 2
 .value_kind: hidden_group_size_y
 - .offset: 128
 .size: 2
 .value_kind: hidden_group_size_z
 - .offset: 130
 .size: 2
 .value_kind: hidden_remainder_x
 - .offset: 132
 .size: 2
 .value_kind: hidden_remainder_y
 - .offset: 134
 .size: 2
 .value_kind: hidden_remainder_z
 - .offset: 152
 .size: 8
 .value_kind: hidden_global_offset_x
 - .offset: 160
 .size: 8
 .value_kind: hidden_global_offset_y
 - .offset: 168
 .size: 8
 .value_kind: hidden_global_offset_z
 - .offset: 176
 .size: 2
 .value_kind: hidden_grid_dims
 .group_segment_fixed_size: 0
 .kernarg_segment_align: 8
 .kernarg_segment_size: 368
 .language: OpenCL C
 .language_version:
 - 2
 - 0
 .max_flat_workgroup_size: 1024
 .name: _Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32
 .private_segment_fixed_size: 660
 .sgpr_count: 40
 .sgpr_spill_count: 0
 .symbol: _Z7k_spill14ROCDeviceArrayI7Float64Li1ELi1EES1_5Int32.kd
 .uses_dynamic_stack: false
 .vgpr_count: 128
 .vgpr_spill_count: 322
 .wavefront_size: 64
amdhsa.target: amdgcn-amd-amdhsa-unknown-gfx942
amdhsa.version:
 - 1
 - 2
...

	.end_amdgpu_metadata
