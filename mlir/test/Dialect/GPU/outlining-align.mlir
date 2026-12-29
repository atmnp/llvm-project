// RUN: mlir-opt %s -gpu-launch-sink-index-computations -gpu-kernel-outlining -split-input-file | FileCheck %s

// CHECK-LABEL: gpu.module @ptr_align_kernel
// CHECK:       gpu.func @ptr_align_kernel(
// CHECK-SAME:    %{{.*}}: !llvm.ptr {llvm.align = 16 : i64},
// CHECK-SAME:    %{{.*}}: !llvm.ptr) kernel
func.func @ptr_align(%x: !llvm.ptr {llvm.align = 16 : i64}, %y: !llvm.ptr) {
  %c1 = arith.constant 1 : index
  gpu.launch blocks(%bx, %by, %bz) in (%gx = %c1, %gy = %c1, %gz = %c1)
             threads(%tx, %ty, %tz) in (%lx = %c1, %ly = %c1, %lz = %c1) {
    %v = llvm.load %x : !llvm.ptr -> f32
    llvm.store %v, %y : f32, !llvm.ptr
    gpu.terminator
  }
  return
}

// -----

// CHECK-LABEL: gpu.module @memref_align_kernel
// CHECK:       gpu.func @memref_align_kernel(
// CHECK-SAME:    %{{.*}}: memref<?xf32> {llvm.align = 32 : i64}) kernel
func.func @memref_align(%x: memref<?xf32> {llvm.align = 32 : i64}) {
  %c1 = arith.constant 1 : index
  gpu.launch blocks(%bx, %by, %bz) in (%gx = %c1, %gy = %c1, %gz = %c1)
             threads(%tx, %ty, %tz) in (%lx = %c1, %ly = %c1, %lz = %c1) {
    %v = memref.load %x[%tx] : memref<?xf32>
    memref.store %v, %x[%tx] : memref<?xf32>
    gpu.terminator
  }
  return
}

// -----

// memref.assume_alignment is sunk into gpu.launch (preserving alignment even
// for offset memrefs) without mutating kernel argument attributes.

// CHECK-LABEL: gpu.module @sink_assume_alignment_kernel
// CHECK:       gpu.func @sink_assume_alignment_kernel(
// CHECK-SAME:    %[[ARG0:.*]]: memref<16xf32, strided<[1], offset: 1>>) kernel
// CHECK:         %[[ASSUME:.*]] = memref.assume_alignment %[[ARG0]], 16 : memref<16xf32, strided<[1], offset: 1>>
// CHECK:         memref.load %[[ASSUME]]
func.func @sink_assume_alignment(%x: memref<16xf32, strided<[1], offset: 1>>) {
  %c1 = arith.constant 1 : index
  %aligned = memref.assume_alignment %x, 16 : memref<16xf32, strided<[1], offset: 1>>
  gpu.launch blocks(%bx, %by, %bz) in (%gx = %c1, %gy = %c1, %gz = %c1)
             threads(%tx, %ty, %tz) in (%lx = %c1, %ly = %c1, %lz = %c1) {
    %v = memref.load %aligned[%tx] : memref<16xf32, strided<[1], offset: 1>>
    memref.store %v, %aligned[%tx] : memref<16xf32, strided<[1], offset: 1>>
    gpu.terminator
  }
  return
}

// -----

// Negative cases: align <= 1, non-power-of-two align, unranked memref, and
// derived views (not direct entry block arguments) must not stamp llvm.align.

// CHECK-LABEL: gpu.module @negative_cases_kernel
// CHECK:       gpu.func @negative_cases_kernel(
// CHECK-NOT:     llvm.align
// CHECK-SAME:  ) kernel
func.func @negative_cases(
    %a: memref<16xf32> {llvm.align = 16 : i64},
    %c: !llvm.ptr {llvm.align = 1 : i64},
    %d: !llvm.ptr {llvm.align = 12 : i64},
    %u: memref<*xf32> {llvm.align = 16 : i64}) {
  %c1 = arith.constant 1 : index
  %sub = memref.subview %a[2] [8] [1]
      : memref<16xf32> to memref<8xf32, strided<[1], offset: 2>>
  gpu.launch blocks(%bx, %by, %bz) in (%gx = %c1, %gy = %c1, %gz = %c1)
             threads(%tx, %ty, %tz) in (%lx = %c1, %ly = %c1, %lz = %c1) {
    %v0 = memref.load %sub[%tx] : memref<8xf32, strided<[1], offset: 2>>
    %v1 = llvm.load %c : !llvm.ptr -> f32
    %v2 = llvm.load %d : !llvm.ptr -> f32
    %r = memref.cast %u : memref<*xf32> to memref<*xf32>
    %s0 = arith.addf %v0, %v1 : f32
    %s1 = arith.addf %s0, %v2 : f32
    memref.store %s1, %sub[%tx] : memref<8xf32, strided<[1], offset: 2>>
    gpu.terminator
  }
  return
}
