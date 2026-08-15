// RUN: coalesce-opt %s --coalesce-fuse-epilogue --split-input-file | FileCheck %s

// Matmul feeding a relu through a buffer nothing else touches. Fuses.

// CHECK-LABEL: func.func @fuses_simple_chain
// CHECK: coalesce.fused_matmul_epilogue %arg0, %arg1, %arg2 {epilogue = 1 : i32}
// CHECK-NOT: coalesce.matmul
// CHECK-NOT: coalesce.relu
func.func @fuses_simple_chain(%A: memref<4x4xf32>, %B: memref<4x4xf32>,
                              %D: memref<4x4xf32>) {
  %C = memref.alloc() : memref<4x4xf32>
  coalesce.matmul %A, %B, %C : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>
  coalesce.relu %C, %D : memref<4x4xf32>, memref<4x4xf32>
  return
}

// -----

// A second consumer reads %C. Fusing would leave that reader observing a
// buffer that is never written, so the rewrite must not fire.

// CHECK-LABEL: func.func @no_fuse_second_consumer
// CHECK: coalesce.matmul
// CHECK: coalesce.relu
// CHECK-NOT: coalesce.fused_matmul_epilogue
func.func @no_fuse_second_consumer(%A: memref<4x4xf32>, %B: memref<4x4xf32>,
                                   %D: memref<4x4xf32>, %E: memref<4x4xf32>) {
  %C = memref.alloc() : memref<4x4xf32>
  coalesce.matmul %A, %B, %C : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>
  coalesce.relu %C, %D : memref<4x4xf32>, memref<4x4xf32>
  coalesce.relu %C, %E : memref<4x4xf32>, memref<4x4xf32>
  return
}

// -----

// Two matmuls write %C. Which one to fuse is ambiguous, and picking either
// would change which result reaches the relu.

// CHECK-LABEL: func.func @no_fuse_two_producers
// CHECK-COUNT-2: coalesce.matmul
// CHECK-NOT: coalesce.fused_matmul_epilogue
func.func @no_fuse_two_producers(%A: memref<4x4xf32>, %B: memref<4x4xf32>,
                                 %D: memref<4x4xf32>) {
  %C = memref.alloc() : memref<4x4xf32>
  coalesce.matmul %A, %B, %C : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>
  coalesce.matmul %B, %A, %C : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>
  coalesce.relu %C, %D : memref<4x4xf32>, memref<4x4xf32>
  return
}