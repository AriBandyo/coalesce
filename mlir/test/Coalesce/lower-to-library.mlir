// RUN: coalesce-opt %s --coalesce-fuse-epilogue --coalesce-lower-to-library --split-input-file | FileCheck %s

// CHECK-LABEL: func.func private @coalesce_matmul_relu
// CHECK-LABEL: func.func @lowers_to_call
// CHECK: call @coalesce_matmul_relu(%arg0, %arg1, %arg2)
// CHECK-NOT: coalesce.fused_matmul_epilogue
func.func @lowers_to_call(%A: memref<4x4xf32>, %B: memref<4x4xf32>,
                          %D: memref<4x4xf32>) {
  %C = memref.alloc() : memref<4x4xf32>
  coalesce.matmul %A, %B, %C : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>
  coalesce.relu %C, %D : memref<4x4xf32>, memref<4x4xf32>
  return
}

// -----

// Two fused ops share one entry point. The declaration must be emitted once,
// or the module fails symbol verification.

// CHECK-COUNT-1: func.func private @coalesce_matmul_relu
// CHECK-LABEL: func.func @declares_entry_point_once
// CHECK-COUNT-2: call @coalesce_matmul_relu
func.func @declares_entry_point_once(%A: memref<4x4xf32>, %B: memref<4x4xf32>,
                                     %D: memref<4x4xf32>, %E: memref<4x4xf32>) {
  %C1 = memref.alloc() : memref<4x4xf32>
  coalesce.matmul %A, %B, %C1 : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>
  coalesce.relu %C1, %D : memref<4x4xf32>, memref<4x4xf32>
  %C2 = memref.alloc() : memref<4x4xf32>
  coalesce.matmul %B, %A, %C2 : memref<4x4xf32>, memref<4x4xf32>, memref<4x4xf32>
  coalesce.relu %C2, %E : memref<4x4xf32>, memref<4x4xf32>
  return
}