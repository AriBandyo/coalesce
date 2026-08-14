# RUN: %python %s 2>&1 | FileCheck %s
import sys

# CHECK: Testing mlir_coalesce package
print("Testing mlir_coalesce package", file=sys.stderr)

import mlir_coalesce.ir
from mlir_coalesce.dialects import coalesce_nanobind as coalesce_d

with mlir_coalesce.ir.Context():
    coalesce_d.register_dialects()
    coalesce_module = mlir_coalesce.ir.Module.parse(
        """
    %0 = arith.constant 2 : i32
    %1 = coalesce.foo %0 : i32
    """
    )
    # CHECK: %[[C2:.*]] = arith.constant 2 : i32
    # CHECK: coalesce.foo %[[C2]] : i32
    print(str(coalesce_module), file=sys.stderr)

    custom_type = coalesce_d.CustomType.get("foo")
    # CHECK: !coalesce.custom<"foo">
    print(custom_type, file=sys.stderr)

    # CHECK: this is a fp16 type
    coalesce_d.print_fp_type(mlir_coalesce.ir.F16Type.get(), sys.stderr)
    # CHECK: this is a fp32 type
    coalesce_d.print_fp_type(mlir_coalesce.ir.F32Type.get(), sys.stderr)
    # CHECK: this is a fp64 type
    coalesce_d.print_fp_type(mlir_coalesce.ir.F64Type.get(), sys.stderr)


# CHECK: Testing mlir package
print("Testing mlir package", file=sys.stderr)

from mlir.ir import *

# CHECK-NOT: RuntimeWarning: nanobind: type '{{.*}}' was already registered!
