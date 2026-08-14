// RUN: coalesce-opt %s | coalesce-opt | FileCheck %s

module {
    // CHECK-LABEL: func @bar()
    func.func @bar() {
        %0 = arith.constant 1 : i32
        // CHECK: %{{.*}} = coalesce.foo %{{.*}} : i32
        %res = coalesce.foo %0 : i32
        return
    }

    // CHECK-LABEL: func @coalesce_types(%arg0: !coalesce.custom<"10">)
    func.func @coalesce_types(%arg0: !coalesce.custom<"10">) {
        return
    }
}
