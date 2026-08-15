def Coalesce_FusedMatmulEpilogueOp : Coalesce_Op<"fused_matmul_epilogue"> {
    let summary = "Matmul with a fused elementwise epilogue";
    let description = [{
        Computes `out = epilogue(lhs * rhs)` in a single operation, avoiding
        the intermediate buffer a separate matmul and elementwise op would
        require. The `epilogue` attribute selects which elementwise function
        is applied.
    }];

    let arguments = (ins Arg<AnyMemRef, "lhs", [MemRead]>:$lhs,
                         Arg<AnyMemRef, "rhs", [MemRead]>:$rhs,
                         Arg<AnyMemRef, "out", [MemWrite]>:$out,
                         EpilogueKind:$epilogue);

    let assemblyFormat = [{
        $lhs `,` $rhs `,` $out attr-dict
        `:` type($lhs) `,` type($rhs) `,` type($out)
    }];
}