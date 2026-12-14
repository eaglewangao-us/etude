"""Operator id rules: <semantic>[_<model tag>]_<precision>."""

from __future__ import annotations

import re

ID_RE = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
PRECISIONS = (
    "bf16",
    "fp16",
    "fp32",
    "tf32",
    "fp8",
    "int32",
    "int64",
    "mxfp8",
    "fp4",
    "blockscale",
    "w4a16_mxfp4",
    "w4a8",
    "w8a16_fp8",
    "w8a8_int8",
    "fp8_blockscale",
    # The block size belongs in the name: FP8 and MXFP8 block-scaled GEMMs differ by it, and
    # by nothing a reader of the id would otherwise see (gemm_fp8_block128, gemm_mxfp8_block32).
    "fp8_block128",
    "mxfp8_block32",
)


def check_id(op_id: str) -> list[str]:
    """Return a list of problems; empty means the id is valid."""
    problems = []
    if not ID_RE.match(op_id):
        problems.append(f"{op_id!r} does not match {ID_RE.pattern}")
        return problems
    if not any(op_id.endswith("_" + p) for p in PRECISIONS):
        problems.append(f"{op_id!r} does not end with a precision suffix")
    return problems
