# Copyright 2026 Keven Crick
# Licensed under the Apache License, Version 2.0.
"""Clean ctypes bindings to libexact_4bit_head.so."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional

_DEFAULT_LIB = Path(__file__).resolve().parents[2] / "build" / "libexact_4bit_head.so"


class Exact4BitHeadLib:
    """Thin ctypes handle around the C ABI in csrc/exact_4bit_head.h."""

    def __init__(self, lib_path: Optional[str | Path] = None) -> None:
        path = Path(lib_path) if lib_path is not None else _DEFAULT_LIB
        if not path.exists():
            raise FileNotFoundError(f"Shared library not found: {path}. Run `make` first.")
        self.path = path
        self.cdll = ctypes.CDLL(str(path))
        self._bind()

    def _bind(self) -> None:
        c_i32 = ctypes.c_int32
        c_vp = ctypes.c_void_p
        self.cdll.e4h_build_flags.argtypes = []
        self.cdll.e4h_build_flags.restype = ctypes.c_char_p
        self.cdll.e4h_cuda_compiler_version.argtypes = []
        self.cdll.e4h_cuda_compiler_version.restype = c_i32
        self.cdll.e4h_work_buffer_create.argtypes = [c_vp, c_i32, c_i32, c_i32, c_i32]
        self.cdll.e4h_work_buffer_create.restype = c_i32
        self.cdll.e4h_work_buffer_bytes.argtypes = [c_vp]
        self.cdll.e4h_work_buffer_bytes.restype = ctypes.c_size_t
        self.cdll.e4h_work_buffer_destroy.argtypes = [c_vp]
        self.cdll.e4h_work_buffer_destroy.restype = None

    def build_flags(self) -> str:
        return self.cdll.e4h_build_flags().decode("utf-8")

    def available_symbols(self) -> list[str]:
        expected = [
            "e4h_build_flags",
            "e4h_cuda_compiler_version",
            "e4h_work_buffer_create",
            "e4h_work_buffer_ensure_cublas",
            "e4h_work_buffer_bytes",
            "e4h_work_buffer_read_raw_counts",
            "e4h_work_buffer_destroy",
            "e4h_pack_bf16_q4",
            "e4h_pack_bf16_q4_ex",
            "e4h_free_bf16_q4",
            "e4h_bf16_exact_baseline",
            "e4h_bf16_cublas_baseline",
            "e4h_bf16_q4_forward",
            "e4h_bf16_q4_audit_bounds",
            "e4h_pack_bf16_i8",
            "e4h_free_bf16_i8",
            "e4h_bf16_i8_forward",
            "e4h_pack_q8_nibble",
            "e4h_free_q8_nibble",
            "e4h_q8_exact_baseline",
            "e4h_q8_nibble_forward",
            "e4h_q8_nibble_audit_bounds",
            "e4h_pack_i8_peel",
            "e4h_free_i8_peel",
            "e4h_i8_exact_baseline",
            "e4h_i8_cublas_tc_baseline",
            "e4h_i8_peel_forward",
            "e4h_i8_peel_audit_bounds",
        ]
        return [s for s in expected if hasattr(self.cdll, s)]
