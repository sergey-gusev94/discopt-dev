"""Floating-point premises for Discopt's numerical certificates."""

from __future__ import annotations

import ctypes
from functools import lru_cache
import platform
import sys


@lru_cache(maxsize=1)
def _glibc():
    """Load the glibc reader once, but always read the calling thread's state."""
    info = sys.float_info
    if (
        sys.platform != "linux"
        or platform.machine() not in ("x86_64", "AMD64")
        or (info.radix, info.mant_dig, info.max_exp) != (2, 53, 1024)
    ):
        return None, None
    try:
        libc = ctypes.CDLL(None)
        libc.gnu_get_libc_version.restype = ctypes.c_char_p
        return libc.fegetenv, libc.gnu_get_libc_version().decode("ascii")
    except (AttributeError, OSError, UnicodeError):
        return None, None


def glibc_version() -> str | None:
    """Version of the supported glibc ABI, if available."""
    return _glibc()[1]


def standard_float_environment() -> bool:
    """Whether this thread uses nearest rounding, gradual underflow and masked traps.

    In glibc's x86-64 fenv_t, the x87 control word starts at byte 0 and
    SSE's MXCSR at byte 28. Reading them uses no floating-point arithmetic.
    """
    read, _ = _glibc()
    if read is None:
        return False
    env = ctypes.create_string_buffer(32)
    if read(env) != 0:
        return False
    control = int.from_bytes(env.raw[:2], "little")
    mxcsr = int.from_bytes(env.raw[28:32], "little")
    return (
        control & 0x0C3F == 0x003F  # x87 rounding and exception masks
        and mxcsr & 0xE040 == 0  # SSE rounding, flush-to-zero, denormals-are-zero
        and mxcsr & 0x1F80 == 0x1F80  # SSE exception masks
    )
