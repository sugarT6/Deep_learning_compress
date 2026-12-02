"""Build and call the long-read C++ arithmetic encoder and decoder.

A stream begins with the LAR1 magic, a uint64 symbol count, and a uint64
meaningful bit count, all little-endian. The arithmetic body uses MSB-first
bits, zero padding in the final byte, and zero extension for decoding.
The enclosing codec frame supplies the checksum.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import shlex
import stat
import struct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np


class RangeCodingError(ValueError):
    """Invalid arithmetic stream, CDF, or coder state."""


_MAGIC = b"LAR1"
_HEADER = struct.Struct("<4sQQ")
_SOURCE = Path(__file__).with_name("native") / "arithmetic.cpp"


def build_native() -> Path:
    """Compile into a private, source-hashed cache for the current platform."""
    uid = os.getuid()
    cache = Path(tempfile.gettempdir()) / f"longread-quality-native-{uid}"
    cache.mkdir(mode=0o700, exist_ok=True)
    info = cache.lstat()
    if not stat.S_ISDIR(info.st_mode) or info.st_uid != uid or info.st_mode & 0o077:
        raise RuntimeError(f"native build cache must be a private directory: {cache}")

    digest = hashlib.sha256(_SOURCE.read_bytes()).hexdigest()[:16]
    target = cache / f"arithmetic-{platform.system()}-{platform.machine()}-{digest}.so"
    if target.is_file():
        return target

    compiler = shlex.split(os.environ.get("CXX", "c++"))
    if not compiler:
        raise RuntimeError("CXX must name a C++ compiler")
    with tempfile.TemporaryDirectory(dir=cache) as directory:
        staged = Path(directory) / target.name
        command = [*compiler, "-std=c++14", "-O3", "-shared", "-fPIC",
                   str(_SOURCE), "-o", str(staged)]
        try:
            subprocess.run(command, check=True, capture_output=True, text=True)
        except FileNotFoundError as exc:
            raise RuntimeError(f"C++ compiler not found: {compiler[0]}") from exc
        except subprocess.CalledProcessError as exc:
            raise RuntimeError(f"native arithmetic build failed:\n{exc.stderr}") from exc
        os.replace(staged, target)
    return target


@lru_cache(maxsize=1)
def _library() -> ctypes.CDLL:
    library = ctypes.CDLL(str(build_native()))
    pointer = ctypes.c_void_p
    size = ctypes.c_size_t
    u64 = ctypes.c_uint64
    signatures = {
        "lr_arithmetic_abi": ([], ctypes.c_uint),
        "lr_encoder_open": ([], pointer),
        "lr_encoder_close": ([pointer], None),
        "lr_encoder_write": ([pointer, pointer, pointer, size, size], ctypes.c_int),
        "lr_encoder_finish": ([pointer, ctypes.POINTER(pointer), ctypes.POINTER(size),
                               ctypes.POINTER(u64), ctypes.POINTER(u64)], ctypes.c_int),
        "lr_decoder_open": ([pointer, u64, u64], pointer),
        "lr_decoder_close": ([pointer], None),
        "lr_decoder_read": ([pointer, pointer, pointer, size, size], ctypes.c_int),
    }
    for name, (arguments, result) in signatures.items():
        function = getattr(library, name)
        function.argtypes = arguments
        function.restype = result
    if library.lr_arithmetic_abi() != 1:
        raise RuntimeError("native arithmetic library ABI mismatch")
    return library


def _integers(values, dimensions: int) -> np.ndarray:
    array = np.asarray(values)
    if array.ndim != dimensions or array.dtype.kind not in "iu":
        raise RangeCodingError(f"expected a {dimensions}D integer array")
    return np.require(array, dtype=np.int64, requirements=["C", "A"])


def _cdf_matrix(cdfs) -> np.ndarray:
    matrix = _integers(cdfs, 2)
    if matrix.shape[1] < 2:
        raise RangeCodingError("CDFs require at least two boundaries per row")
    return matrix


def _check_status(status: int) -> None:
    if status == 0:
        return
    if status == 4:
        raise MemoryError("native arithmetic coder could not allocate output")
    messages = {
        1: "CDF must start at zero, be non-decreasing, and have total 1 through 65536",
        2: "symbol is out of range or has zero probability in its CDF",
        3: "arithmetic coder state or stream is invalid",
    }
    raise RangeCodingError(messages.get(status, f"unknown native arithmetic status {status}"))


class _Coder:
    _handle = None

    def _open_handle(self):
        if self._handle is None:
            raise RangeCodingError("arithmetic coder is closed")
        return self._handle

    def close(self) -> None:
        if self._handle is not None:
            self._release(self._handle)
            self._handle = None

    def __enter__(self):
        self._open_handle()
        return self

    def __exit__(self, *_):
        self.close()

    def __del__(self):
        self.close()


class RangeEncoder(_Coder):
    """Append batches to a single C++ encoder and finalize the stream."""

    def __init__(self):
        self._library = _library()
        self._release = self._library.lr_encoder_close
        self._handle = self._library.lr_encoder_open()
        if self._handle is None:
            raise MemoryError("could not create range encoder")
        self._finished = None

    def encode(self, cdfs: np.ndarray, symbols: np.ndarray) -> None:
        handle = self._open_handle()
        if self._finished is not None:
            raise RangeCodingError("range encoder is already finalized")
        matrix = _cdf_matrix(cdfs)
        symbols = _integers(symbols, 1)
        rows, columns = matrix.shape
        if len(symbols) != rows:
            raise RangeCodingError("symbol and CDF row counts differ")
        _check_status(self._library.lr_encoder_write(
            handle, matrix.ctypes.data, symbols.ctypes.data, rows, columns))

    def finish(self) -> bytes:
        handle = self._open_handle()
        if self._finished is None:
            body = ctypes.c_void_p()
            size = ctypes.c_size_t()
            bits = ctypes.c_uint64()
            symbols = ctypes.c_uint64()
            _check_status(self._library.lr_encoder_finish(
                handle, ctypes.byref(body), ctypes.byref(size),
                ctypes.byref(bits), ctypes.byref(symbols)))
            header = _HEADER.pack(_MAGIC, symbols.value, bits.value)
            self._finished = header + (ctypes.string_at(body, size.value) if size.value else b"")
        return self._finished


class RangeDecoder(_Coder):
    """Decode synchronized batches from an LAR1 stream."""

    def __init__(self, payload: bytes):
        if not isinstance(payload, (bytes, bytearray, memoryview)):
            raise RangeCodingError("arithmetic stream must be bytes-like")
        self._payload = bytes(payload)
        if len(self._payload) < _HEADER.size:
            raise RangeCodingError("truncated arithmetic stream header")
        magic, self.symbol_count, bits = _HEADER.unpack_from(self._payload)
        if magic != _MAGIC:
            raise RangeCodingError("unrecognized arithmetic stream format")
        if len(self._payload) != _HEADER.size + (bits + 7) // 8:
            raise RangeCodingError("arithmetic stream length differs from its header")
        if self.symbol_count == 0 and bits != 0:
            raise RangeCodingError("empty arithmetic stream contains data bits")
        if self.symbol_count and not 2 <= bits <= 32 * self.symbol_count + 2:
            raise RangeCodingError("arithmetic stream bit count is inconsistent")
        padding = -bits % 8
        if padding and self._payload[-1] & ((1 << padding) - 1):
            raise RangeCodingError("nonzero arithmetic stream padding")

        self._library = _library()
        self._release = self._library.lr_decoder_close
        # The native reader borrows the body. Keep both Python objects alive.
        self._buffer = ctypes.c_char_p(self._payload)
        address = ctypes.cast(self._buffer, ctypes.c_void_p).value + _HEADER.size
        self._handle = self._library.lr_decoder_open(address, bits, self.symbol_count)
        if self._handle is None:
            raise MemoryError("could not create range decoder")
        self.decoded_count = 0

    def decode(self, cdfs: np.ndarray) -> np.ndarray:
        handle = self._open_handle()
        matrix = _cdf_matrix(cdfs)
        rows, columns = matrix.shape
        if rows > self.symbol_count - self.decoded_count:
            raise RangeCodingError("too few undecoded symbols in arithmetic stream")
        symbols = np.empty(rows, dtype=np.int64)
        _check_status(self._library.lr_decoder_read(
            handle, matrix.ctypes.data, symbols.ctypes.data, rows, columns))
        self.decoded_count += rows
        return symbols

    def finish(self) -> None:
        self._open_handle()
        if self.decoded_count != self.symbol_count:
            raise RangeCodingError(f"decoded {self.decoded_count} of {self.symbol_count} symbols")


if __name__ == "__main__":
    print(build_native())
