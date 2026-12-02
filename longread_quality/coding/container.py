"""Binary wire format for the long-read FASTQ codec."""

import struct
import zlib
from dataclasses import dataclass

MAGIC = b"LRQ1\r\n\x1a\n"
IDENTITY = struct.Struct("<8s32s32s")
FRAME_HEADER = struct.Struct("<IQQQQ")
CHECKSUM = struct.Struct("<I")
FOOTER = struct.Struct("<QQQ32s")
FIELD_LENGTHS = struct.Struct("<IIIIB")
MODEL_FRAME = b"M"
CONSTANT_FRAME = b"C"
END = b"E"
ZERO_HASH = bytes(32)
MAX_FRAME_BYTES = 1 << 31
MAX_FRAME_READS = 65535
ENDINGS = (b"", b"\n", b"\r\n")


@dataclass(frozen=True)
class RecordSide:
    header_line: bytes
    base_line: bytes
    plus_line: bytes
    quality_ending: bytes
    bases: bytes


@dataclass(frozen=True)
class Frame:
    kind: bytes
    records: list
    quality_payload: bytes
    quality_count: int
    side_bytes: int
    framing_bytes: int


def read_exact(stream, size):
    if not 0 <= size <= MAX_FRAME_BYTES:
        raise ValueError("invalid container field size")
    # Bound the allocation caused by a truncated input with an invalid length.
    remaining = size
    pieces = []
    while remaining:
        part = stream.read(min(remaining, 1 << 20))
        if not part:
            raise ValueError("truncated long-read container")
        pieces.append(part)
        remaining -= len(part)
    return b"".join(pieces)


def write_identity(stream, model_sha, runtime_sha):
    stream.write(IDENTITY.pack(MAGIC, model_sha, runtime_sha))


def read_identity(stream):
    magic, model_sha, runtime_sha = IDENTITY.unpack(read_exact(stream, IDENTITY.size))
    if magic != MAGIC:
        raise ValueError("unsupported long-read container version")
    if (model_sha == ZERO_HASH) != (runtime_sha == ZERO_HASH):
        raise ValueError("inconsistent long-read container identity")
    return model_sha, runtime_sha


def _pack_records(records):
    packed = bytearray()
    for record in records:
        if record.quality_ending not in ENDINGS:
            raise ValueError("unsupported FASTQ line ending")
        packed.extend(FIELD_LENGTHS.pack(
            len(record.header_line), len(record.base_line), len(record.plus_line),
            len(record.bases), ENDINGS.index(record.quality_ending),
        ))
        packed.extend(record.header_line)
        packed.extend(record.base_line)
        packed.extend(record.plus_line)
    return packed


def _unpack_records(packed, count):
    records = []
    cursor = 0
    for _ in range(count):
        if len(packed) - cursor < FIELD_LENGTHS.size:
            raise ValueError("truncated FASTQ framing in container")
        head_length, base_length, plus_length, length, ending = FIELD_LENGTHS.unpack_from(
            packed, cursor
        )
        cursor += FIELD_LENGTHS.size
        head_end = cursor + head_length
        base_end = head_end + base_length
        plus_end = base_end + plus_length
        if plus_end > len(packed) or ending >= len(ENDINGS) or length > base_length:
            raise ValueError("invalid FASTQ framing in container")
        header_line = packed[cursor:head_end]
        base_line = packed[head_end:base_end]
        plus_line = packed[base_end:plus_end]
        if (
            not header_line.startswith(b"@") or not header_line.endswith(b"\n")
            or base_line[length:] not in ENDINGS[1:]
            or not plus_line.startswith(b"+") or not plus_line.endswith(b"\n")
        ):
            raise ValueError("invalid FASTQ record in container")
        records.append(RecordSide(
            header_line, base_line, plus_line, ENDINGS[ending], base_line[:length]
        ))
        cursor = plus_end
    if cursor != len(packed):
        raise ValueError("trailing FASTQ side data")
    return records


def write_frame(stream, kind, records, payload):
    packed = _pack_records(records)
    side = zlib.compress(packed, level=6)
    count = sum(len(record.bases) for record in records)
    if kind not in (MODEL_FRAME, CONSTANT_FRAME) or not 1 <= len(records) <= MAX_FRAME_READS:
        raise ValueError("invalid long-read frame type or record count")
    if max(len(packed), len(side), len(payload)) > MAX_FRAME_BYTES:
        raise ValueError("long-read frame exceeds container limit")
    header = kind + FRAME_HEADER.pack(len(records), count, len(packed), len(side), len(payload))
    crc = zlib.crc32(payload, zlib.crc32(side, zlib.crc32(header)))
    stream.write(header)
    stream.write(CHECKSUM.pack(crc))
    stream.write(side)
    stream.write(payload)
    return len(side), len(header) + CHECKSUM.size


def read_frame(stream):
    kind = read_exact(stream, 1)
    if kind == END:
        footer = FOOTER.unpack(read_exact(stream, FOOTER.size))
        if stream.read(1):
            raise ValueError("trailing bytes after long-read footer")
        return footer
    if kind not in (MODEL_FRAME, CONSTANT_FRAME):
        raise ValueError("invalid long-read frame kind")
    header = read_exact(stream, FRAME_HEADER.size)
    count, q_count, side_raw, side_size, q_size = FRAME_HEADER.unpack(header)
    if (
        not 1 <= count <= MAX_FRAME_READS
        or not 0 < side_size <= MAX_FRAME_BYTES
        or not count * FIELD_LENGTHS.size <= side_raw <= MAX_FRAME_BYTES
        or not q_count <= side_raw
        or not q_size <= MAX_FRAME_BYTES
        or (kind == CONSTANT_FRAME and q_size != int(q_count != 0))
        or (kind == MODEL_FRAME and (q_count == 0 or q_size == 0))
    ):
        raise ValueError("invalid long-read frame sizes")
    expected_crc, = CHECKSUM.unpack(read_exact(stream, CHECKSUM.size))
    side = read_exact(stream, side_size)
    payload = read_exact(stream, q_size)
    seen_crc = zlib.crc32(payload, zlib.crc32(side, zlib.crc32(header, zlib.crc32(kind))))
    if seen_crc != expected_crc:
        raise ValueError("long-read frame CRC mismatch")
    try:
        inflater = zlib.decompressobj()
        packed = inflater.decompress(side, side_raw + 1)
    except zlib.error as exc:
        raise ValueError("invalid compressed FASTQ side data") from exc
    if len(packed) != side_raw or not inflater.eof or inflater.unused_data:
        raise ValueError("compressed FASTQ side length mismatch")
    records = _unpack_records(packed, count)
    if sum(len(record.bases) for record in records) != q_count:
        raise ValueError("FASTQ side lengths disagree with quality count")
    return Frame(kind, records, payload, q_count, side_size, 1 + len(header) + CHECKSUM.size)


def write_footer(stream, frame_count, read_count, quality_count, source_sha):
    stream.write(END)
    stream.write(FOOTER.pack(frame_count, read_count, quality_count, source_sha))
