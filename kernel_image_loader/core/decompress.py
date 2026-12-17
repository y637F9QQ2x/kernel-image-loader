"""Recognizing and decoding the compressed streams a kernel image carries.

gzip (RFC 1952), xz, LZMA "alone" and bzip2 are decoded with the standard
library, in chunks of at most :data:`CHUNK` output bytes with a running total
(:class:`~.errors.LimitError` past ``max_out``) and a cancellation poll per
chunk; liblzma gets a memory limit (:data:`LZMA_MEMLIMIT`), so a stream that
declares a huge dictionary is refused instead of allocated.  The LZ4 legacy
frame (``lz4 -l``, the kernel's ``Image.lz4``) is decoded in pure Python from
the public LZ4 frame and block format descriptions.  zstd frames are measured
from their headers (RFC 8878) and handed, exactly delimited and with a proven
output bound, to an external decoder (Binary Ninja's Zstd transform in the
plugin).  An xz stream with a filter Python's ``lzma`` does not know goes to
an external xz decoder only after its exact output size has been read from
the LZMA2 chunk headers (xz file format specification).  lzop payloads are
recognized and refused.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass
from typing import Callable, Mapping, Optional, Tuple

try:
    import bz2
except ImportError:  # a Python built without the _bz2 extension: bzip2 payloads are reported, not decoded
    bz2 = None  # type: ignore[assignment]
try:
    import lzma
except ImportError:  # a Python built without the _lzma extension: xz needs the external decoder, LZMA is reported
    lzma = None  # type: ignore[assignment]

from .errors import AnalysisCancelled, LimitError, ParseError, UnsupportedError
from .reader import ByteReader, Ticker, find_iter, poll

__all__ = ["CHUNK", "CODECS", "LZ4_BLOCK_MAX", "LZ4_LEGACY_MAGIC", "LZMA_MEMLIMIT", "MAGICS", "MAX_DICTIONARY",
           "MAX_OUTPUT", "Decoded", "Decoder", "XzStream", "ZstdFrame", "decode_stream", "lz4_block", "lz4_legacy",
           "sniff", "size_trailer", "xz_stream_size", "xz_uncompressed_size", "zstd_frame_size"]

#: Hard cap on the output of one stream.
MAX_OUTPUT = 256 << 20
#: Output bytes produced between two cancellation polls of the standard-library decoders.
CHUNK = 1 << 20
#: Input bytes handed to a standard-library decoder at once.
IN_CHUNK = 1 << 20
#: Memory liblzma may use for one stream: a 256 MiB dictionary and its state (kernel builds use 64 MiB or less).
LZMA_MEMLIMIT = (256 + 32) << 20
#: Largest LZMA dictionary :func:`sniff` accepts.
MAX_DICTIONARY = 1 << 28
#: The LZ4 legacy frame's fixed block size (output of one block).
LZ4_BLOCK_MAX = 8 << 20
#: LZ4_compressBound(8 MiB): the largest compressed size of one legacy block.
LZ4_BOUND = LZ4_BLOCK_MAX + LZ4_BLOCK_MAX // 255 + 16
LZ4_LEGACY_MAGIC = 0x184C2102
ZSTD_MAGIC = b"\x28\xb5\x2f\xfd"
ZSTD_BLOCK_MAX = 128 << 10
#: Most zstd blocks per KiB of the output cap (plus :data:`EXTRA_BLOCKS`): encoders fill 128 KiB blocks.
ZSTD_BLOCKS_PER_KIB = 1
#: Most LZMA2 chunks per 4 KiB of the output cap (plus :data:`EXTRA_BLOCKS`): liblzma writes 64 KiB to 2 MiB chunks.
LZMA2_CHUNKS_PER_4KIB = 1
EXTRA_BLOCKS = 64
XZ_MAGIC = b"\xfd7zXZ\x00"
#: The xz filter ID of LZMA2, the last filter of every block liblzma writes.
XZ_LZMA2 = 0x21
#: The size of an xz block's check field, by the check type in the stream flags.
XZ_CHECK_SIZES = (0, 4, 4, 4, 8, 8, 8, 16, 16, 16, 32, 32, 32, 64, 64, 64)
LZOP_MAGIC = b"\x89LZO\x00\r\n\x1a\n"
_FF_RUN = b"\xff" * 4096
_LZMA_ERRORS: Tuple[type, ...] = (lzma.LZMAError,) if lzma is not None else ()

#: Codec names and the magic bytes a stream of that codec starts with (in search order).
MAGICS: Tuple[Tuple[str, bytes], ...] = (
    ("gzip", b"\x1f\x8b\x08"),
    ("xz", XZ_MAGIC),
    ("lzma", b"\x5d\x00\x00"),
    ("bzip2", b"BZh"),
    ("lz4", b"\x02\x21\x4c\x18"),
    ("zstd", ZSTD_MAGIC),
    ("lzo", LZOP_MAGIC),
)
CODECS = tuple(name for name, _magic in MAGICS)

Decoder = Callable[[bytes, int], bytes]
Progress = Optional[Callable[[str], None]]
ShouldCancel = Optional[Callable[[], bool]]


@dataclass(frozen=True, slots=True)
class Decoded:
    """The output of one stream and how many input bytes it spanned; ``complete`` is False when it was cut short."""

    data: bytes
    consumed: int
    complete: bool = True
    note: str = ""


def _is_dictionary_size(value: int) -> bool:
    if value < 4096 or value > MAX_DICTIONARY:
        return False
    low = value & -value
    return value == low or value == low * 3


def sniff(data: bytes, offset: int) -> Optional[str]:
    """The codec whose stream plausibly starts at ``offset`` (magic plus header sanity), else ``None``."""
    reader = ByteReader(data)
    head = bytes(reader.view[offset:offset + 16]) if 0 <= offset <= reader.size else b""
    if head.startswith(b"\x1f\x8b\x08") and len(head) >= 10:
        return "gzip" if head[3] & 0xE0 == 0 else None
    if head.startswith(XZ_MAGIC) and len(head) >= 12:
        return "xz" if head[6] == 0 and head[7] in (0x00, 0x01, 0x04, 0x0A) else None
    if head.startswith(b"\x5d\x00\x00") and len(head) >= 13:
        dictionary = int.from_bytes(head[1:5], "little")
        size = int.from_bytes(head[5:13], "little")
        if _is_dictionary_size(dictionary) and (size == (1 << 64) - 1 or 0 < size <= MAX_OUTPUT << 2):
            return "lzma"
        return None
    if head.startswith(b"BZh") and len(head) >= 10:
        return "bzip2" if 0x31 <= head[3] <= 0x39 and head[4:10] == b"1AY&SY" else None
    if head.startswith(b"\x02\x21\x4c\x18") and len(head) >= 8:
        first = int.from_bytes(head[4:8], "little")
        return "lz4" if 0 < first <= LZ4_BOUND else None
    if head.startswith(ZSTD_MAGIC) and len(head) >= 6:
        return "zstd" if head[4] & 0x08 == 0 else None
    if head.startswith(LZOP_MAGIC):
        return "lzo"
    return None


def size_trailer(data: bytes, end: int) -> Optional[int]:
    """The little-endian 32-bit size the kernel's build appends after a compressed payload (``None`` past the end)."""
    reader = ByteReader(data)
    return reader.u32(end) if reader.contains(end, 4) else None


# --------------------------------------------------------------------------- standard-library codecs


def _room(max_out: int, produced: int) -> int:
    """Output to ask a decoder for: a chunk, or one byte more than the cap allows (to detect going over it)."""
    return max(1, min(CHUNK, max_out - produced + 1))


def _report(progress: Progress, kind: str, produced: int) -> None:
    if progress is not None:
        progress(f"Decompressing {kind} ({produced >> 20} MiB)")


def _memory_limited(message: str) -> bool:
    return "memory usage limit" in message.lower()


def _zlib_stream(data: bytes, offset: int, max_out: int, should_cancel: ShouldCancel, progress: Progress) -> Decoded:
    decoder = zlib.decompressobj(31)
    out = bytearray()
    position = offset
    end = len(data)
    tail = b""
    try:
        while not decoder.eof:
            poll(should_cancel)
            if not tail and position < end:
                tail = data[position:position + IN_CHUNK]
                position += len(tail)
            piece = decoder.decompress(tail, _room(max_out, len(out)))
            tail = decoder.unconsumed_tail
            out += piece
            if len(out) > max_out:
                raise LimitError(f"gzip stream decompresses to more than {max_out} bytes", offset)
            if not piece and not tail and position >= end:
                break
            _report(progress, "gzip", len(out))
    except zlib.error as exc:
        raise ParseError(f"corrupt gzip stream: {exc}", offset) from None
    if not decoder.eof:
        if not out:
            raise ParseError("truncated gzip stream", offset)
        return Decoded(bytes(out), position - offset, False, "the gzip stream is truncated")
    return Decoded(bytes(out), position - offset - len(decoder.unused_data))


def _chunked(kind: str, decoder, data: bytes, offset: int, max_out: int, should_cancel: ShouldCancel,
             progress: Progress) -> Decoded:
    """Drive an ``lzma``/``bz2`` decompressor object (``needs_input``/``eof``/``unused_data``) in bounded chunks."""
    out = bytearray()
    position = offset
    end = len(data)
    while not decoder.eof:
        poll(should_cancel)
        if decoder.needs_input:
            if position >= end:
                break
            chunk = data[position:position + IN_CHUNK]
            position += len(chunk)
        else:
            chunk = b""
        out += decoder.decompress(chunk, _room(max_out, len(out)))
        if len(out) > max_out:
            raise LimitError(f"{kind} stream decompresses to more than {max_out} bytes", offset)
        _report(progress, kind, len(out))
    if not decoder.eof:
        if not out:
            raise ParseError(f"truncated {kind} stream", offset)
        return Decoded(bytes(out), position - offset, False, f"the {kind} stream is truncated")
    return Decoded(bytes(out), position - offset - len(decoder.unused_data))


def _external(name: str, external: Optional[Mapping[str, Decoder]], stream: bytes, max_out: int,
              offset: int) -> bytes:
    """Run the injected decoder ``name`` on ``stream``; the caller has proved the output fits ``max_out``."""
    decode = (external or {}).get(name)
    if decode is None:
        raise UnsupportedError(f"a {name} payload needs Binary Ninja's {name} transform, which is not available",
                               offset)
    try:
        result = decode(stream, max_out)
    except (AnalysisCancelled, LimitError, ParseError):
        raise
    except Exception as exc:  # an injected decoder may fail in any way: it is data-dependent, not a bug here
        raise ParseError(f"the {name} decoder failed: {type(exc).__name__}: {exc}", offset) from None
    if not isinstance(result, (bytes, bytearray)) or not result:
        raise ParseError(f"the {name} decoder could not decode the stream", offset)
    if len(result) > max_out:
        raise LimitError(f"{name} stream decompresses to more than {max_out} bytes", offset)
    return bytes(result)


# --------------------------------------------------------------------------- xz


@dataclass(frozen=True, slots=True)
class XzStream:
    """An xz stream's length (to the end of its footer), its uncompressed size by the index, and the index offset."""

    size: int
    uncompressed: int
    index: int


def _varint(reader: ByteReader, position: int) -> Tuple[int, int]:
    value = 0
    for shift in range(0, 63, 7):
        byte = reader.u8(position)
        position += 1
        value |= (byte & 0x7F) << shift
        if not byte & 0x80:
            return value, position
    raise ParseError("overlong xz index integer", position)


def xz_stream_size(data: bytes, offset: int, *, should_cancel: ShouldCancel = None) -> XzStream:
    """The length of the xz stream at ``offset`` (to its footer) and its uncompressed size from the index.

    The footer is found by its ``YZ`` magic and checked by its CRC32, its
    stream flags (equal to the header's) and the index it points back to.
    The index's sizes are not trusted for anything but a consistency check.
    """
    reader = ByteReader(data)
    if reader.bytes_at(offset, 6) != XZ_MAGIC:
        raise ParseError("not an xz stream", offset)
    flags = reader.bytes_at(offset + 6, 2)
    for hit in find_iter(data, b"YZ", offset + 24, limit=4096, should_cancel=should_cancel):
        footer = hit + 2 - 12
        if (hit + 2 - offset) % 4 or reader.bytes_at(footer + 8, 2) != flags:
            continue
        if zlib.crc32(reader.bytes_at(footer + 4, 6)) != reader.u32(footer):
            continue
        backward = (int.from_bytes(reader.bytes_at(footer + 4, 4), "little") + 1) * 4
        index = footer - backward
        if index < offset + 12 or reader.u8(index) != 0:
            continue
        count, position = _varint(reader, index + 1)
        if 2 * count > backward:
            continue
        total = 0
        ticker = Ticker(should_cancel)
        for _record in range(count):
            ticker.tick()
            _unpadded, position = _varint(reader, position)
            size, position = _varint(reader, position)
            total += size
            if position > footer:
                break
        else:
            return XzStream(hit + 2 - offset, total, index)
    raise ParseError("no xz stream footer found", offset)


def _be16(reader: ByteReader, position: int) -> int:
    return int.from_bytes(reader.bytes_at(position, 2), "big")


def xz_uncompressed_size(data: bytes, offset: int, stream: Optional[XzStream] = None, max_out: int = MAX_OUTPUT, *,
                         should_cancel: ShouldCancel = None) -> int:
    """The exact output size of the xz stream at ``offset``, summed from its LZMA2 chunk headers.

    Nothing is decoded: every LZMA2 chunk header states how many bytes the
    chunk unpacks to, and the filters liblzma places before LZMA2 (delta and
    the branch converters) keep the size.  Each block header's CRC32 is
    checked, its last filter must be LZMA2, and the blocks must end exactly
    at the index.  A total over ``max_out``, or more chunks than such an
    output can need, raises :class:`LimitError` as soon as it is seen.
    """
    reader = ByteReader(data)
    if stream is None:
        stream = xz_stream_size(data, offset, should_cancel=should_cancel)
    check = XZ_CHECK_SIZES[reader.u8(offset + 7) & 0x0F]
    chunk_cap = max_out // 4096 * LZMA2_CHUNKS_PER_4KIB + EXTRA_BLOCKS
    position = offset + 12
    total = chunks = 0
    ticker = Ticker(should_cancel)
    while True:
        ticker.tick()
        if position > stream.index:
            raise ParseError("the xz blocks run past the index", position)
        size_byte = reader.u8(position)
        if size_byte == 0:
            if position != stream.index:
                raise ParseError("the xz index is not where the stream footer says", position)
            return total
        header = (size_byte + 1) * 4
        reader.check(position, header)
        if zlib.crc32(reader.bytes_at(position, header - 4)) != reader.u32(position + header - 4):
            raise ParseError("xz block header CRC32 mismatch", position)
        flags = reader.u8(position + 1)
        if flags & 0x3C:
            raise ParseError("xz block header sets reserved flags", position + 1)
        field = position + 2
        for present in (0x40, 0x80):  # compressed and uncompressed size: optional, not trusted
            if flags & present:
                _value, field = _varint(reader, field)
        last = -1
        for _filter in range((flags & 3) + 1):
            last, field = _varint(reader, field)
            properties, field = _varint(reader, field)
            field += properties
            if field > position + header - 4:
                raise ParseError("xz filter flags run past the block header", position)
        if last != XZ_LZMA2:
            raise UnsupportedError(f"xz block whose last filter is {last:#x}, not LZMA2", position)
        cursor = position + header
        while True:
            ticker.tick()
            control = reader.u8(cursor)
            cursor += 1
            if control == 0:
                break
            chunks += 1
            if chunks > chunk_cap:
                raise LimitError(f"xz stream has more than {chunk_cap} LZMA2 chunks", offset)
            if control in (1, 2):  # uncompressed chunk
                size = _be16(reader, cursor) + 1
                cursor += 2 + size
                total += size
            elif control >= 0x80:  # LZMA chunk: unpacked size, packed size, properties byte after a reset
                total += ((control & 0x1F) << 16) + _be16(reader, cursor) + 1
                cursor += 4 + (1 if (control >> 5) & 3 >= 2 else 0) + _be16(reader, cursor + 2) + 1
            else:
                raise ParseError(f"invalid LZMA2 chunk control byte {control:#x}", cursor - 1)
            if total > max_out:
                raise LimitError(f"xz stream decompresses to more than {max_out} bytes", offset)
            if cursor > stream.index:
                raise ParseError("LZMA2 chunks run past the xz index", cursor)
        cursor += -(cursor - position) % 4 + check
        position = cursor


def _xz(data: bytes, offset: int, max_out: int, external: Optional[Mapping[str, Decoder]],
        should_cancel: ShouldCancel, progress: Progress) -> Decoded:
    message = "this Python has no lzma module"
    if lzma is not None:
        try:
            return _chunked("xz", lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=LZMA_MEMLIMIT), data, offset,
                            max_out, should_cancel, progress)
        except lzma.LZMAError as exc:
            message = str(exc)
        if _memory_limited(message):
            raise LimitError(f"xz stream needs more than {LZMA_MEMLIMIT >> 20} MiB of memory to decode", offset)
        if "unsupported" not in message.lower():
            raise ParseError(f"corrupt xz stream: {message}", offset)
    if external is None or "xz" not in external:
        if lzma is None:
            raise UnsupportedError("an xz payload needs Python's lzma module or Binary Ninja's XZ transform; neither "
                                   "is available", offset)
        raise UnsupportedError(f"xz stream uses a filter Python's lzma cannot decode ({message})", offset)
    stream = xz_stream_size(data, offset, should_cancel=should_cancel)
    size = xz_uncompressed_size(data, offset, stream, max_out, should_cancel=should_cancel)
    if size != stream.uncompressed:
        raise ParseError(f"the xz blocks hold {size} bytes, the index says {stream.uncompressed}", offset)
    result = _external("xz", external, data[offset:offset + stream.size], max_out, offset)
    if len(result) != size:
        raise ParseError(f"the external xz decoder returned {len(result)} bytes, the stream holds {size}", offset)
    return Decoded(result, stream.size, True, "decoded by the external xz decoder")


# --------------------------------------------------------------------------- LZ4


def _lz4_length(src: bytes, position: int, end: int, limit: int) -> Tuple[int, int]:
    """A length continued by 255-bytes; one over ``limit`` raises :class:`LimitError` without reading the rest."""
    total = 15
    while True:
        if position + len(_FF_RUN) <= end and src[position:position + len(_FF_RUN)] == _FF_RUN:
            position += len(_FF_RUN)
            total += 255 * len(_FF_RUN)
        else:
            if position >= end:
                raise ParseError("LZ4 block is truncated inside a length", position)
            byte = src[position]
            position += 1
            total += byte
            if byte != 255:
                return total, position
        if total > limit:
            raise LimitError(f"LZ4 block decompresses to more than {limit} bytes")


def lz4_block(src: bytes, max_out: int, should_cancel: ShouldCancel = None) -> bytes:
    """Decode one raw LZ4 block (LZ4 Block Format) that must expand to at most ``max_out`` bytes.

    A match offset of 0 or one reaching before the output's start raises
    :class:`ParseError`; overlapping matches repeat the bytes they produce.
    """
    src = bytes(src)
    end = len(src)
    if end == 0:
        raise ParseError("LZ4 block is empty")
    out = bytearray()
    position = 0
    ticker = Ticker(should_cancel)
    while True:
        ticker.tick()
        token = src[position]
        position += 1
        count = token >> 4
        if count == 15:
            count, position = _lz4_length(src, position, end, max_out)
        if position + count > end:
            raise ParseError("LZ4 literals run past the end of the block", position)
        if len(out) + count > max_out:
            raise LimitError(f"LZ4 block decompresses to more than {max_out} bytes")
        out += src[position:position + count]
        position += count
        if position == end:
            return bytes(out)
        if position + 2 > end:
            raise ParseError("LZ4 block is truncated inside a match offset", position)
        distance = src[position] | (src[position + 1] << 8)
        position += 2
        length = token & 15
        if length == 15:
            length, position = _lz4_length(src, position, end, max_out)
        length += 4
        have = len(out)
        if distance == 0 or distance > have:
            raise ParseError(f"LZ4 match offset {distance} reaches before the output start", position)
        if have + length > max_out:
            raise LimitError(f"LZ4 block decompresses to more than {max_out} bytes")
        start = have - distance
        if length <= distance:
            out += out[start:start + length]
        else:
            pattern = bytes(out[start:])
            whole, rest = divmod(length, distance)
            out += pattern * whole + pattern[:rest]
        if position >= end:
            raise ParseError("LZ4 block ends with a match instead of literals", position)


def lz4_legacy(data: bytes, offset: int, max_out: int = MAX_OUTPUT, *, should_cancel: ShouldCancel = None,
               progress: Progress = None) -> Decoded:
    """Decode the LZ4 legacy frame at ``offset``: the magic, then blocks of a u32 size and an LZ4 block.

    Decoding stops at the end of the input, at a size of 0, at another legacy
    magic, at a size that is larger than an 8 MiB block can compress to or
    runs past the input, at the kernel's appended size (equal to the output
    so far), at a block that decodes to nothing, or at a block that does not
    decode once one block has.  Every block but the last holds 8 MiB, so a
    frame with more than ``max_out // 8 MiB + 1`` blocks raises
    :class:`LimitError` (a flood of tiny blocks ends at once).
    """
    reader = ByteReader(data)
    if reader.u32(offset) != LZ4_LEGACY_MAGIC:
        raise ParseError("not an LZ4 legacy frame", offset)
    position = offset + 4
    out = bytearray()
    blocks = 0
    cap = max_out // LZ4_BLOCK_MAX + 1
    note = ""
    while reader.contains(position, 4):
        poll(should_cancel)
        size = reader.u32(position)
        if size == 0 or size == LZ4_LEGACY_MAGIC:
            break
        if blocks and size == len(out) & 0xFFFFFFFF:
            note = "ends with the appended uncompressed size"
            break
        if size > LZ4_BOUND or not reader.contains(position + 4, size):
            break
        if blocks >= cap:
            raise LimitError(f"LZ4 stream has more than {cap} blocks: more than {max_out} bytes", offset)
        room = max_out - len(out)
        try:
            block = lz4_block(reader.view[position + 4:position + 4 + size], min(LZ4_BLOCK_MAX, room), should_cancel)
        except LimitError:
            if room <= LZ4_BLOCK_MAX:
                raise LimitError(f"LZ4 stream decompresses to more than {max_out} bytes", offset) from None
            if blocks:
                break
            raise ParseError("LZ4 legacy block expands to more than 8 MiB", position) from None
        except ParseError:
            if blocks:
                break
            raise
        if not block:
            break
        out += block
        blocks += 1
        position += 4 + size
        _report(progress, "LZ4", len(out))
    if not blocks:
        raise ParseError("LZ4 legacy frame holds no block", offset)
    return Decoded(bytes(out), position - offset, True, note)


# --------------------------------------------------------------------------- zstd


@dataclass(frozen=True, slots=True)
class ZstdFrame:
    size: int
    content_size: Optional[int]
    bound: int
    blocks: int


def zstd_frame_size(data: bytes, offset: int, max_out: int = MAX_OUTPUT, *,
                    should_cancel: ShouldCancel = None) -> ZstdFrame:
    """Measure the zstd frame at ``offset`` from its headers only (RFC 8878).

    Returns the exact frame length, the declared content size (if any) and an
    upper bound of the output: each block decodes to at most its stated size
    (Raw and RLE) or Block_Maximum_Size (Compressed).  A declared size or a
    bound over ``max_out``, or more blocks than such an output can need,
    raises :class:`LimitError` before anything is decoded; a declared size
    over the bound raises :class:`ParseError`.
    """
    reader = ByteReader(data)
    if reader.bytes_at(offset, 4) != ZSTD_MAGIC:
        raise ParseError("not a zstd frame", offset)
    descriptor = reader.u8(offset + 4)
    if descriptor & 0x08:
        raise ParseError("zstd frame header sets the reserved bit", offset + 4)
    fcs_flag = descriptor >> 6
    single = bool(descriptor & 0x20)
    checksum = bool(descriptor & 0x04)
    dictionary = (0, 1, 2, 4)[descriptor & 0x03]
    position = offset + 5
    window = None
    if not single:
        byte = reader.u8(position)
        position += 1
        base = 1 << (10 + (byte >> 3))
        window = base + (base >> 3) * (byte & 7)
    reader.check(position, dictionary)
    position += dictionary
    fcs_size = (1 if single else 0, 2, 4, 8)[fcs_flag]
    content_size = None
    if fcs_size:
        content_size = int.from_bytes(reader.bytes_at(position, fcs_size), "little") + (256 if fcs_size == 2 else 0)
        position += fcs_size
        if single:
            window = content_size
    if content_size is not None and content_size > max_out:
        raise LimitError(f"zstd frame declares {content_size} bytes, more than {max_out}", offset)
    block_max = min(ZSTD_BLOCK_MAX, window if window is not None else ZSTD_BLOCK_MAX)
    block_cap = (max_out >> 10) * ZSTD_BLOCKS_PER_KIB + EXTRA_BLOCKS
    bound = 0
    blocks = 0
    ticker = Ticker(should_cancel)
    while True:
        ticker.tick()
        header = reader.uint(position, 3)
        position += 3
        last = header & 1
        kind = (header >> 1) & 3
        size = header >> 3
        if kind == 3:
            raise ParseError("zstd block of the reserved type", position - 3)
        if size > ZSTD_BLOCK_MAX:
            raise ParseError("zstd block larger than 128 KiB", position - 3)
        content = 1 if kind == 1 else size
        reader.check(position, content)
        position += content
        bound += size if kind in (0, 1) else block_max
        blocks += 1
        if bound > max_out:
            raise LimitError(f"zstd frame decompresses to more than {max_out} bytes", offset)
        if blocks > block_cap:
            raise LimitError(f"zstd frame has more than {block_cap} blocks", offset)
        if last:
            break
    if content_size is not None and content_size > bound:
        raise ParseError(f"zstd frame declares {content_size} bytes, but its blocks hold at most {bound}", offset)
    if checksum:
        reader.check(position, 4)
        position += 4
    return ZstdFrame(position - offset, content_size, bound, blocks)


# --------------------------------------------------------------------------- dispatch


def decode_stream(kind: str, data: bytes, offset: int, *, max_out: int = MAX_OUTPUT,
                  external: Optional[Mapping[str, Decoder]] = None, should_cancel: ShouldCancel = None,
                  progress: Progress = None) -> Decoded:
    """Decode the ``kind`` stream at ``offset`` of ``data`` (at most ``max_out`` output bytes)."""
    if kind not in CODECS:
        raise ValueError(f"unknown codec {kind!r}")
    if max_out <= 0:
        raise ValueError("max_out must be positive")
    if not isinstance(data, bytes):
        data = bytes(data)
    if not 0 <= offset < len(data):
        raise ParseError(f"{kind} stream offset outside the data", offset if offset >= 0 else None)
    try:
        if kind == "gzip":
            return _zlib_stream(data, offset, max_out, should_cancel, progress)
        if kind == "xz":
            return _xz(data, offset, max_out, external, should_cancel, progress)
        if kind == "lzma":
            if lzma is None:
                raise UnsupportedError("an LZMA payload needs Python's lzma module, which this Python lacks", offset)
            return _chunked("lzma", lzma.LZMADecompressor(format=lzma.FORMAT_ALONE, memlimit=LZMA_MEMLIMIT), data,
                            offset, max_out, should_cancel, progress)
        if kind == "bzip2":
            if bz2 is None:
                raise UnsupportedError("a bzip2 payload needs Python's bz2 module, which this Python lacks", offset)
            return _chunked("bzip2", bz2.BZ2Decompressor(), data, offset, max_out, should_cancel, progress)
        if kind == "lz4":
            return lz4_legacy(data, offset, max_out, should_cancel=should_cancel, progress=progress)
        if kind == "zstd":
            frame = zstd_frame_size(data, offset, max_out, should_cancel=should_cancel)
            result = _external("zstd", external, data[offset:offset + frame.size], max_out, offset)
            if frame.content_size is not None and len(result) != frame.content_size:
                raise ParseError(f"zstd output is {len(result)} bytes, the frame declares {frame.content_size}",
                                 offset)
            if len(result) > frame.bound:
                raise ParseError(f"zstd output is {len(result)} bytes, the frame's blocks hold at most {frame.bound}",
                                 offset)
            return Decoded(result, frame.size, True, "decoded by the external zstd decoder")
        raise UnsupportedError("LZO (lzop) payloads are not supported", offset)
    except _LZMA_ERRORS as exc:
        if _memory_limited(str(exc)):
            raise LimitError(f"{kind} stream needs more than {LZMA_MEMLIMIT >> 20} MiB of memory to decode",
                             offset) from None
        raise ParseError(f"corrupt {kind} stream: {exc}", offset) from None
    except MemoryError:
        raise LimitError(f"{kind} stream needs more memory than is available to decode", offset) from None
    except (OSError, EOFError, ValueError) as exc:
        raise ParseError(f"corrupt {kind} stream: {exc}", offset) from None
