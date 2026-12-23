from __future__ import annotations

import bz2
import gzip
import importlib.util
import lzma
import random
import sys
import zlib
from pathlib import Path

import pytest

from kernel_image_loader.core import decompress
from kernel_image_loader.core.decompress import (LZ4_LEGACY_MAGIC, decode_stream, lz4_block, lz4_legacy, sniff,
                                                 size_trailer, xz_stream_size, xz_uncompressed_size, zstd_frame_size)
from kernel_image_loader.core.unwrap import candidates
from kernel_image_loader.core.errors import AnalysisCancelled, LimitError, ParseError, UnsupportedError

from kernelfixtures import DECODERS, compress, lz4_block_compress, size_append, zstd_decode, zstd_frame

DATA = b"".join(bytes([n % 251]) * (n % 7 + 1) for n in range(4000)) + bytes(5000) + b"tail of the kernel"
CODECS = ("gzip", "xz", "lzma", "bzip2", "lz4", "zstd")


def unknown_filter_xz(data: bytes) -> bytes:
    """An xz stream whose first filter ID is replaced by one liblzma does not know (block header CRC fixed)."""
    stream = bytearray(lzma.compress(data, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32,
                                     filters=[{"id": lzma.FILTER_X86}, {"id": lzma.FILTER_LZMA2}]))
    size = (stream[12] + 1) * 4
    position = 14 + (1 if stream[13] & 0x40 else 0) + (1 if stream[13] & 0x80 else 0)
    assert stream[position] == 0x04
    stream[position] = 0x0F
    stream[12 + size - 4:12 + size] = zlib.crc32(bytes(stream[12:12 + size - 4])).to_bytes(4, "little")
    return bytes(stream)


@pytest.mark.parametrize("codec", CODECS)
def test_round_trip_and_consumed_length(codec):
    stream = compress(codec, DATA)
    assert sniff(stream, 0) == codec
    blob = b"\xaa" * 17 + stream + b"GARBAGE AFTER THE STREAM"
    decoded = decode_stream(codec, blob, 17, external=DECODERS)
    assert decoded.data == DATA and decoded.complete
    if codec == "lz4":
        assert decoded.consumed == len(stream) - 4 and "appended" in decoded.note  # the size trailer is not part
    else:
        assert decoded.consumed == len(stream)


@pytest.mark.parametrize("codec", CODECS)
def test_output_cap(codec):
    stream = compress(codec, DATA)
    with pytest.raises(LimitError):
        decode_stream(codec, stream, 0, max_out=1000, external=DECODERS)


@pytest.mark.parametrize("codec", ("gzip", "xz", "lzma", "bzip2"))
def test_truncated_streams_keep_their_prefix(codec):
    # bzip2 decodes whole blocks only: 100 kB blocks, so the cut leaves complete ones.
    stream = bz2.compress(DATA * 12, 1) if codec == "bzip2" else compress(codec, DATA * 4)
    decoded = decode_stream(codec, stream[:len(stream) * 3 // 4], 0)
    assert not decoded.complete and "truncated" in decoded.note and DATA[:1000] == decoded.data[:1000]
    with pytest.raises(ParseError, match="truncated"):
        decode_stream(codec, stream[:12], 0)


@pytest.mark.parametrize("codec", ("gzip", "xz", "lzma", "bzip2"))
def test_corrupt_streams_are_parse_errors(codec):
    stream = bytearray(compress(codec, DATA))
    for position in range(20, len(stream) - 10, 7):
        stream[position] ^= 0x5A
    with pytest.raises(ParseError):
        decode_stream(codec, bytes(stream), 0)


def test_progress_is_reported_and_cancellation_polled():
    stream = compress("gzip", bytes(3 << 20))
    steps = []
    decode_stream("gzip", stream, 0, progress=steps.append)
    assert steps and steps[-1].startswith("Decompressing gzip")
    with pytest.raises(AnalysisCancelled):
        decode_stream("bzip2", compress("bzip2", DATA), 0, should_cancel=lambda: True)


def test_sniff_checks_more_than_the_magic():
    assert sniff(b"\x1f\x8b\x08\xe0" + bytes(10), 0) is None  # reserved flag bits
    assert sniff(b"\x1f\x8b\x08\x00", 0) is None  # too short for a header
    assert sniff(b"\xfd7zXZ\x00\x00\x07" + bytes(8), 0) is None  # unknown check type
    assert sniff(b"\x5d\x00\x00\x00\x00\x80\x00" + b"\xff" * 8, 0) is None  # 2**23 + 2**15: not a dictionary size
    assert sniff(b"\x5d\x00\x00\x80\x00" + (0).to_bytes(8, "little") + bytes(4), 0) is None  # zero size
    assert sniff(b"\x5d\x00\x00\x80\x00" + (1000).to_bytes(8, "little") + bytes(4), 0) == "lzma"
    assert sniff(b"\x5d\x00\x00\x00\x10" + b"\xff" * 8 + bytes(4), 0) == "lzma"  # 256 MiB dictionary is allowed...
    assert sniff(b"\x5d\x00\x00\x00\x80" + b"\xff" * 8 + bytes(4), 0) is None  # ...2 GiB is not
    assert sniff(b"BZh0" + b"1AY&SY" + bytes(6), 0) is None and sniff(b"BZh9" + b"1AY&SX" + bytes(6), 0) is None
    assert sniff(b"\x02\x21\x4c\x18" + bytes(8), 0) is None  # a first block of 0 bytes
    assert sniff(b"\x02\x21\x4c\x18" + (64 << 20).to_bytes(4, "little") + bytes(8), 0) is None
    assert sniff(b"\x28\xb5\x2f\xfd\x08" + bytes(8), 0) is None  # reserved descriptor bit
    assert sniff(decompress.LZOP_MAGIC + bytes(8), 0) == "lzo"
    assert sniff(b"nothing here at all", 0) is None and sniff(b"", 0) is None and sniff(b"abc", 99) is None


def test_size_trailer():
    assert size_trailer(b"\x00\x01\x02\x03\x04", 1) == 0x04030201 and size_trailer(b"\x00\x01", 0) is None


def test_lz4_block_handles_overlapping_matches_and_long_lengths():
    # literal "ab", then a 300-byte match at distance 2 (overlapping), then 20 literals.
    block = bytes([0x2F]) + b"ab" + b"\x02\x00" + bytes([255, 300 - 4 - 15 - 255]) + bytes([0xF0, 5]) + b"x" * 20
    assert lz4_block(block, 1000) == b"ab" + b"ab" * 150 + b"x" * 20
    for data in (b"", b"a", b"abcdefghijklmnop", bytes(70000), DATA):
        assert lz4_block(lz4_block_compress(data), len(data) + 1) == data


@pytest.mark.parametrize("block, message", [
    (b"", "empty"),
    (b"\x10", "past the end"),
    (b"\x10a\x00\x00", "reaches before"),
    (b"\x10a\x05\x00", "reaches before"),
    (b"\x10a\x01", "inside a match offset"),
    (b"\x10a\x01\x00", "ends with a match"),
    (b"\xf0\xff", "inside a length"),
    (b"\x1fa\x01\x00\xff", "inside a length"),
])
def test_lz4_block_rejects_malformed_blocks(block, message):
    with pytest.raises(ParseError, match=message):
        lz4_block(block, 1 << 20)


def test_lz4_block_cap():
    with pytest.raises(LimitError):
        lz4_block(b"\x1fa\x01\x00\xff\xff\xff\x00\x00", 100)
    with pytest.raises(LimitError):
        lz4_block(b"\x50abcde", 3)


def frame(*blocks: bytes, magic: bool = True) -> bytes:
    out = (b"\x02\x21\x4c\x18" if magic else b"")
    for block in blocks:
        out += len(block).to_bytes(4, "little") + block
    return out


def test_lz4_legacy_stop_conditions():
    one = lz4_block_compress(b"first block " * 10)
    two = lz4_block_compress(b"second block " * 10)
    both = (b"first block " * 10) + (b"second block " * 10)
    assert lz4_legacy(frame(one, two), 0).data == both
    zero = lz4_legacy(frame(one) + bytes(4) + frame(two, magic=False), 0)
    assert zero.data == b"first block " * 10 and zero.consumed == 8 + len(one)
    again = lz4_legacy(frame(one) + frame(two), 0)
    assert again.data == b"first block " * 10
    huge = lz4_legacy(frame(one) + (decompress.LZ4_BOUND + 1).to_bytes(4, "little") + bytes(16), 0)
    assert huge.data == b"first block " * 10
    overlong = lz4_legacy(frame(one) + (1000).to_bytes(4, "little") + bytes(10), 0)
    assert overlong.data == b"first block " * 10
    bad_second = lz4_legacy(frame(one, b"\x10a\x00\x00"), 0)
    assert bad_second.data == b"first block " * 10
    with pytest.raises(ParseError, match="reaches before"):
        lz4_legacy(frame(b"\x10a\x00\x00"), 0)
    with pytest.raises(ParseError, match="no block"):
        lz4_legacy(frame(), 0)
    with pytest.raises(ParseError, match="not an LZ4"):
        lz4_legacy(b"\x00" * 8, 0)


def test_lz4_legacy_blocks_larger_than_8_mib():
    nine = b"\x1fa\x01\x00" + b"\xff" * ((9 << 20) // 255) + b"\x00\x00"
    with pytest.raises(ParseError, match="8 MiB"):
        lz4_legacy(frame(nine), 0)
    ok = lz4_block_compress(b"x" * 100)
    assert lz4_legacy(frame(ok, nine), 0).data == b"x" * 100
    with pytest.raises(LimitError):
        lz4_legacy(frame(ok, nine), 0, max_out=200)


def full_lz4_block(byte: bytes = b"k", size: int = decompress.LZ4_BLOCK_MAX) -> bytes:
    """An LZ4 block that decodes to exactly ``size`` (8 MiB): one literal, one long match, five closing literals."""
    match = size - 6
    extra = match - 4 - 15
    return (b"\x1f" + byte + b"\x01\x00" + b"\xff" * (extra // 255) + bytes([extra % 255]) + b"\x50" + byte * 5)


def test_lz4_legacy_stops_after_a_full_block_are_incomplete():
    full = full_lz4_block()
    assert len(lz4_block(full, decompress.LZ4_BLOCK_MAX)) == decompress.LZ4_BLOCK_MAX
    complete = lz4_legacy(frame(full, full_lz4_block(b"m")), 0)
    assert complete.complete and len(complete.data) == 2 * decompress.LZ4_BLOCK_MAX
    for tail, why in (
            ((decompress.LZ4_BOUND + 1).to_bytes(4, "little") + bytes(16), "too large"),
            ((1000).to_bytes(4, "little") + bytes(10), "runs past the input"),
            ((4).to_bytes(4, "little") + b"\x10a\x00\x00", "corrupt"),
            ((len(full) + 4).to_bytes(4, "little") + b"\x1fa\x01\x00" + b"\xff" * (len(full) - 6) + b"\x00\x00",
             "expands past 8 MiB")):
        cut = lz4_legacy(frame(full) + tail, 0)
        assert len(cut.data) == decompress.LZ4_BLOCK_MAX, why
        assert not cut.complete and "truncated or corrupt" in cut.note and f"{4 + 4 + len(full):#x}" in cut.note, why
        assert cut.consumed == 8 + len(full), why
    short = lz4_legacy(frame(lz4_block_compress(b"short " * 10)) + (1000).to_bytes(4, "little") + bytes(10), 0)
    assert short.complete and not short.note  # a short last block ends the frame: what follows is other data
    ended = lz4_legacy(frame(full), 0)
    assert ended.complete and not ended.note  # the end of the input after a full block


def test_lz4_legacy_open_end_marks_a_stop_at_the_end_of_the_input():
    full = full_lz4_block()
    one = lz4_block_compress(b"first block " * 10)
    # The input ended (fewer than 4 bytes left, or a block running past it): a longer buffer may decode further.
    for data in (frame(full), frame(full) + b"\x01\x02\x03", frame(one), frame(one) + (1000).to_bytes(4, "little"),
                 frame(full) + (1000).to_bytes(4, "little") + bytes(10)):
        assert lz4_legacy(data, 0).open_end, data[-8:]
    # A terminator, the appended size, another magic, an oversized or corrupt block: the frame itself ended.
    for data in (frame(one) + bytes(4), frame(one) + (120).to_bytes(4, "little"), frame(one) + frame(one),
                 frame(one) + (decompress.LZ4_BOUND + 1).to_bytes(4, "little") + bytes(16),
                 frame(one, b"\x10a\x00\x00"), frame(full, full_lz4_block(b"m")) + bytes(4)):
        assert not lz4_legacy(data, 0).open_end, data[-8:]
    assert lz4_legacy(frame(full), 0) == lz4_legacy(frame(full) + bytes(4), 0)  # not part of equality
    for codec in ("gzip", "xz", "lzma", "bzip2"):  # self-terminating formats never set it
        assert not decode_stream(codec, compress(codec, b"payload " * 100), 0).open_end


def literal_lz4_block(size: int) -> bytes:
    """An LZ4 block of exactly ``size`` bytes holding one run of literals (it decodes to a bit less)."""
    count = next(c for c in range(size - 2, 15, -1) if 2 + (c - 15) // 255 + c == size)
    extra = count - 15
    literals = (bytes(range(256)) * (count // 256 + 1))[:count]
    block = b"\xf0" + b"\xff" * (extra // 255) + bytes([extra % 255]) + literals
    assert len(block) == size
    return block


def test_lz4_legacy_a_block_the_size_of_the_output_so_far_is_decoded_first():
    full = full_lz4_block()
    block = literal_lz4_block(decompress.LZ4_BLOCK_MAX)  # compressed size 8 MiB: the output after one full block
    tail = lz4_block(block, decompress.LZ4_BLOCK_MAX)
    decoded = lz4_legacy(frame(full, block), 0)
    assert decoded.data[decompress.LZ4_BLOCK_MAX:] == tail and len(decoded.data) == decompress.LZ4_BLOCK_MAX + len(tail)
    assert decoded.complete and "appended" not in decoded.note  # the old check read it as the trailer and stopped
    # The real trailer after a full block still reads as the appended size, and not as a truncation.
    trailer = lz4_legacy(frame(full) + decompress.LZ4_BLOCK_MAX.to_bytes(4, "little") + bytes(64), 0)
    assert trailer.complete and trailer.note == "ends with the appended uncompressed size"
    at_end = lz4_legacy(frame(full) + decompress.LZ4_BLOCK_MAX.to_bytes(4, "little"), 0)
    assert at_end.complete and at_end.note == "ends with the appended uncompressed size"
    garbage = lz4_legacy(frame(full) + decompress.LZ4_BLOCK_MAX.to_bytes(4, "little") + b"\x10a\x00\x00" * (2 << 20),
                         0)
    assert garbage.complete and garbage.note == "ends with the appended uncompressed size"
    capped = lz4_legacy(frame(full) + decompress.LZ4_BLOCK_MAX.to_bytes(4, "little") + block, 0,
                        max_out=decompress.LZ4_BLOCK_MAX)  # no room left: it stays the trailer, as before
    assert capped.complete and capped.note == "ends with the appended uncompressed size"
    half = full_lz4_block(size=decompress.LZ4_BLOCK_MAX // 2)
    two = lz4_legacy(frame(half, half) + decompress.LZ4_BLOCK_MAX.to_bytes(4, "little") + block, 0,
                     max_out=decompress.LZ4_BLOCK_MAX)  # the block cap is reached: the trailer, not a LimitError
    assert len(two.data) == decompress.LZ4_BLOCK_MAX and two.note == "ends with the appended uncompressed size"


def test_lz4_legacy_multiple_blocks_and_trailer():
    data = bytes(range(256)) * 100
    stream = compress("lz4", data)
    small_blocks = decompress.lz4_legacy(b"\x02\x21\x4c\x18" + b"".join(
        len(b).to_bytes(4, "little") + b for b in (lz4_block_compress(data[i:i + 4096])
                                                   for i in range(0, len(data), 4096))), 0)
    assert small_blocks.data == data and decode_stream("lz4", stream, 0).data == data


@pytest.mark.parametrize("options", [
    dict(fcs=1), dict(fcs=2), dict(fcs=4), dict(fcs=8), dict(fcs=0, single=False), dict(fcs=4, single=False),
    dict(fcs=4, dict_id=1), dict(fcs=4, dict_id=2), dict(fcs=4, dict_id=4), dict(fcs=4, checksum=True),
])
def test_zstd_frame_headers(options):
    data = (b"z" * 300 + bytes(range(200))) if options.get("fcs") != 1 else b"q" * 200
    stream = zstd_frame(data, **options)
    measured = zstd_frame_size(stream + b"trailing", 0)
    assert measured.size == len(stream) and measured.bound >= len(data)
    if options.get("fcs"):
        assert measured.content_size == len(data)
    assert zstd_decode(stream) == data
    assert decode_stream("zstd", stream + b"xx", 0, external=DECODERS).data == data


def test_zstd_frame_size_limits_and_errors():
    stream = zstd_frame(b"a" * 1000 + bytes(range(256)) * 4)
    with pytest.raises(LimitError):
        zstd_frame_size(stream, 0, max_out=100)
    unsized = zstd_frame(bytes(range(256)) * 2000, fcs=0, single=False)
    assert zstd_frame_size(unsized, 0).content_size is None
    with pytest.raises(LimitError):
        zstd_frame_size(unsized, 0, max_out=1000)
    reserved = bytearray(zstd_frame(b"abc" * 10))
    reserved[9] |= 0b110
    with pytest.raises(ParseError, match="reserved type"):
        zstd_frame_size(bytes(reserved), 0)
    oversized = bytearray(zstd_frame(b"abc" * 10))
    oversized[9:12] = ((200 << 10) << 3 | 1).to_bytes(3, "little")
    with pytest.raises(ParseError, match="128 KiB"):
        zstd_frame_size(bytes(oversized), 0)
    with pytest.raises(ParseError):
        zstd_frame_size(stream[:-5], 0)
    with pytest.raises(ParseError):
        zstd_frame_size(zstd_frame(b"abc", checksum=True)[:-2], 0)
    with pytest.raises(ParseError, match="reserved bit"):
        zstd_frame_size(b"\x28\xb5\x2f\xfd\x08" + bytes(8), 0)
    with pytest.raises(ParseError, match="not a zstd"):
        zstd_frame_size(b"\x00" * 16, 0)


def test_zstd_needs_a_working_external_decoder():
    stream = zstd_frame(DATA)
    with pytest.raises(UnsupportedError, match="transform"):
        decode_stream("zstd", stream, 0)
    with pytest.raises(ParseError, match="could not decode"):
        decode_stream("zstd", stream, 0, external={"zstd": lambda frame, cap: b""})
    with pytest.raises(ParseError, match="differs|declares"):
        decode_stream("zstd", stream, 0, external={"zstd": lambda frame, cap: b"short"})
    with pytest.raises(ParseError, match="RuntimeError"):
        decode_stream("zstd", stream, 0, external={"zstd": lambda frame, cap: (_ for _ in ()).throw(RuntimeError())})
    with pytest.raises(ParseError):
        decode_stream("zstd", stream, 0, external={"zstd": lambda frame, cap: "text"})
    unsized = zstd_frame(DATA, fcs=0, single=False)
    with pytest.raises(LimitError):
        decode_stream("zstd", unsized, 0, max_out=len(DATA) + 100000,
                      external={"zstd": lambda frame, cap: bytes(cap + 1)})

    def cancelled(frame, cap):
        raise AnalysisCancelled("stop")

    with pytest.raises(AnalysisCancelled):
        decode_stream("zstd", stream, 0, external={"zstd": cancelled})


def test_xz_filters_python_cannot_decode_fall_back_to_the_external_decoder():
    stream = unknown_filter_xz(DATA)
    with pytest.raises(UnsupportedError, match="filter"):
        decode_stream("xz", stream, 0)
    measured = xz_stream_size(stream + b"after", 0)
    assert measured.size == len(stream) and measured.uncompressed == len(DATA)
    seen = []

    def external(blob, cap):
        seen.append(len(blob))
        return DATA

    decoded = decode_stream("xz", stream + b"junk after", 0, external={"xz": external})
    assert decoded.data == DATA and decoded.consumed == len(stream) and seen == [len(stream)]
    with pytest.raises(LimitError):
        decode_stream("xz", stream, 0, max_out=100, external={"xz": external})
    corrupt = bytearray(compress("xz", DATA))
    corrupt[40] ^= 0xFF
    with pytest.raises(ParseError):
        decode_stream("xz", bytes(corrupt), 0)


def test_xz_stream_size_errors():
    stream = compress("xz", DATA)
    with pytest.raises(ParseError, match="not an xz"):
        xz_stream_size(b"\x00" * 64, 0)
    with pytest.raises(ParseError, match="no xz stream footer"):
        xz_stream_size(stream[:-12], 0)
    broken = bytearray(stream)
    broken[-10] ^= 1  # the footer CRC no longer matches
    with pytest.raises(ParseError):
        xz_stream_size(bytes(broken), 0)
    bogus_index = bytearray(stream)
    footer = len(stream) - 12
    backward = (int.from_bytes(stream[footer + 4:footer + 8], "little") + 1) * 4
    bogus_index[footer - backward] = 1  # not an index indicator
    with pytest.raises(ParseError):
        xz_stream_size(bytes(bogus_index), 0)


def test_lzo_and_argument_errors():
    with pytest.raises(UnsupportedError, match="LZO"):
        decode_stream("lzo", decompress.LZOP_MAGIC + bytes(32), 0)
    with pytest.raises(ValueError):
        decode_stream("lz5", DATA, 0)
    with pytest.raises(ValueError):
        decode_stream("gzip", DATA, 0, max_out=0)
    with pytest.raises(ParseError):
        decode_stream("gzip", DATA, len(DATA))
    with pytest.raises(ParseError):
        decode_stream("gzip", DATA, -1)
    assert decode_stream("gzip", bytearray(compress("gzip", b"abc")), 0).data == b"abc"


def test_lz4_magic_constant_matches_the_bytes():
    assert LZ4_LEGACY_MAGIC.to_bytes(4, "little") == dict(decompress.MAGICS)["lz4"]
    assert size_append(b"x", 0x1_0000_0001)[-4:] == b"\x01\x00\x00\x00"


# --------------------------------------------------------------------------- hardening


def xz_block_filter(stream: bytes) -> int:
    """Offset of the first filter ID in the first block header of an xz stream with one-byte size fields."""
    return 14 + (1 if stream[13] & 0x40 else 0) + (1 if stream[13] & 0x80 else 0)


def with_block_header(stream: bytes, offset: int, value: int) -> bytes:
    """``stream`` with byte ``offset`` of the first block header set to ``value`` (header CRC32 fixed)."""
    out = bytearray(stream)
    size = (out[12] + 1) * 4
    out[offset] = value
    out[12 + size - 4:12 + size] = zlib.crc32(bytes(out[12:12 + size - 4])).to_bytes(4, "little")
    return bytes(out)


def huge_dictionary_xz(data: bytes = b"A" * 200000) -> bytes:
    """An xz stream whose LZMA2 dictionary property is 40 (4 GiB): liblzma would allocate that much."""
    stream = lzma.compress(data, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32)
    position = xz_block_filter(stream)
    assert stream[position:position + 2] == b"\x21\x01"
    return with_block_header(stream, position + 2, 40)


def test_huge_dictionaries_are_limit_errors_not_allocations():
    stream = huge_dictionary_xz()
    with pytest.raises(LimitError, match="memory"):
        decode_stream("xz", stream, 0)
    with pytest.raises(LimitError):  # the fallback is not used for a memory limit, even with a decoder
        decode_stream("xz", stream, 0, external={"xz": lambda blob, cap: pytest.fail("external decoder called")})
    alone = bytearray(lzma.compress(b"A" * 200000, format=lzma.FORMAT_ALONE))
    alone[1:5] = (3 << 29).to_bytes(4, "little")  # 1.5 GiB
    assert sniff(bytes(alone), 0) is None and sniff(b"\x5d" + (decompress.MAX_DICTIONARY * 2).to_bytes(4, "little") +
                                                    b"\xff" * 8 + bytes(4), 0) is None
    with pytest.raises(LimitError, match="memory"):
        decode_stream("lzma", bytes(alone), 0)
    errors = []
    found = list(candidates(bytes(4096) + stream, errors=errors))
    assert len(found) == 1 and any("memory" in e for e in errors)


def test_memory_errors_become_limit_errors(monkeypatch):
    def exhausted(*args, **kwargs):
        raise MemoryError()

    monkeypatch.setattr(decompress, "_zlib_stream", exhausted)
    with pytest.raises(LimitError, match="more memory"):
        decode_stream("gzip", compress("gzip", DATA), 0)


def test_missing_lzma_and_bz2_modules_disable_only_those_codecs(monkeypatch):
    monkeypatch.setattr(decompress, "lzma", None)
    monkeypatch.setattr(decompress, "bz2", None)
    stream = compress("xz", DATA)
    with pytest.raises(UnsupportedError, match="lzma module or Binary Ninja's XZ transform"):
        decode_stream("xz", stream, 0)
    decoded = decode_stream("xz", stream, 0, external={"xz": lambda blob, cap: DATA})
    assert decoded.data == DATA and "external" in decoded.note
    with pytest.raises(UnsupportedError, match="lzma module"):
        decode_stream("lzma", compress("lzma", DATA), 0)
    with pytest.raises(UnsupportedError, match="bz2 module"):
        decode_stream("bzip2", compress("bzip2", DATA), 0)
    assert decode_stream("gzip", compress("gzip", DATA), 0).data == DATA


def test_the_core_loads_without_the_lzma_and_bz2_extensions(monkeypatch):
    for name in ("lzma", "_lzma", "bz2", "_bz2"):
        monkeypatch.setitem(sys.modules, name, None)  # "import lzma" now raises ImportError
    path = Path(decompress.__file__)
    spec = importlib.util.spec_from_file_location("kernel_image_loader.core._decompress_without_lzma", path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, spec.name, module)
    spec.loader.exec_module(module)
    assert module.lzma is None and module.bz2 is None and module._LZMA_ERRORS == ()
    with pytest.raises(module.UnsupportedError):
        module.decode_stream("lzma", b"\x5d\x00\x00\x80\x00" + bytes(16), 0)
    assert module.decode_stream("gzip", compress("gzip", DATA), 0).data == DATA


def test_the_xz_fallback_is_only_for_unsupported_filters():
    corrupt = bytearray(compress("xz", DATA))
    corrupt[60] ^= 0xFF
    with pytest.raises(ParseError, match="corrupt xz"):
        decode_stream("xz", bytes(corrupt), 0, external={"xz": lambda blob, cap: pytest.fail("called")})


def test_the_xz_fallback_proves_the_output_size_first():
    stream = unknown_filter_xz(DATA)
    assert xz_uncompressed_size(stream, 0) == len(DATA)
    calls = []

    def external(blob, cap):
        calls.append(cap)
        return DATA

    with pytest.raises(LimitError):
        decode_stream("xz", stream, 0, max_out=len(DATA) - 1, external={"xz": external})
    assert not calls  # the bound from the LZMA2 chunk headers stopped it before the decoder ran
    with pytest.raises(ParseError, match="returned"):
        decode_stream("xz", stream, 0, external={"xz": lambda blob, cap: DATA[:-1]})
    # An index that claims less than the blocks hold (a bomb hiding behind a small index) is refused.
    measured = xz_stream_size(stream, 0)
    lying = bytearray(stream)
    count, position = decompress._varint(decompress.ByteReader(stream), measured.index + 1)
    _unpadded, position = decompress._varint(decompress.ByteReader(stream), position)
    assert lying[position] & 0x80  # a multi-byte size: lower its first byte, then fix the index CRC32
    lying[position] = (lying[position] & 0x80) | ((lying[position] & 0x7F) - 1)
    footer = len(stream) - 12
    lying[footer - 4:footer] = zlib.crc32(bytes(lying[measured.index:footer - 4])).to_bytes(4, "little")
    with pytest.raises(ParseError, match="index says"):
        decode_stream("xz", bytes(lying), 0, external={"xz": lambda blob, cap: pytest.fail("called")})


def test_xz_uncompressed_size_walks_every_chunk_kind():
    noise = random.Random(1).randbytes(300000)  # incompressible: LZMA2 stores it in uncompressed chunks
    for data in (noise, DATA * 50, noise[:1000] + bytes(200000)):
        stream = lzma.compress(data, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64)
        assert xz_uncompressed_size(stream + b"after", 0) == len(data)
    for check in (lzma.CHECK_NONE, lzma.CHECK_SHA256):
        assert xz_uncompressed_size(lzma.compress(DATA, format=lzma.FORMAT_XZ, check=check), 0) == len(DATA)
    with pytest.raises(LimitError, match="more than 1000"):
        xz_uncompressed_size(compress("xz", DATA), 0, max_out=1000)
    blob, stream = tiny_chunk_xz(200)
    assert xz_uncompressed_size(blob, 0, stream) == 200
    with pytest.raises(LimitError, match="LZMA2 chunks"):
        xz_uncompressed_size(blob, 0, stream, max_out=4096)  # 200 one-byte chunks: more than 4 KiB can need


def tiny_chunk_xz(chunks: int):
    """An xz stream (no footer) of ``chunks`` uncompressed LZMA2 chunks of one byte, and its XzStream."""
    flags = b"\x00\x01"
    head = decompress.XZ_MAGIC + flags + zlib.crc32(flags).to_bytes(4, "little")
    block = bytearray(b"\x02\x00\x21\x01\x10\x00\x00\x00")  # 12-byte header: one filter, LZMA2
    block += zlib.crc32(bytes(block)).to_bytes(4, "little")
    body = b"".join(bytes([1 if n == 0 else 2, 0, 0]) + b"a" for n in range(chunks)) + b"\x00"
    block += body + bytes(-(len(block) + len(body)) % 4) + bytes(4)  # padding, then the CRC32 check
    data = head + bytes(block) + b"\x00"
    return data, decompress.XzStream(len(data), chunks, len(head) + len(block))


def test_xz_uncompressed_size_rejects_malformed_blocks():
    stream = compress("xz", DATA)
    position = xz_block_filter(stream)
    delta = with_block_header(stream, position, 0x03)  # the last filter is not LZMA2
    with pytest.raises(UnsupportedError, match="not LZMA2"):
        xz_uncompressed_size(delta, 0)
    reserved = with_block_header(stream, 13, stream[13] | 0x04)
    with pytest.raises(ParseError, match="reserved"):
        xz_uncompressed_size(reserved, 0)
    long_props = with_block_header(stream, position + 1, 0x7F)  # filter properties past the header
    with pytest.raises(ParseError, match="past the block header"):
        xz_uncompressed_size(long_props, 0)
    bad_crc = bytearray(stream)
    bad_crc[13] ^= 0x01
    with pytest.raises(ParseError, match="CRC32"):
        xz_uncompressed_size(bytes(bad_crc), 0)
    header = (stream[12] + 1) * 4
    bad_chunk = bytearray(stream)
    bad_chunk[12 + header] = 0x05  # LZMA2 control bytes 3 to 0x7f are invalid
    with pytest.raises(ParseError, match="control byte"):
        xz_uncompressed_size(bytes(bad_chunk), 0)
    measured = xz_stream_size(stream, 0)
    early_index = bytearray(stream)
    early_index[12] = 0  # an index indicator where the first block starts
    with pytest.raises(ParseError, match="index"):
        xz_uncompressed_size(bytes(early_index), 0, measured)
    long_chunk = bytearray(stream)
    long_chunk[12 + header + 1:12 + header + 3] = b"\x1f\xff"  # unpacked size far past the index
    long_chunk[12 + header + 3:12 + header + 5] = b"\xff\xff"
    with pytest.raises(ParseError):
        xz_uncompressed_size(bytes(long_chunk), 0, measured)


def test_zstd_bounds_hold_even_with_a_declared_size():
    frame = bytearray(b"\x28\xb5\x2f\xfd" + bytes([0x40]) + bytes([0x58]) + (300 - 256).to_bytes(2, "little"))
    for number in range(9000):  # 9000 compressed blocks of one byte, each up to 128 KiB of output
        frame += ((1 << 3) | (2 << 1) | (number == 8999)).to_bytes(3, "little") + b"\x00"
    with pytest.raises(LimitError, match="more than"):
        zstd_frame_size(bytes(frame), 0)
    with pytest.raises(LimitError):
        decode_stream("zstd", bytes(frame), 0, external={"zstd": lambda blob, cap: pytest.fail("called")})
    declared_over = bytearray(zstd_frame(b"q" * 200, fcs=4))
    declared_over[5:9] = (100000).to_bytes(4, "little")  # declares more than its one RLE block can hold
    with pytest.raises(ParseError, match="hold at most"):
        zstd_frame_size(bytes(declared_over), 0)
    empty = bytearray(b"\x28\xb5\x2f\xfd\x00\x58")
    empty += b"\x00\x00\x00" * 5000 + b"\x01\x00\x00"  # a flood of empty raw blocks
    with pytest.raises(LimitError, match="blocks"):
        zstd_frame_size(bytes(empty), 0, max_out=1 << 20)
    unsized = zstd_frame(b"z" * 5000, fcs=0, single=False)
    with pytest.raises(ParseError, match="hold at most"):
        decode_stream("zstd", unsized, 0, external={"zstd": lambda blob, cap: b"z" * 5001})


def test_lz4_floods_end_at_once():
    empty_blocks = b"\x02\x21\x4c\x18" + b"\x01\x00\x00\x00\x00" * 100000
    with pytest.raises(ParseError, match="no block"):
        decode_stream("lz4", empty_blocks, 0)
    one = lz4_block_compress(b"kernel " * 100)
    stopped = lz4_legacy(frame(one) + b"\x01\x00\x00\x00\x00" + frame(one, magic=False), 0)
    assert stopped.data == b"kernel " * 100  # an empty block ends the frame
    tiny = b"\x02\x21\x4c\x18" + b"\x04\x00\x00\x00\x30abc" * 100000
    with pytest.raises(LimitError, match="blocks"):
        lz4_legacy(tiny, 0, max_out=1 << 20)
    assert len(lz4_legacy(tiny[:4 + 8 * 33], 0).data) == 99  # 33 blocks fit the 256 MiB default...
    with pytest.raises(LimitError, match="33 blocks"):
        lz4_legacy(tiny[:4 + 8 * 34], 0)  # ...a 34th does not
    with pytest.raises(LimitError):
        lz4_block(b"\xf0" + b"\xff" * (8 << 20) + b"\x00", 1 << 20)  # a length past the cap stops early


# --------------------------------------------------------------------------- input meter, gzip headers, xz index


def test_input_meter_grants_counts_and_gives_back():
    meter = decompress.InputMeter(100)
    assert meter.grant(60) == 60 and meter.grant(60) == 40 and meter.grant(1) == 0 and meter.used == 100
    meter.give_back(30)
    assert meter.used == 70
    meter.give_back(1000)
    assert meter.used == 0
    with pytest.raises(ValueError):
        decompress.InputMeter(-1)


@pytest.mark.parametrize("codec", ("gzip", "xz", "lzma", "bzip2"))
def test_a_meter_caps_the_input_a_decode_reads(codec):
    stream = compress(codec, DATA)
    meter = decompress.InputMeter(1 << 20)
    decoded = decode_stream(codec, stream + b"GARBAGE AFTER THE STREAM", 0, meter=meter)
    assert decoded.data == DATA and meter.used == decoded.consumed  # what lies after the stream is given back
    with pytest.raises(ParseError, match="within the 10 input bytes"):
        decode_stream(codec, stream, 0, meter=decompress.InputMeter(10))
    with pytest.raises(LimitError):  # the output cap still wins while input is left
        decode_stream(codec, stream, 0, max_out=100, meter=decompress.InputMeter(1 << 20))


def test_a_metered_decode_reads_in_small_pieces():
    noise = random.Random(3).randbytes(300000)  # stored deflate blocks: input as large as the output
    stream = compress("gzip", noise)
    meter = decompress.InputMeter(1 << 20)
    with pytest.raises(LimitError):
        decode_stream("gzip", stream, 0, max_out=1000, meter=meter)
    assert meter.used == decompress.METERED_CHUNK  # one piece, not a whole IN_CHUNK, was handed over


def gzip_header(flags: int, extra: bytes = b"") -> bytes:
    return b"\x1f\x8b\x08" + bytes([flags]) + b"\x01" * 6 + extra


def test_sniff_needs_the_optional_gzip_fields_to_end():
    assert sniff(gzip_header(0x08, b"vmlinux\x00") + bytes(8), 0) == "gzip"  # FNAME
    assert sniff(gzip_header(0x10, b"comment\x00") + bytes(8), 0) == "gzip"  # FCOMMENT
    assert sniff(gzip_header(0x18, b"name\x00comment\x00") + bytes(8), 0) == "gzip"
    assert sniff(gzip_header(0x04, b"\x03\x00abc") + bytes(8), 0) == "gzip"  # FEXTRA of 3 bytes
    assert sniff(gzip_header(0x04, b"\xff\xff") + bytes(8), 0) is None  # FEXTRA longer than the data
    assert sniff(gzip_header(0x04, b"\x01"), 0) is None  # FEXTRA length cut off
    assert sniff(gzip_header(0x02, b"\x00"), 0) is None  # FHCRC past the end
    assert sniff(gzip_header(0x02, b"\x00\x00"), 0) == "gzip"
    assert sniff(gzip_header(0x08, b"A" * 10000 + b"\x00"), 0) is None  # the name does not end within reach
    assert sniff(gzip_header(0x08, b"A" * (decompress.GZIP_MAX_STRING - 1) + b"\x00"), 0) == "gzip"
    named = gzip.compress(DATA, mtime=0)
    named = named[:3] + b"\x08" + named[4:10] + b"vmlinux\x00" + named[10:]
    assert sniff(named, 0) == "gzip" and decode_stream("gzip", named, 0).data == DATA


def xz_parts(stream: bytes):
    """The index offset, index size and footer offset of a single-stream xz file."""
    footer = len(stream) - 12
    size = (int.from_bytes(stream[footer + 4:footer + 8], "little") + 1) * 4
    return footer - size, size, footer


def with_index(stream: bytes, body: bytes) -> bytes:
    """``stream`` with its index replaced by ``body`` (indicator to padding; CRC32 and footer recomputed)."""
    index, _size, footer = xz_parts(stream)
    body += bytes(-len(body) % 4)
    tail = (len(body) // 4).to_bytes(4, "little") + stream[footer + 8:footer + 10]
    return (stream[:index] + body + zlib.crc32(body).to_bytes(4, "little") + zlib.crc32(tail).to_bytes(4, "little")
            + tail + b"YZ")


def test_xz_stream_size_checks_the_index_against_the_blocks():
    stream = compress("xz", DATA)
    index, size, footer = xz_parts(stream)
    measured = xz_stream_size(stream, 0)
    assert (measured.size, measured.index, measured.uncompressed) == (len(stream), index, len(DATA))
    body = stream[index:footer - 4]
    count, position = decompress._varint(decompress.ByteReader(body), 1)
    assert count == 1
    unpadded, after = decompress._varint(decompress.ByteReader(body), position)
    assert with_index(stream, body) == stream  # the helper rebuilds the same bytes
    with pytest.raises(ParseError, match="lists 2 blocks"):
        xz_stream_size(with_index(stream, b"\x00\x02" + body[2:]), 0)
    wrong = b"\x00\x01" + decompress_varint(unpadded + 4) + body[after:].rstrip(b"\x00")
    with pytest.raises(ParseError, match="size of a block"):
        xz_stream_size(with_index(stream, wrong), 0)
    bad_crc = bytearray(stream)
    bad_crc[footer - 1] ^= 1
    with pytest.raises(ParseError, match="index CRC32"):
        xz_stream_size(bytes(bad_crc), 0)
    padded = bytearray(stream)
    content = len(body.rstrip(b"\x00"))
    if content < len(body):
        padded[index + content] = 1
        with pytest.raises(ParseError, match="padding"):
            xz_stream_size(bytes(padded), 0)
    backward = bytearray(stream)
    tail = (size // 4).to_bytes(4, "little") + stream[footer + 8:footer + 10]  # one word too many
    backward[footer:footer + 10] = zlib.crc32(tail).to_bytes(4, "little") + tail
    with pytest.raises(ParseError, match="backward size"):
        xz_stream_size(bytes(backward), 0)
    flags = bytearray(stream)
    flags[footer + 9] ^= 0x01  # the footer's stream flags differ from the header's
    with pytest.raises(ParseError, match="no xz stream footer"):
        xz_stream_size(bytes(flags), 0)
    with pytest.raises(LimitError):  # the walk is capped by the output it may stand for
        xz_stream_size(stream, 0, max_out=1000)


def decompress_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        out.append((value & 0x7F) | (0x80 if value >> 7 else 0))
        value >>= 7
        if not value:
            return bytes(out)


def test_xz_index_with_several_blocks_and_empty_streams():
    first = lzma.compress(DATA[:5000], format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32)
    assert xz_stream_size(first + b"\x00" * 16, 0).size == len(first)  # stream padding after the footer is not part
    empty = lzma.compress(b"", format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC64)  # no block: the index lists none
    measured = xz_stream_size(empty, 0)
    assert measured.size == len(empty) and measured.uncompressed == 0
    assert xz_uncompressed_size(empty, 0) == 0


def empty_blocks_xz(blocks: int, sizes: bool = False) -> bytes:
    """A complete xz stream (no check) of ``blocks`` LZMA2 blocks that hold no data; ``sizes`` puts the optional
    compressed and uncompressed sizes in every block header."""
    flags = b"\x00\x00"
    out = bytearray(decompress.XZ_MAGIC + flags + zlib.crc32(flags).to_bytes(4, "little"))
    fields = bytes([0xC0 if sizes else 0x00]) + (b"\x01\x00" if sizes else b"") + b"\x21\x01\x10"
    header = bytes([(len(fields) + 1 + 4 + 3) // 4 - 1]) + fields
    header += bytes(-(len(header) + 4) % 4)
    header += zlib.crc32(header).to_bytes(4, "little")
    for _ in range(blocks):
        out += header + b"\x00" + bytes(-(len(header) + 1) % 4)
    index = bytearray(b"\x00" + decompress_varint(blocks))
    for _ in range(blocks):
        index += decompress_varint(len(header) + 1) + b"\x00"
    index += bytes(-len(index) % 4)
    index += zlib.crc32(bytes(index)).to_bytes(4, "little")
    tail = (len(index) // 4 - 1).to_bytes(4, "little") + flags
    return bytes(out + index) + zlib.crc32(tail).to_bytes(4, "little") + tail + b"YZ"


def test_xz_blocks_count_toward_the_walk_cap():
    for sizes in (False, True):
        stream = empty_blocks_xz(100, sizes)
        measured = xz_stream_size(stream, 0)
        assert measured.size == len(stream) and measured.uncompressed == 0 and xz_uncompressed_size(stream, 0) == 0
        assert lzma.decompress(stream) == b""  # liblzma agrees that this is a valid stream
        with pytest.raises(LimitError, match="blocks and LZMA2 chunks"):
            xz_stream_size(stream, 0, max_out=4096)  # 100 empty blocks: more than 4 KiB of output can need
    stream = compress("xz", DATA)
    with pytest.raises(ParseError, match="run past the index"):
        xz_uncompressed_size(stream, 0, decompress.XzStream(len(stream), len(DATA), 5))
    with pytest.raises(ParseError, match="overlong"):
        xz_stream_size(with_index(stream, b"\x00" + b"\x80" * 10 + b"\x01"), 0)


def test_large_outputs_are_drained_in_chunks():
    zeros = bytes(3 << 20)
    for codec in ("lzma", "xz", "bzip2"):
        assert decode_stream(codec, compress(codec, zeros), 0).data == zeros
