"""Crafted hostile inputs: every one ends quickly with a result or one of the core's own errors."""

from __future__ import annotations

import dataclasses
import lzma
import os
import struct
import time
import zlib

import pytest

from kernel_image_loader.core import decompress, kallsyms, unwrap
from kernel_image_loader.core.decompress import decode_stream, lz4_block, zstd_frame_size
from kernel_image_loader.core.elf import parse_elf
from kernel_image_loader.core.errors import AnalysisCancelled, LimitError, ParseError
from kernel_image_loader.core.kallsyms import DIGIT_ANCHOR, find_kallsyms
from kernel_image_loader.core.mapping import plan_load
from kernel_image_loader.core.model import ArchHint, Kallsyms, KernelPayload, KsymEntry, Layer
from kernel_image_loader.core.pipeline import analyze
from kernel_image_loader.core.reader import ByteReader
from kernel_image_loader.core.unwrap import candidates

from kernelfixtures import DECODERS, Spec, bzimage, efi_zboot, elf_file, kernel_image, xz_unknown_filter, zstd_frame

#: Generous CPU-time bound for one hostile input (they take well under a second on a laptop): a CPU-time
#: algorithmic-regression guard, not a benchmark (process_time is not perturbed by other processes on the CPU).
BOUND = 20.0


def timed(function, *args, **kwargs):
    started = time.process_time()
    try:
        return function(*args, **kwargs)
    finally:
        if os.environ.get("KERNEL_IMAGE_LOADER_PERF"):  # machine-dependent timing bound: opt-in only
            assert time.process_time() - started < BOUND


def patched(data: bytes, offset: int, value: bytes) -> bytes:
    out = bytearray(data)
    out[offset:offset + len(value)] = value
    return bytes(out)


def test_num_syms_of_four_billion():
    image = kernel_image(Spec())
    data = patched(image.data, image.tables["kallsyms_num_syms"], struct.pack("<I", 0xFFFFFFFF))
    with pytest.raises(ParseError):
        timed(find_kallsyms, data)


def test_markers_claiming_huge_offsets():
    image = kernel_image(Spec(marker_width=8))
    markers = image.tables["kallsyms_markers"]
    data = patched(image.data, markers + 8, struct.pack("<Q", 1 << 60))
    with pytest.raises(ParseError):
        timed(find_kallsyms, data)


def test_name_lengths_running_past_the_end():
    image = kernel_image(Spec())
    names = image.tables["kallsyms_names"]
    data = patched(image.data, names, b"\xff\x7f")
    with pytest.raises(ParseError):
        timed(find_kallsyms, data)
    with pytest.raises(ParseError):
        timed(find_kallsyms, image.data[:names + 200])


def test_looping_token_index():
    image = kernel_image(Spec())
    index = image.tables["kallsyms_token_index"]
    data = patched(image.data, index + 2, struct.pack("<255H", *([0] * 255)))
    with pytest.raises(ParseError, match="no kallsyms table"):
        timed(find_kallsyms, data)


def test_anchor_flood_is_capped_and_fast():
    flood = DIGIT_ANCHOR * ((1 << 20) // len(DIGIT_ANCHOR))
    with pytest.raises(ParseError):
        timed(find_kallsyms, flood)
    letters = (b"a\x00" * 26 + b"\xff") * 20000
    with pytest.raises(ParseError):
        timed(find_kallsyms, letters)


def test_gzip_bomb_is_a_limit_error_in_seconds():
    packer = zlib.compressobj(9, zlib.DEFLATED, 31)
    chunk = bytes(1 << 20)
    bomb = b"".join(packer.compress(chunk) for _ in range(300)) + packer.flush()
    errors = []
    found = timed(lambda: list(candidates(bomb, errors=errors)))
    assert len(found) == 1 and any("more than" in e for e in errors)
    with pytest.raises(LimitError):
        timed(decode_stream, "gzip", bomb, 0)


def test_lz4_runs_and_bad_offsets():
    with pytest.raises(ParseError):
        timed(lz4_block, b"\xf0" + b"\xff" * 400000, 1 << 20)
    with pytest.raises(ParseError):
        timed(lz4_block, b"\x1fa" + b"\xff\xff" + b"\xff" * 400000 + b"\x00", 1 << 30)
    with pytest.raises(LimitError):
        timed(lz4_block, b"\x1fa\x01\x00" + b"\xff" * 400000 + b"\x00\x00", 1 << 20)


def test_zstd_oversized_and_reserved_blocks():
    frame = bytearray(zstd_frame(b"abc" * 1000, fcs=0, single=False))
    frame[6:9] = ((1 << 20) << 3).to_bytes(3, "little")
    with pytest.raises(ParseError):
        timed(zstd_frame_size, bytes(frame), 0)
    frame[6:9] = (0b111).to_bytes(3, "little")
    with pytest.raises(ParseError):
        timed(zstd_frame_size, bytes(frame), 0)


def test_elf_with_65535_program_headers_in_64_bytes():
    head = bytearray(64)
    head[0:16] = b"\x7fELF\x02\x01\x01" + bytes(9)
    struct.pack_into("<HHIQQQIHHHHHH", head, 16, 2, 62, 1, 0, 64, 0, 0, 64, 56, 65535, 64, 0, 0)
    with pytest.raises(LimitError):
        parse_elf(bytes(head))
    errors = []
    assert len(list(candidates(bytes(head), errors=errors))) == 1 and "not a usable ELF" in errors[0]


def test_bzimage_payload_beyond_the_end_and_zboot_size_overflow():
    errors = []
    list(candidates(bzimage(b"\x1f\x8b\x08\x00" + bytes(20), declared_length=0xFFFFFFFF), errors=errors))
    assert any("runs past the end" in e for e in errors)
    blob = bytearray(efi_zboot(b"\x1f\x8b\x08\x00" + bytes(20)))
    struct.pack_into("<II", blob, 8, 0xFFFFFFF0, 0xFFFFFFFF)
    errors = []
    list(candidates(bytes(blob), errors=errors))
    assert any("runs past the end" in e for e in errors)


def test_sixteen_mib_of_zeros():
    analysis = timed(analyze, bytes(16 << 20))
    assert not analysis.found and analysis.errors


def test_garbage_relative_base():
    image = kernel_image(Spec())
    data = patched(image.data, image.tables["kallsyms_relative_base"], b"\x13\x57\x9b\xdf\x24\x68\xac\xe1")
    try:
        result = timed(find_kallsyms, data)
    except ParseError:
        return
    assert result.layout.count == len(image.symbols)


def test_overlapping_and_absurd_elf_segments():
    elf, _ = elf_file([(0xFFFFFFFFFFFFF000, b"x" * 64, 7, 1 << 62), (0, b"y" * 64, 6, 64)], bits=64, big=False,
                      machine=62)
    info = parse_elf(elf)
    assert info.segments[0].memsz == 1 << 62
    analysis = timed(analyze, elf)
    assert not analysis.found


# --------------------------------------------------------------------------- scaled floods (an algorithmic bound)

#: CPU-time bound for the scaled floods below: they take about a second; the bound only catches an algorithmic
#: regression. A CPU-time algorithmic-regression guard, not a benchmark (process_time ignores CPU contention).
SCALED_BOUND = 30.0


def scaled(function, *args, **kwargs):
    started = time.process_time()
    try:
        return function(*args, **kwargs)
    finally:
        if os.environ.get("KERNEL_IMAGE_LOADER_PERF"):  # machine-dependent timing bound: opt-in only
            assert time.process_time() - started < SCALED_BOUND


def test_zero_word_flood_before_many_token_tables():
    image = kernel_image(Spec())
    unit = image.data[image.tables["kallsyms_token_table"]:image.tables["kallsyms_token_index"] + 512]
    unit += bytes(-len(unit) % 8)
    for word in (b"\x01\x01\x01\x01", b"\x00\x02\x00\x00"):  # the second makes every zero word a 2-marker start
        flood = (bytes(4) + word) * ((12 << 20) // 8)
        for prefix in (b"", b"\x01" * 3):  # aligned and misaligned to the tables
            with pytest.raises(ParseError):
                scaled(find_kallsyms, flood + prefix + unit * 64)


def test_anchor_flood_with_a_255_byte_token_zero():
    tokens = [b"A" * 255] + [bytes([0x21 + n]) for n in range(47)] + [bytes([c]) for c in b"0123456789"]
    tokens += [bytes([0x61 + n % 26, 0x61 + n // 26]) for n in range(198)]
    unit = b"\x01" + b"".join(token + b"\x00" for token in tokens)
    index, position = [], 0
    for token in tokens:
        index.append(position)
        position += len(token) + 1
    prefix = struct.pack("<16H", *index[:16])  # what the real token index of these tokens starts with
    for flood in (unit * 4096, (bytes(4700) + unit) * 4096, (b"\x00\x00\x01\x00" * 1200 + unit) * 1024,
                  (prefix * 150 + unit) * 1024):
        with pytest.raises(ParseError):
            scaled(find_kallsyms, flood)


def test_lz4_block_floods():
    empty = b"\x02\x21\x4c\x18" + b"\x01\x00\x00\x00\x00" * (1 << 20)
    with pytest.raises(ParseError):
        scaled(decode_stream, "lz4", empty, 0)
    tiny = b"\x02\x21\x4c\x18" + b"\x04\x00\x00\x00\x30abc" * (1 << 20)
    with pytest.raises(LimitError):
        scaled(decode_stream, "lz4", tiny, 0)
    errors = []
    assert len(scaled(lambda: list(candidates(empty + tiny, errors=errors)))) == 1


def test_hostile_lzma_dictionaries():
    stream = bytearray(lzma.compress(b"A" * 200000, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32))
    size = (stream[12] + 1) * 4
    position = 14 + (1 if stream[13] & 0x40 else 0) + (1 if stream[13] & 0x80 else 0)
    stream[position + 2] = 40  # LZMA2 dictionary property 40: 4 GiB
    stream[12 + size - 4:12 + size] = zlib.crc32(bytes(stream[12:12 + size - 4])).to_bytes(4, "little")
    alone = bytearray(lzma.compress(b"A" * 200000, format=lzma.FORMAT_ALONE))
    alone[1:5] = (3 << 29).to_bytes(4, "little")
    for blob, codec in ((bytes(stream), "xz"), (bytes(alone), "lzma")):
        with pytest.raises(LimitError):
            scaled(decode_stream, codec, blob, 0)
    analysis = scaled(analyze, bytes(4096) + bytes(stream))
    assert not analysis.found and any("memory" in e for e in analysis.errors)


def test_zstd_frame_that_understates_its_size():
    frame = bytearray(b"\x28\xb5\x2f\xfd\x40\x58" + (300 - 256).to_bytes(2, "little"))
    for number in range(9000):
        frame += ((1 << 3) | (2 << 1) | (number == 8999)).to_bytes(3, "little") + b"\x00"
    called = []
    errors = []
    found = scaled(lambda: list(candidates(bytes(frame), {"zstd": lambda blob, cap: called.append(cap) or b""},
                                           errors=errors)))
    assert len(found) == 1 and not called and any("more than" in e for e in errors)


def test_planning_a_million_symbols_can_be_cancelled():
    image = kernel_image(Spec())
    base = find_kallsyms(image.data)
    copies = (1 << 20) // len(base.symbols) + 1
    symbols = tuple(KsymEntry(n, e.name, e.type, e.address, e.valid)
                    for n, e in enumerate(e for _ in range(copies) for e in base.symbols))
    big = Kallsyms(dataclasses.replace(base.layout, count=len(symbols)), symbols)
    payload = KernelPayload(image.data, (Layer("input", 0, len(image.data)),), ArchHint("aarch64", 64, False, "h"))
    polls = []
    started = time.process_time()  # CPU-time algorithmic-regression guard, not a benchmark
    with pytest.raises(AnalysisCancelled):
        plan_load(payload, big, should_cancel=lambda: polls.append(1) or len(polls) > 40)
    assert len(polls) == 41
    if os.environ.get("KERNEL_IMAGE_LOADER_PERF"):  # machine-dependent timing bound: opt-in only
        assert time.process_time() - started < SCALED_BOUND


# --------------------------------------------------------------------------- work bounded by counting, not by a clock


def _xz_varint(value: int) -> bytes:
    out = bytearray()
    while True:
        byte = value & 0x7F
        value >>= 7
        out.append(byte | (0x80 if value else 0))
        if not value:
            return bytes(out)


def xz_footer_flood(headers: int, records: int, footers: int) -> bytes:
    """xz stream and block headers (a first filter liblzma does not know, so the external decoder path runs), an
    index claiming ``records`` records over room for two thirds of them, and ``footers`` CRC-valid footers that
    all point back at that index."""
    stream = xz_unknown_filter(b"kernel " * 100)
    unit = stream[:12 + (stream[12] + 1) * 4]  # the stream header and the first block header
    blob = bytearray(unit * headers)
    blob += bytes(-len(blob) % 4)
    index = len(blob)
    blob += b"\x00" + _xz_varint(records) + b"\x80\x00\x00" * (2 * records // 3)
    blob += bytes(-len(blob) % 4)
    flags = stream[6:8]
    for _ in range(footers):
        tail = ((len(blob) - index) // 4 - 1).to_bytes(4, "little") + flags
        blob += zlib.crc32(tail).to_bytes(4, "little") + tail + b"YZ"
    return bytes(blob)


def test_forged_xz_footers_do_not_multiply_the_index_walk(monkeypatch):
    calls = []
    real = decompress._varint

    def counted(reader, position):
        calls.append(1)
        return real(reader, position)

    monkeypatch.setattr(decompress, "_varint", counted)
    blob = xz_footer_flood(headers=2, records=16384, footers=128)
    errors = []
    found = scaled(lambda: list(candidates(blob, DECODERS, errors=errors)))
    assert found and found[0].data == blob
    # The index is found by walking the blocks, and only the footer right after it is read: a few varints per
    # block header, never one index walk per forged footer (that would be about 5.6 million here).
    assert len(calls) < 10_000
    calls.clear()
    with pytest.raises(ParseError):
        decompress.xz_stream_size(blob, 0)
    assert len(calls) < 1_000


def counting_inflaters(monkeypatch):
    """Patch zlib.decompressobj so that every byte an inflater consumes is counted."""
    consumed = [0]
    real = zlib.decompressobj

    class Counting:
        def __init__(self, *args):
            self.inner = real(*args)

        def decompress(self, data, max_length=0):
            out = self.inner.decompress(data, max_length)
            consumed[0] += len(data) - len(self.inner.unconsumed_tail)
            return out

        def __getattr__(self, name):
            return getattr(self.inner, name)

    monkeypatch.setattr(decompress.zlib, "decompressobj", lambda *args: Counting(*args))
    return consumed


def test_gzip_headers_whose_file_name_never_ends_are_not_streams(monkeypatch):
    consumed = counting_inflaters(monkeypatch)
    decoy = b"\x1f\x8b\x08\x08" + b"\x01" * 6  # FNAME set, no NUL in sight
    blob = decoy * 256 + b"A" * (4 << 20)
    errors = []
    found = scaled(lambda: list(candidates(blob, errors=errors)))
    assert len(found) == 1 and decompress.sniff(blob, 0) is None
    assert consumed[0] <= 2 * len(blob) + unwrap.TRIAL_INPUT  # was 256 times the whole buffer
    assert consumed[0] == 0  # no trial runs at all: the header does not end within reach


def test_trial_decodes_share_one_input_allowance(monkeypatch):
    consumed = counting_inflaters(monkeypatch)
    # 256 gzip headers chained by stored blocks that each copy the next header, then empty stored blocks: every
    # hit is a gzip stream that reads on to the end of the buffer with almost no output.
    unit = b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x00\xff" + b"\x00\x0a\x00\xf5\xff"
    blob = unit * 256 + b"\x00\x00\x00\xff\xff" * ((8 << 20) // 5)
    errors = []
    found = scaled(lambda: list(candidates(blob, errors=errors)))
    assert len(found) == 1  # no trial ended in output or a stream end: nothing was decoded in full
    assert consumed[0] <= 2 * len(blob) + unwrap.TRIAL_INPUT + decompress.METERED_CHUNK
    assert any("allowed for this buffer" in e for e in errors)


def test_num_syms_window_scans_are_charged_to_the_search_budget(monkeypatch):
    image = kernel_image(Spec())
    unit = image.data[image.tables["kallsyms_token_table"]:image.tables["kallsyms_token_index"] + 512]
    unit += bytes(-len(unit) % 8)
    blob = (b"\xff" * (140 << 10) + bytes(800) + unit) * 64
    calls = []
    real = kallsyms._names_for

    def counted(*args):
        calls.append(1)
        return real(*args)

    monkeypatch.setattr(kallsyms, "_names_for", counted)
    monkeypatch.setattr(kallsyms, "MAX_WORK", 400_000)  # a tenth of the default: the same bound, sooner
    with pytest.raises(ParseError, match="needs more work"):
        scaled(find_kallsyms, blob)
    per_scan = (kallsyms.GROUP_SPAN + 8) // 4 // kallsyms.WORDS_PER_UNIT
    assert len(calls) <= 400_000 // per_scan + 1  # 64 tables would make 16,576 scans


def test_marker_chains_shared_by_many_tables_are_read_once(monkeypatch):
    image = kernel_image(Spec())
    unit = image.data[image.tables["kallsyms_token_table"]:image.tables["kallsyms_token_index"] + 512]
    unit += bytes(-len(unit) % 8)
    runs = 512
    chain = bytes(8) + struct.pack("<770I", *(512 * (k + 1) + 1 for k in range(770)))
    blob = chain * runs + unit * 6
    reads = [0]
    real = ByteReader.uint

    def counted(self, offset, width):
        reads[0] += 1
        return real(self, offset, width)

    monkeypatch.setattr(ByteReader, "uint", counted)
    with pytest.raises(ParseError):
        scaled(find_kallsyms, blob)
    # Every chain is read once (about 771 values each) for all six tables, not once per table (six times that).
    assert reads[0] < 2 * runs * 771
