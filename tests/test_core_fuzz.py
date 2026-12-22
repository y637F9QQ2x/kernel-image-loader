"""Seeded mutation fuzzing: every parser returns or raises the core's own ParseError, quickly, for any input."""

from __future__ import annotations

import dataclasses
import json
import os
import random
import struct
import time
import zlib
from typing import Callable, Optional, Sequence, Tuple

import pytest

from kernel_image_loader.core import decompress, elf, kallsyms, mapping, pipeline, report, unwrap
from kernel_image_loader.core.errors import ParseError
from kernel_image_loader.core.model import ArchHint, KernelPayload, Layer

from kernelfixtures import (DECODERS, Spec, arm_zimage, bzimage, compress, efi_zboot, elf_file, elf_vmlinuz,
                            kernel_image, lz4_block_compress, uimage, xz_unknown_filter, zstd_frame)

#: Mutations per parser (the suite's rule asks for at least 2000).
ITERATIONS = 2500
#: Most CPU time one call may take: a CPU-time algorithmic-regression guard, not a benchmark (process_time is
#: not perturbed by other processes competing for the CPU, so a loaded machine cannot make it flake).
CALL_BOUND = 2.0
INTERESTING = (0x00, 0x01, 0x7F, 0x80, 0xFF, 0x30, 0x02)
INFLATED = (0, 1, 0x7F, 0x80, 0xFF, 0x100, 0xFFFF, 0x7FFFFFFF, 0x80000000, 0xFFFFFFFF)

SMALL = Spec(filler=False, functions=40)


def mutate(rng: random.Random, data: bytes, fields: Sequence[Tuple[int, int]] = (),
           hot: Optional[Tuple[int, int]] = None) -> bytes:
    """Bit flips, interesting bytes, insertions, deletions, truncation and inflated length fields."""
    buf = bytearray(data)
    for _ in range(rng.randint(1, 4)):
        if not buf:
            buf += bytes([rng.randrange(256)])
        low, high = hot if hot is not None and hot[0] < min(hot[1], len(buf)) else (0, len(buf))
        high = min(high, len(buf))
        position = rng.randrange(low, high)
        choice = rng.random()
        if fields and choice < 0.25:
            offset, width = rng.choice(fields)
            if offset + width <= len(buf):
                value = rng.choice(INFLATED) & ((1 << (8 * width)) - 1)
                buf[offset:offset + width] = value.to_bytes(width, rng.choice(("little", "big")))
        elif choice < 0.5:
            buf[position] ^= 1 << rng.randrange(8)
        elif choice < 0.65:
            buf[position] = rng.choice(INTERESTING)
        elif choice < 0.75:
            buf[position:position] = bytes(rng.randrange(256) for _ in range(rng.randint(1, 8)))
        elif choice < 0.88:
            del buf[position:position + rng.randint(1, 16)]
        else:
            del buf[rng.randrange(len(buf)):]
    return bytes(buf)


def run(function: Callable, *args, **kwargs):
    """Call ``function``; only the core's ParseError family may escape, and it must be quick (in CPU time)."""
    started = time.process_time()
    try:
        return function(*args, **kwargs)
    except ParseError:
        return None
    finally:
        if os.environ.get("KERNEL_IMAGE_LOADER_PERF"):  # machine-dependent timing bound: opt-in only
            assert time.process_time() - started < CALL_BOUND, function.__name__


def test_fuzz_parse_elf():
    rng = random.Random(1)
    source, _ = elf_file([(0x80000000, b"\x11" * 64, 5, 0x100), (0x80001000, b"\x22" * 32, 6, 64)], bits=64,
                         big=False, machine=62, sections=[(".text", 0x80000000, 0, 0, 64, 6)])
    small32, _ = elf_file([(0x1000, b"x" * 16, 5, 16)], bits=32, big=True, machine=8)
    fields = [(32, 8), (40, 8), (54, 2), (56, 2), (58, 2), (60, 2), (62, 2), (64 + 8, 8), (64 + 32, 8)]
    for number in range(ITERATIONS):
        base = source if number % 3 else small32
        info = run(elf.parse_elf, mutate(rng, base[:0x1100] if number % 2 else base, fields, (0, 0x200)))
        if info is not None:
            for segment in info.segments:
                elf.va_to_offset(info, segment.vaddr)
                elf.offset_to_va(info, segment.offset)


def test_fuzz_identify():
    rng = random.Random(2)
    sources = [bzimage(b"\x1f\x8b\x08\x00" + bytes(64)), arm_zimage(b"payload" * 4), efi_zboot(b"zz" * 40),
               kernel_image(SMALL).data[:0x200],
               kernel_image(Spec(header="riscv", filler=False, functions=40)).data[:0x80]]
    fields = [(0x1F1, 1), (0x206, 2), (0x248, 4), (0x24C, 4), (0x3C, 4), (8, 4), (12, 4), (0x24, 4)]
    for _ in range(ITERATIONS):
        info = unwrap.identify(mutate(rng, rng.choice(sources), fields))
        assert info.kind in ("bzimage", "arm-zimage", "arm64-image", "riscv-image", "efi-zboot", "pe", "elf", "raw")


def container_sources():
    image = kernel_image(SMALL).data
    return [bzimage(compress("gzip", image)), arm_zimage(compress("xz", image)),
            efi_zboot(compress("lzma", image), comp=b"lzma"), elf_vmlinuz(compress("bzip2", image)),
            compress("lz4", image), compress("zstd", image)]


def test_fuzz_candidates():
    rng = random.Random(3)
    sources = container_sources()
    for number in range(ITERATIONS):
        source = sources[number % len(sources)]
        data = mutate(rng, source, [(0x248, 4), (0x24C, 4), (8, 4), (12, 4)], (0, 0x400) if number % 2 else None)
        errors = []
        found = run(lambda: list(unwrap.candidates(data, DECODERS, errors=errors)))
        assert found is not None and 1 <= len(found) <= 5
        assert all(isinstance(e, str) for e in errors)


def test_fuzz_lz4_legacy():
    rng = random.Random(4)
    image = kernel_image(SMALL)
    payload = image.data[image.extra["block"] - 2000:image.extra["block"] + 10000]  # names and tables: varied bytes
    blocks = [lz4_block_compress(payload[i:i + 3000]) for i in range(0, len(payload), 3000)]
    source = b"\x02\x21\x4c\x18" + b"".join(len(b).to_bytes(4, "little") + b for b in blocks)
    fields = []
    position = 4
    for block in blocks:
        fields.append((position, 4))
        position += 4 + len(block)
    for _ in range(ITERATIONS):
        decoded = run(decompress.lz4_legacy, mutate(rng, source, fields), 0, 1 << 20)
        assert decoded is None or len(decoded.data) <= 1 << 20


def test_fuzz_zstd_frame_size():
    rng = random.Random(5)
    sources = [zstd_frame(bytes(range(256)) * 40, block=1000), zstd_frame(b"r" * 5000, fcs=8, checksum=True),
               zstd_frame(bytes(range(200)) * 3, fcs=0, single=False, dict_id=2)]
    for number in range(ITERATIONS):
        source = sources[number % len(sources)]
        fields = [(5, 1), (6, 2), (9, 3), (12, 3)]
        result = run(decompress.zstd_frame_size, mutate(rng, source, fields), 0, 1 << 20)
        assert result is None or result.size > 0


#: Header and length fields of each codec that the fuzzer inflates (offset, width).
CODEC_FIELDS = {
    "gzip": [(3, 1), (4, 4), (8, 1), (9, 1)],
    # stream flags, block header size and flags, the filter ID, its properties size and the LZMA2 dictionary
    "xz": [(6, 2), (12, 1), (13, 1), (14, 1), (15, 1), (16, 1), (17, 1), (18, 1)],
    "lzma": [(0, 1), (1, 4), (5, 4), (9, 4)],  # properties, dictionary size, uncompressed size
    "bzip2": [(3, 1), (4, 6), (10, 4)],
}


@pytest.mark.parametrize("codec", ["gzip", "xz", "lzma", "bzip2"])
def test_fuzz_decode_stream(codec):
    rng = random.Random(6)
    image = kernel_image(SMALL)
    window = image.data[image.extra["block"] - 1000:image.extra["block"] + 7000]
    sources = [compress(codec, window)]
    if codec == "xz":  # a filter Python does not know: the external fallback and its size proof are fuzzed too
        sources.append(xz_unknown_filter(window))
    for number in range(ITERATIONS):
        stream = sources[number % len(sources)]
        decoded = run(decompress.decode_stream, codec, mutate(rng, stream, CODEC_FIELDS[codec],
                                                               (0, 64) if rng.random() < 0.5 else None), 0,
                      max_out=1 << 20, external=DECODERS)
        assert decoded is None or len(decoded.data) <= 1 << 20


def test_fuzz_xz_sizes():
    rng = random.Random(10)
    image = kernel_image(SMALL)
    window = image.data[image.extra["block"] - 1000:image.extra["block"] + 7000]
    sources = [compress("xz", window), xz_unknown_filter(window), compress("xz", window * 20)]
    measured = sized = 0
    for number in range(ITERATIONS):
        source = sources[number % len(sources)]
        data = mutate(rng, source, CODEC_FIELDS["xz"] + [(len(source) - 12, 4), (len(source) - 8, 4)],
                      (0, 64) if number % 3 else None)
        stream = run(decompress.xz_stream_size, data, 0)
        size = run(decompress.xz_uncompressed_size, data, 0, stream, 1 << 20) if stream is not None else None
        assert size is None or 0 <= size <= 1 << 20
        measured += stream is not None
        sized += size is not None
    assert measured > ITERATIONS // 10 and sized > ITERATIONS // 20


def test_fuzz_token_table_at():
    rng = random.Random(11)
    images = [kernel_image(SMALL), kernel_image(Spec(filler=False, functions=40, big=True, identity=True))]
    found = 0
    for number in range(ITERATIONS):
        image = images[number % len(images)]
        start = image.tables["kallsyms_token_table"]
        end = image.tables["kallsyms_token_index"] + 512
        data = mutate(rng, image.data[:end + 64], [(image.tables["kallsyms_token_index"] + 2 * n, 2)
                                                    for n in range(0, 256, 17)], (start - 64, end))
        anchor = data.find(kallsyms.DIGIT_ANCHOR)
        if anchor < 0:
            continue
        table = run(kallsyms.token_table_at, data, anchor, 0x30)
        if table is not None:
            found += 1
            assert len(table.tokens) == 256 and table.start <= anchor < table.end <= table.index
    assert found > ITERATIONS // 50


def table_fields(image):
    return [(offset, 4) for offset in image.tables.values()]


def test_fuzz_find_kallsyms():
    rng = random.Random(7)
    images = [kernel_image(SMALL), kernel_image(Spec(filler=False, functions=40, ptr=4, big=True, layout="relative")),
              kernel_image(Spec(filler=False, functions=40, layout="seqs", marker_width=8))]
    found = 0
    for number in range(ITERATIONS):
        image = images[number % len(images)]
        block = image.extra["block"]
        end = max(image.tables.values()) + 0x400
        result = run(kallsyms.find_kallsyms, mutate(rng, image.data, table_fields(image), (block, end)))
        if result is not None:
            found += 1
            assert result.layout.count == len(result.symbols) <= kallsyms.MAX_SYMBOLS
    assert found > ITERATIONS // 10


def test_fuzz_plan_load_on_mutated_models():
    rng = random.Random(8)
    image = kernel_image(SMALL)
    base = kallsyms.find_kallsyms(image.data)
    payload = KernelPayload(image.data, (Layer("input", 0, len(image.data)),), ArchHint("aarch64", 64, False, "h"))
    names = ("_text", "_etext", "_end", "__bss_start", "linux_banner", "kallsyms_token_table", "__pfx_x", "$d",
             "__init_begin", "a" * 300)
    modes = ("absolute", "relative", "relative-percpu", "offsets-anchored", "place-relative")
    for _ in range(ITERATIONS):
        symbols = list(base.symbols)
        for _edit in range(rng.randint(1, 6)):
            index = rng.randrange(len(symbols))
            entry = symbols[index]
            symbols[index] = dataclasses.replace(
                entry, name=rng.choice(names + (entry.name,)), type=rng.choice("TtWDdRrBbVAa"),
                address=rng.choice((0, 1, entry.address + rng.randrange(-4096, 4096) & ((1 << 64) - 1), 1 << 63,
                                    (1 << 64) - 1)),
                valid=rng.random() < 0.9)
        layout = dataclasses.replace(base.layout, address_mode=rng.choice(modes), pointer_size=rng.choice((4, 8)),
                                     big_endian=rng.random() < 0.5,
                                     token_table=rng.choice((base.layout.token_table, 0, len(image.data) + 5)))
        model = dataclasses.replace(base, layout=layout, symbols=tuple(symbols))
        arch = rng.choice((payload.arch, ArchHint(), ArchHint("arm", 32, True, "h"), ArchHint("mips", 64, False, "h")))
        data = image.data if rng.random() < 0.8 else image.data[:rng.randrange(1, len(image.data))]
        plan = run(mapping.plan_load, dataclasses.replace(payload, arch=arch, data=data), model,
                   platform_override=rng.choice((None, "", "linux-armv7", "nonsense")))
        if plan is not None:
            top = 1 << (8 * layout.pointer_size)
            assert plan.regions and len(plan.regions) <= mapping.MAX_REGIONS
            assert all(0 <= r.start < r.end <= top for r in plan.regions)
            assert all(0 <= s.address < top for s in plan.symbols)
            assert all(0 <= t.address < top for t in plan.table_labels)
            assert all(0 <= p.address < top for p in plan.probes) and 0 <= plan.image_base < top
            assert plan.banner is None or plan.banner.address is None or 0 <= plan.banner.address < top


def test_fuzz_analyze_end_to_end_and_reports():
    rng = random.Random(9)
    image = kernel_image(SMALL)
    sources = [(image.data, (image.extra["block"], max(image.tables.values()) + 0x400))] + \
              [(source, None) for source in container_sources()[:3]]
    found = 0
    for number in range(ITERATIONS):
        source, hot = sources[number % len(sources)]
        analysis = run(pipeline.analyze, mutate(rng, source, table_fields(image) if hot else (), hot),
                       decoders=DECODERS)
        assert analysis is not None, "analyze reports problems instead of raising"
        found += analysis.found
        if number % 5 == 0:
            markdown = report.markdown_report(analysis, "Kernel Image Loader: fuzz", "fuzz")
            plaintext = report.plaintext_report(analysis, "Kernel Image Loader: fuzz", "fuzz")
            assert "\x00" not in markdown and "\x00" not in plaintext
            for line in markdown.split("\n"):
                assert "\r" not in line and "\u202e" not in line
            json.dumps(report.metadata_summary(analysis))
    assert found > ITERATIONS // 20


def test_fuzz_uimage_identify_and_candidates():
    """uImage headers: mutated headers (the CRC refreshed half of the time so the fields themselves are reached)."""
    rng = random.Random(21)
    image = kernel_image(SMALL).data
    sources = [uimage(compress("gzip", image)), uimage(image, comp=0), uimage(compress("lzma", image), comp=3),
               uimage(b"\x1f\x8b\x08\x00" + bytes(40), image_type=4), uimage(b"", comp=0)]
    fields = [(12, 4), (16, 4), (20, 4), (28, 1), (29, 1), (30, 1), (31, 1)]
    kinds = ("uimage", "bzimage", "arm-zimage", "arm64-image", "riscv-image", "efi-zboot", "pe", "elf", "raw")
    for number in range(ITERATIONS):
        data = bytearray(mutate(rng, sources[number % len(sources)], fields, (0, 0x40)))
        if number % 2 and len(data) >= 64:
            data[4:8] = bytes(4)
            struct.pack_into(">I", data, 4, zlib.crc32(bytes(data[:64])))
        data = bytes(data)
        info = unwrap.identify(data)
        assert info.kind in kinds
        if info.payload_offset is not None:
            assert info.payload_offset == unwrap.UIMAGE_HEADER or info.kind != "uimage"
        if number % 5 == 0:
            errors = []
            found = run(lambda: list(unwrap.candidates(data, DECODERS, errors=errors, limits=[])))
            assert found is not None and 1 <= len(found) <= 6
            assert all(isinstance(e, str) for e in errors)
