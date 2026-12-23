"""U-Boot legacy images (uImage) and unwrapping caps reported as warnings."""

from __future__ import annotations

import gzip

import pytest

from kernel_image_loader.core import decompress, unwrap
from kernel_image_loader.core.model import ArchHint
from kernel_image_loader.core.pipeline import AnalyzeOptions, analyze
from kernel_image_loader.core.report import markdown_report, plaintext_report
from kernel_image_loader.core.unwrap import candidates, identify

from kernelfixtures import DECODERS, Spec, arm_zimage, compress, kernel_image, lz4_legacy, uimage

MIPS = Spec(ptr=4, big=True, layout="absolute", num_syms_width=4)


@pytest.mark.parametrize("code, machine, bits", [(2, "arm", 32), (3, "x86", 32), (5, "mips", 32), (6, "mips", 64),
                                                 (7, "ppc", None), (22, "aarch64", 64), (24, "x86_64", 64),
                                                 (26, "riscv", None)])
def test_identify_uimage_architectures(code, machine, bits):
    info = identify(uimage(b"\x1f\x8b\x08\x00" + bytes(32), arch=code))
    assert info.kind == "uimage" and info.arch == ArchHint(machine, bits, None, "uImage header")
    assert info.payload_offset == unwrap.UIMAGE_HEADER and info.payload_size == 36 and info.codec == "gzip"
    assert not info.uncompressed and "U-Boot uImage MIPS OpenWrt Linux-6.6.0" in info.notes[0]
    assert "load address 0x80060000" in info.notes[0] and "gzip data of 36 bytes" in info.notes[0]


def test_identify_uimage_edge_cases():
    assert identify(uimage(b"payload", good_crc=False)).kind == "raw"  # the header CRC must match
    assert identify(uimage(b"payload")[:63]).kind == "raw"
    unknown = identify(uimage(b"payload", arch=9, comp=9, name=b"\x01bad"))
    assert unknown.arch == ArchHint() and "unknown (9)" in unknown.notes[0] and "uImage ?:" in unknown.notes[0]
    multi = identify(uimage(b"payload", image_type=4))
    assert multi.payload_offset is None and "not a single kernel" in multi.notes[1]
    empty = identify(uimage(b"", comp=0))
    assert empty.payload_offset is None and not empty.uncompressed
    raw = identify(uimage(b"payload", comp=0))
    assert raw.uncompressed and raw.codec is None and "none data" in raw.notes[0]
    assert unwrap.merge_hints(ArchHint("arm", 32, True, "ARM zImage header"), raw.arch).big_endian is True


@pytest.mark.parametrize("codec, comp", [("gzip", 1), ("lzma", 3), ("xz", 3), ("bzip2", 2)])
def test_mips_uimage_end_to_end(codec, comp):
    image = kernel_image(MIPS)
    analysis = analyze(uimage(compress(codec, image.data), comp=comp), decoders=DECODERS)
    assert analysis.found, analysis.errors
    assert analysis.plan.platform == "linux-mips" and analysis.payload.arch.source == "uImage header"
    layer = analysis.payload.layers[-1]
    assert layer.kind == codec and layer.offset == 64 and "U-Boot uImage" in layer.note
    assert analysis.plan.image_base == analyze(image.data).plan.image_base
    assert "U-Boot uImage" in markdown_report(analysis, "t", "uImage")


def test_uncompressed_uimage_is_cut_out():
    image = kernel_image(MIPS)
    blob = uimage(image.data, comp=0)
    errors = []
    found = list(candidates(blob, DECODERS, errors=errors))
    assert found[0].data == image.data and found[0].layers[-1].kind == "uimage"
    assert found[0].layers[-1].offset == 64 and found[0].arch.source == "uImage header"
    analysis = analyze(blob)
    assert analysis.found and analysis.plan.platform == "linux-mips"
    plain = analyze(image.data)
    assert (analysis.plan.image_base, analysis.plan.base_source) == (plain.plan.image_base, plain.plan.base_source)
    assert analysis.candidates[0].startswith("input@0x0 > uimage@0x40")
    shallow = list(candidates(blob, DECODERS, max_depth=0))
    assert len(shallow) == 1 and shallow[0].data == blob


def test_uncompressed_uimage_running_past_the_end_falls_back_to_the_input():
    image = kernel_image(MIPS)
    errors = []
    found = list(candidates(uimage(image.data, comp=0, size=len(image.data) + 1), DECODERS, errors=errors))
    assert found[0].layers[-1].kind == "input" and any("runs past the end" in e for e in errors)


def test_arm_uimage_keeps_the_zimage_hint():
    image = kernel_image(Spec(ptr=4, big=False, layout="absolute", num_syms_width=4))
    blob = uimage(arm_zimage(compress("gzip", image.data), big=True), arch=2, comp=0)
    found = list(candidates(blob, DECODERS))
    assert found[0].arch == ArchHint("arm", 32, True, "ARM zImage header")


def test_multi_file_uimage_is_searched_by_magic():
    image = kernel_image(MIPS)
    analysis = analyze(uimage(bytes(12) + compress("gzip", image.data), image_type=4))
    assert analysis.found and analysis.plan.platform == "linux-mips"
    assert analysis.payload.layers[-1].offset == 64 + 12


def test_unwrap_caps_are_reported_as_warnings():
    blob = b"".join(gzip.compress(f"not a kernel {n}".encode() * 50, mtime=0) + bytes(16) for n in range(6))
    errors, limits = [], []
    list(candidates(blob, DECODERS, errors=errors, limits=limits))
    assert limits == [e for e in errors if "more compressed streams than the 4" in e] and len(limits) == 1
    analysis = analyze(blob)
    assert not analysis.found and analysis.warnings == tuple(limits) and limits[0] in analysis.errors
    assert "## Warnings" in markdown_report(analysis, "t", "f") and "Warnings:" in plaintext_report(analysis, "t", "f")
    unchanged = []
    list(candidates(blob, DECODERS, errors=unchanged))  # without a limits list the errors are as before
    assert unchanged == errors


def test_found_kernel_lists_caps_after_its_own_warnings(monkeypatch):
    image = kernel_image(MIPS)
    monkeypatch.setattr(unwrap, "MAX_HITS", 1)
    analysis = analyze(uimage(compress("gzip", image.data) + gzip.compress(b"x" * 100, mtime=0), image_type=4))
    assert analysis.found and "more than 1 plausible gzip streams" in analysis.warnings[-1]


def _decode_errors(blob, **kwargs):
    errors, limits = [], []
    list(candidates(blob, DECODERS, errors=errors, limits=limits, **kwargs))
    return errors, limits


def test_full_decode_caps_are_reported_as_warnings(monkeypatch):
    stream = gzip.compress(bytes(200000), mtime=0)
    errors, limits = _decode_errors(stream, max_out=100000)  # the per-stream cap
    assert len(limits) == 1 and "decompresses to more than 100000 bytes" in limits[0] and limits[0] in errors
    analysis = analyze(stream, AnalyzeOptions(max_output=100000))
    assert not analysis.found and analysis.warnings == (limits[0],)
    assert "## Warnings" in markdown_report(analysis, "t", "f") and limits[0] in markdown_report(analysis, "t", "f")
    monkeypatch.setattr(unwrap, "MAX_TOTAL_OUTPUT", 150000)  # the room left under the total cap
    errors, limits = _decode_errors(stream)
    assert len(limits) == 1 and "decompresses to more than 150000 bytes" in limits[0] and limits[0] in errors
    assert analyze(stream).warnings == (limits[0],)


@pytest.mark.parametrize("codec", ["xz", "lzma"])
def test_memory_limit_is_reported_as_a_warning(monkeypatch, codec):
    monkeypatch.setattr(decompress, "LZMA_MEMLIMIT", 1 << 20)  # below what the default 8 MiB dictionary needs
    errors, limits = _decode_errors(compress(codec, bytes(100000)))
    assert len(limits) == 1 and "MiB of memory to decode" in limits[0] and limits[0] in errors


def test_a_corrupt_stream_is_still_only_an_error():
    stream = bytearray(gzip.compress(bytes(200000), mtime=0))
    stream[-8:-4] = bytes(4)  # a wrong CRC: the full decode fails, the trial does not see it
    errors, limits = _decode_errors(bytes(stream))
    assert limits == [] and any("gzip stream at 0x0" in e for e in errors)


@pytest.mark.parametrize("codec, comp", [("gzip", 1), ("lzma", 3), ("xz", 3), ("bzip2", 2)])
def test_compressed_uimage_has_no_size_trailer_note(codec, comp):
    image = kernel_image(MIPS)
    analysis = analyze(uimage(compress(codec, image.data), comp=comp), decoders=DECODERS)
    assert analysis.found and "appended size" not in analysis.payload.layers[-1].note


def test_uncompressed_uimage_with_an_understated_size_still_finds_the_kernel():
    image = kernel_image(MIPS)
    plain = analyze(image.data)
    analysis = analyze(uimage(image.data, comp=0, size=len(image.data) // 4))
    assert analysis.found and analysis.plan.platform == "linux-mips"
    assert analysis.payload.data == image.data and analysis.payload.layers[-1].offset == 64
    assert "searched from the header to the end of the input" in analysis.payload.layers[-1].note
    assert (analysis.plan.image_base, analysis.plan.base_source) == (plain.plan.image_base, plain.plan.base_source)
    exact = list(candidates(uimage(image.data, comp=0), DECODERS))
    assert len([p for p in exact if p.layers[-1].kind == "uimage"]) == 1  # no second cut-out when the size is right


def test_uimage_whose_compression_field_does_not_match_the_data_is_cut_out():
    image = kernel_image(MIPS)
    plain = analyze(image.data)
    for comp in (1, 4):  # gzip and lzo named, the data stored as it is
        blob = uimage(image.data, comp=comp)
        info = identify(blob)
        assert info.uncompressed and info.codec is None and "no known compression magic" in info.notes[-1]
        analysis = analyze(blob)
        assert analysis.found and analysis.payload.data == image.data
        assert analysis.plan.image_base == plain.plan.image_base
    assert not identify(uimage(compress("gzip", image.data), comp=1)).uncompressed


def test_report_names_the_uncompressed_uimage_data():
    image = kernel_image(MIPS)
    analysis = analyze(uimage(image.data, comp=0))
    text = plaintext_report(analysis, "t", "f") + markdown_report(analysis, "t", "f")
    assert f"uImage data at 0x40 ({len(image.data)} bytes; U-Boot uImage" in text and "uimage stream" not in text
    compressed = analyze(uimage(compress("gzip", image.data)), decoders=DECODERS)
    assert "gzip stream at 0x40" in plaintext_report(compressed, "t", "f")


def _decodes(blob, options=AnalyzeOptions()):
    lines = []
    analysis = analyze(blob, options, decoders=DECODERS, progress=lines.append)
    return analysis, [line for line in lines if line.startswith("Decompressing the ")]


def test_understated_uimage_rest_does_not_decode_or_warn_twice():
    body = bytes(range(32)) + gzip.compress(bytes(200000), mtime=0)
    blob = uimage(body, comp=0, size=len(body)) + bytes(100)
    analysis, decodes = _decodes(blob, AnalyzeOptions(max_output=100000))
    assert not analysis.found
    capped = [w for w in analysis.warnings if "gzip stream at 0x20" in w]
    assert len(capped) == 1 and "more than 100000 bytes" in capped[0]
    assert len(analysis.warnings) == len(set(analysis.warnings))
    assert len([e for e in analysis.errors if "gzip stream at 0x20" in e]) == 1
    assert decodes == ["Decompressing the gzip stream at 0x20"]  # decoded once, from the declared data


def test_understated_uimage_rest_skips_a_stream_decoded_in_full():
    body = bytes(range(32)) + gzip.compress(bytes(1000), mtime=0)
    analysis, decodes = _decodes(uimage(body, comp=0, size=len(body)) + bytes(100))
    assert not analysis.found and decodes == ["Decompressing the gzip stream at 0x20"]


def test_understated_uimage_rest_retries_a_stream_cut_by_the_declared_size():
    image = kernel_image(MIPS)
    body = bytes(range(32)) + compress("gzip", image.data)
    analysis, decodes = _decodes(uimage(body, comp=0, size=32 + (len(body) - 32) // 2))
    assert analysis.found and analysis.payload.data == image.data
    assert analysis.payload.layers[-1].kind == "gzip" and analysis.payload.layers[-1].offset == 0x20
    assert "searched from the header to the end of the input" in analysis.payload.layers[-2].note
    assert decodes.count("Decompressing the gzip stream at 0x20") <= 2


def _lz4_uimage(cut):
    """An uncompressed uImage holding 32 bytes, then an LZ4 frame of 8 MiB of zeros and the MIPS kernel."""
    stream = lz4_legacy(bytes(8 << 20) + kernel_image(MIPS).data)
    first = 4 + 4 + int.from_bytes(stream[4:8], "little")  # the magic and the first (full 8 MiB) block
    body = bytes(range(32)) + stream
    return uimage(body, comp=0, size=cut(first, len(body)))


@pytest.mark.parametrize("cut, decoded", [
    (lambda first, total: 32 + first, 2),  # the declared size ends at a block boundary: the frame stops there
    (lambda first, total: 32 + first + 2, 2),  # within 4 bytes of it
    (lambda first, total: 32 + first + 50, 2),  # inside block 2: incomplete, retried
    (lambda first, total: total, 1)])  # exact: found in the declared data, no second cut-out searched
def test_understated_uimage_rest_retries_an_lz4_frame_cut_at_a_block_boundary(cut, decoded):
    analysis, decodes = _decodes(_lz4_uimage(cut))
    assert analysis.found and analysis.plan.platform == "linux-mips", analysis.errors
    assert analysis.payload.layers[-1].kind == "lz4" and analysis.payload.layers[-1].offset == 0x20
    assert decodes.count("Decompressing the lz4 stream at 0x20") == decoded


def test_understated_uimage_rest_settles_only_streams_with_an_end_marker():
    # Both kinds end exactly at the declared size, with 100 more bytes after it.  A gzip stream (and an LZ4 frame
    # ended by its appended size) cannot change with a longer buffer: decoded once.  An LZ4 frame that ends with
    # the input may go on: decoded again from the wider cut-out.
    for stream, once in ((gzip.compress(bytes(1000), mtime=0), True), (lz4_legacy(bytes(1000)), True),
                         (lz4_legacy(bytes(1000), trailer=False), False)):
        body = bytes(range(32)) + stream
        analysis, decodes = _decodes(uimage(body, comp=0, size=len(body)) + bytes(100))
        codec = "gzip" if stream[:2] == b"\x1f\x8b" else "lz4"
        assert not analysis.found
        assert decodes.count(f"Decompressing the {codec} stream at 0x20") == (1 if once else 2), codec


def test_understated_uimage_rest_records_each_error_once():
    zboot = bytearray(0x80)  # an EFI zboot header whose declared gzip payload is corrupt
    zboot[0:2] = b"MZ"
    zboot[4:8] = b"zimg"
    zboot[8:16] = (0x80).to_bytes(4, "little") + (64).to_bytes(4, "little")
    body = bytes(zboot) + b"\x1f\x8b\x08\x00" + bytes(4) + b"\x00\x03" + b"\xff" * 54
    analysis = analyze(uimage(body, comp=0, size=len(body)) + bytes(100), decoders=DECODERS)
    assert not analysis.found and len(analysis.candidates) >= 2  # both cut-outs were searched
    corrupt = [e for e in analysis.errors if "gzip stream at 0x80: corrupt gzip stream" in e]
    missing = [e for e in analysis.errors if e.endswith("uimage@0x40: no kallsyms table")]
    assert len(corrupt) == 1 and len(missing) == 1
    assert len(analysis.errors) == len(set(analysis.errors))
