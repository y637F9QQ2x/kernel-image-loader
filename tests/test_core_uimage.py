"""U-Boot legacy images (uImage) and unwrapping caps reported as warnings."""

from __future__ import annotations

import gzip

import pytest

from kernel_image_loader.core import unwrap
from kernel_image_loader.core.model import ArchHint
from kernel_image_loader.core.pipeline import analyze
from kernel_image_loader.core.report import markdown_report, plaintext_report
from kernel_image_loader.core.unwrap import candidates, identify

from kernelfixtures import DECODERS, Spec, arm_zimage, compress, kernel_image, uimage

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
