from __future__ import annotations

import gzip

import pytest

from kernel_image_loader.core import unwrap
from kernel_image_loader.core.errors import AnalysisCancelled
from kernel_image_loader.core.model import ArchHint
from kernel_image_loader.core.unwrap import candidates, identify, merge_hints

from kernelfixtures import (DECODERS, Spec, arm_zimage, bzimage, compress, efi_zboot, elf_file, elf_kernel,
                            elf_vmlinuz, kernel_image, size_append)

CODECS = ("gzip", "xz", "lzma", "bzip2", "lz4", "zstd")


def payloads(data, decoders=DECODERS, **kwargs):
    errors = []
    found = list(candidates(data, decoders, errors=errors, **kwargs))
    return found, errors


def test_identify_bzimage():
    info = identify(bzimage(b"\x1f\x8b\x08\x00" + bytes(16)))
    assert info.kind == "bzimage" and info.codec == "gzip" and info.payload_offset == 5 * 512 + 0x300
    assert (info.arch.machine, info.arch.bits, info.arch.source) == ("x86_64", 64, "bzImage header")
    assert "boot protocol 2.15" in info.notes[0]
    old = identify(bzimage(b"payload", version=0x206, setup_sects=0, bits64=False))
    assert old.payload_offset is None and old.arch.machine == "x86" and old.arch.bits is None
    assert "before 2.08" in old.notes[1] and "4 setup sectors" in old.notes[0]
    beyond = identify(bzimage(b"xx", declared_length=50))
    assert beyond.payload_size == 50


@pytest.mark.parametrize("big", [False, True])
def test_identify_arm_images(big):
    info = identify(arm_zimage(b"payload", big=big))
    assert info.kind == "arm-zimage" and info.arch == ArchHint("arm", 32, big, "ARM zImage header")
    image = kernel_image(Spec(header="arm64", big=big))
    info = identify(image.data)
    assert info.kind == "arm64-image" and info.arch == ArchHint("aarch64", 64, big, "arm64 Image header")
    assert "image_size" in info.notes[0]


def test_identify_riscv_zboot_elf_pe_and_raw():
    assert identify(kernel_image(Spec(header="riscv")).data).kind == "riscv-image"
    only_old_magic = bytearray(kernel_image(Spec(header="riscv")).data[:0x80])
    only_old_magic[0x38:0x3C] = b"\x00\x00\x00\x00"
    assert identify(bytes(only_old_magic)).arch.machine == "riscv"
    zboot = identify(efi_zboot(b"\x1f\x8b\x08\x00" + bytes(16)))
    assert zboot.kind == "efi-zboot" and zboot.codec == "gzip" and zboot.payload_offset == 0x200
    assert zboot.arch == ArchHint("aarch64", 64, False, "EFI zboot PE header") and "gzip payload" in zboot.notes[0]
    assert identify(efi_zboot(b"x", machine=0x5064)).arch.machine == "riscv"
    unknown = identify(efi_zboot(b"x", machine=0x1234, comp=b"\x01\x02"))
    assert unknown.arch == ArchHint() and "? payload" in unknown.notes[0]
    elf, _ = elf_file([(0x1000, b"x", 5, 1)], bits=32, big=True, machine=8)
    assert identify(elf).kind == "elf"
    pe = bytearray(0x100)
    pe[0:2] = b"MZ"
    pe[0x3C] = 0x80
    pe[0x80:0x86] = b"PE\x00\x00\x64\x86"
    assert identify(bytes(pe)).kind == "pe" and identify(bytes(pe)).arch.machine == "x86_64"
    pe[0x80:0x82] = b"NE"
    assert identify(bytes(pe)).kind == "raw"
    pe[0x3C] = 0xFF
    assert identify(bytes(pe)).kind == "raw"
    assert identify(b"").kind == "raw" and identify(b"MZ").kind == "raw" and identify(bytes(0x40)).kind == "raw"


def test_merge_hints():
    header = ArchHint("arm", 32, None, "ARM zImage header")
    elf = ArchHint("arm", None, True, "wrapper ELF")
    assert merge_hints(header, elf) == ArchHint("arm", 32, True, "wrapper ELF")
    assert merge_hints(ArchHint(), ArchHint()) == ArchHint()
    zboot = ArchHint("aarch64", 64, False, "EFI zboot PE header")
    image = ArchHint("aarch64", 64, True, "arm64 Image header")
    assert merge_hints(zboot, image) == image
    other = ArchHint("x86", 32, False, "PE header")
    assert merge_hints(ArchHint("arm", None, None, "ARM zImage header"), other).bits is None


def test_raw_input_is_the_first_and_only_candidate():
    image = kernel_image(Spec())
    found, errors = payloads(image.data)
    assert [p.description for p in found] == ["input@0x0"] and found[0].data == image.data and not errors
    assert found[0].layers[0].note == "raw"


def test_bzimage_with_an_elf_payload():
    elf, _image = elf_kernel(Spec())
    blob = bzimage(compress("gzip", elf))
    found, errors = payloads(blob)
    assert len(found) == 2 and not errors
    kernel = found[1]
    assert kernel.data == elf and kernel.elf is not None and kernel.layers[1].kind == "gzip"
    assert kernel.arch == ArchHint("x86_64", 64, False, "ELF payload")
    assert "appended size" not in kernel.layers[1].note


@pytest.mark.parametrize("codec", CODECS)
@pytest.mark.parametrize("big", [False, True])
def test_arm_zimage_with_every_codec(codec, big):
    image = kernel_image(Spec(ptr=4, big=big, layout="relative"))
    blob = arm_zimage(size_append(compress(codec, image.data), len(image.data)), big=big)
    found, errors = payloads(blob)
    kernel = found[-1]
    assert kernel.data == image.data and kernel.layers[-1].kind == codec and not errors
    assert kernel.arch == ArchHint("arm", 32, big, "ARM zImage header")
    if codec != "lz4":
        assert "the appended size matches" in kernel.layers[-1].note


@pytest.mark.parametrize("codec", ["gzip", "zstd", "lz4"])
def test_efi_zboot(codec):
    image = kernel_image(Spec(header="arm64"))
    found, errors = payloads(efi_zboot(compress(codec, image.data), comp=codec.encode()))
    assert found[-1].data == image.data and not errors
    assert found[-1].arch.source == "arm64 Image header" and found[-1].layers[-1].offset == 0x200


def test_elf_wrapped_vmlinuz_gives_the_wrapper_hint():
    image = kernel_image(Spec(ptr=4, big=True, layout="relative"))
    found, errors = payloads(elf_vmlinuz(compress("gzip", image.data)))
    assert found[0].elf is not None and found[-1].data == image.data and not errors
    assert found[-1].arch == ArchHint("mips", 32, True, "wrapper ELF")


def test_whole_file_stream_and_decoys():
    image = kernel_image(Spec())
    stream = compress("xz", image.data)
    decoy = b"\x1f\x8b\x08\x00" + bytes(6) + b"not deflate data at all" + bytes(64)
    found, errors = payloads(decoy + stream)
    assert found[-1].data == image.data and found[-1].layers[-1].offset == len(decoy) and not errors


def test_declared_payload_problems_are_reported():
    _found, errors = payloads(bzimage(b"\x1f\x8b\x08\x00" + bytes(16), declared_length=1 << 30))
    assert any("runs past the end" in e for e in errors)
    _found, errors = payloads(bzimage(b"no magic here" * 4))
    assert any("no known compression magic" in e for e in errors)
    _found, errors = payloads(bzimage(b"\x1f\x8b\x08\x00" + bytes(40)))
    assert any("gzip stream at" in e for e in errors)
    old, errors = payloads(bzimage(compress("gzip", b"kernel bytes " * 100), version=0x206))
    assert old[-1].data == b"kernel bytes " * 100 and not errors


def test_size_trailer_mismatch_is_noted():
    elf, _ = elf_kernel(Spec())
    stream = compress("lzma", elf)
    found, _errors = payloads(bzimage(size_append(stream, len(elf) + 1)))
    assert "differs" in found[-1].layers[-1].note


def test_unsupported_and_missing_decoders_are_collected():
    image = kernel_image(Spec())
    lzo = b"\x89LZO\x00\r\n\x1a\n" + bytes(64)
    found, errors = payloads(lzo + compress("zstd", image.data), decoders={})
    assert len(found) == 1
    assert any("LZO" in e for e in errors) and any("zstd transform" in e for e in errors)


def test_truncated_payload_is_kept_with_a_note():
    image = kernel_image(Spec())
    stream = compress("gzip", image.data)
    found, _errors = payloads(stream[:len(stream) - 40])
    assert "truncated" in found[-1].layers[-1].note and image.data.startswith(found[-1].data[:1000])


def test_depth_and_decode_caps():
    nested = b"innermost kernel " * 50
    for _ in range(5):
        nested = gzip.compress(nested, mtime=0)
    found, errors = payloads(nested)
    # Stored deflate blocks repeat the inner headers, so a level may be reached twice; never deeper than 3.
    assert 4 <= len(found) <= 5 and max(len(p.layers) for p in found) == 4
    assert b"innermost kernel" not in b"".join(p.data for p in found)
    many = b"".join(gzip.compress(bytes([n]) * 100, mtime=0) + b"\x00" * 8 for n in range(6))
    found, errors = payloads(many)
    assert len(found) == 5 and any("more compressed streams" in e for e in errors)
    found, errors = payloads(many, max_decodes=0)
    assert len(found) == 1
    with pytest.raises(ValueError):
        list(candidates(b"", max_depth=4))
    with pytest.raises(ValueError):
        list(candidates(b"", max_decodes=-1))
    assert [p.description for p in candidates(bytearray(b"plain"))] == ["input@0x0"]


def test_magic_hits_are_capped(monkeypatch):
    monkeypatch.setattr(unwrap, "MAX_HITS", 3)
    blob = b"".join(b"\x1f\x8b\x08\x00" + bytes(6) + b"garbage!" for _ in range(10))
    found, errors = payloads(blob)
    assert len(found) == 1
    assert errors == ["input@0x0: more than 3 plausible gzip streams were found; only the first 3 are tried (the "
                      "next is at 0x36)"]  # the cap is reported, not silent


def test_the_plausible_stream_cap_is_reported_when_it_hides_the_kernel(monkeypatch):
    monkeypatch.setattr(unwrap, "MAX_HITS", 3)
    image = kernel_image(Spec(header="arm64"))
    decoys = b"".join(b"\x1f\x8b\x08\x00" + bytes(6) + b"garbage!" for _ in range(5))
    found, errors = payloads(decoys + compress("gzip", image.data))
    assert len(found) == 1  # the real stream is the 6th plausible hit: not tried
    assert any("more than 3 plausible gzip streams" in e and "only the first 3 are tried" in e for e in errors)
    few = b"".join(b"\x1f\x8b\x08\x00" + bytes(6) + b"garbage!" for _ in range(2))  # 3 in all: none dropped
    found, errors = payloads(few + compress("gzip", image.data))
    assert found[-1].data == image.data and not any("plausible" in e for e in errors)


def test_cancellation_propagates():
    image = kernel_image(Spec())
    blob = arm_zimage(compress("gzip", image.data))
    with pytest.raises(AnalysisCancelled):
        list(candidates(blob, should_cancel=lambda: True))
    steps = []
    list(candidates(blob, progress=steps.append))
    assert any("Decompressing the gzip stream" in s for s in steps)


def test_arm_zimage_byte_order_comes_from_the_endianness_flag():
    be8 = arm_zimage(b"payload", big=True)
    assert be8[0x24:0x28] == b"\x18\x28\x6f\x01" and be8[0x30:0x34] == b"\x04\x03\x02\x01"  # magic LE, flag BE
    assert identify(be8).arch == ArchHint("arm", 32, True, "ARM zImage header")
    be32 = arm_zimage(b"payload", big=True, be32=True)
    assert be32[0x24:0x28] == b"\x01\x6f\x28\x18" and identify(be32).arch.big_endian is True
    little = bytearray(arm_zimage(b"payload"))
    little[0x30:0x34] = bytes(4)  # no flag (older kernels): the magic's byte order decides
    assert identify(bytes(little)).arch.big_endian is False


@pytest.mark.parametrize("codec", ["xz", "lzma", "lz4", "zstd", "gzip"])
def test_efi_zboot_size_trailer_follows_makefile_zboot(codec):
    image = kernel_image(Spec(header="arm64"))
    stream = compress(codec, image.data)
    if codec == "lz4":
        stream = stream[:-4]  # the frame without its own appended size: the zboot build adds it
    blob = efi_zboot(stream, comp=codec.encode(), appended_size=None if codec == "gzip" else len(image.data))
    found, errors = payloads(blob)
    assert found[-1].data == image.data and not errors
    assert "differs" not in found[-1].layers[-1].note
    wrong = efi_zboot(stream, comp=codec.encode(), appended_size=len(image.data) + 1)
    if codec != "gzip":
        assert "differs" in payloads(wrong)[0][-1].layers[-1].note


@pytest.mark.parametrize("decoy", [b"\x5d\x00\x00\x00", b"\x1f\x8b\x08\xff", b"BZh!"])
def test_ordinary_data_with_many_magic_bytes_does_not_hide_the_kernel(decoy):
    image = kernel_image(Spec(header="arm64"))
    found, errors = payloads(decoy * (unwrap.MAX_HITS + 50) + compress("lzma", image.data))
    assert found[-1].data == image.data and not errors


def test_raw_magic_hits_are_capped(monkeypatch):
    monkeypatch.setattr(unwrap, "MAX_RAW_HITS", 10)
    image = kernel_image(Spec(header="arm64"))
    found, errors = payloads(b"\x5d\x00\x00\x00" * 20 + compress("lzma", image.data))
    assert len(found) == 1  # the stream after the first 10 raw hits is not looked at
    assert "input@0x0: more than 10 lzma magic hits were found; only the first 10 are looked at (the next is at " \
        "0x28)" in errors
    found, errors = payloads(b"\x5d\x00\x00\x00" * 2 + compress("lzma", image.data))
    assert found[-1].data == image.data and not any("magic hits" in e for e in errors)


def test_total_decoded_output_is_capped(monkeypatch):
    nested = b"innermost kernel " * 4000
    for _ in range(3):
        nested = gzip.compress(nested, mtime=0)
    outer = gzip.decompress(nested)
    middle = gzip.decompress(outer)
    monkeypatch.setattr(unwrap, "MAX_TOTAL_OUTPUT", 60000)  # the innermost 68000 bytes do not fit
    found, errors = payloads(nested)
    assert any("more than" in e for e in errors) and found[-1].data == middle
    assert sum(len(p.data) for p in found[1:]) <= 60000
    monkeypatch.setattr(unwrap, "MAX_TOTAL_OUTPUT", len(outer) + len(middle))
    found, errors = payloads(nested)
    assert any("add up to" in e for e in errors) and found[-1].data == middle


def test_trials_stop_when_the_buffer_allowance_is_used(monkeypatch):
    blob = b"".join(gzip.compress(bytes([n]) * 100, mtime=0) for n in range(4))
    allowance = 2 * len(blob) + unwrap.TRIAL_INPUT
    real = unwrap.decode_stream

    def reads_everything(codec, data, offset, *, max_out, meter=None, **kwargs):
        if meter is not None:  # a trial that read all it was allowed and found a real stream so far
            meter.used = meter.limit
            raise unwrap.LimitError("more than the trial output")
        return real(codec, data, offset, max_out=max_out, **kwargs)

    monkeypatch.setattr(unwrap, "decode_stream", reads_everything)
    found, errors = payloads(blob)
    assert len(found) == 3  # the input, then two streams: the trials of those read the whole allowance
    assert errors == [f"input@0x0: the trial decodes read the {allowance} input bytes allowed for this buffer; the "
                      "remaining streams are not tried"]
