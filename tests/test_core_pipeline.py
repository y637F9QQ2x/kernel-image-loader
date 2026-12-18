from __future__ import annotations

import hashlib

import pytest

from kernel_image_loader.core.errors import AnalysisCancelled
from kernel_image_loader.core.model import ViewFacts
from kernel_image_loader.core.pipeline import AnalyzeOptions, analyze

from kernelfixtures import (ARM_ENTRY, DECODERS, Spec, arm_zimage, bzimage, compress, efi_zboot, elf_kernel,
                            elf_vmlinuz, kernel_image, riscv_image, size_append)


def check(analysis, image, platform):
    assert analysis.found, analysis.errors
    assert analysis.plan.platform == platform
    names = {s.name for s in analysis.plan.symbols}
    func = next(n for n, t, _a in image.symbols if t == "T" and n.startswith("alpha"))
    assert func in names and analysis.kallsyms.layout.count == len(image.symbols)


def test_bzimage_end_to_end():
    elf, image = elf_kernel(Spec())
    blob = bzimage(size_append(compress("gzip", elf), len(elf)))
    analysis = analyze(blob)
    check(analysis, image, "linux-x86_64")
    assert analysis.sha256 == hashlib.sha256(blob).hexdigest() and analysis.source_size == len(blob)
    assert analysis.plan.base_source == "elf" and analysis.payload.elf is not None
    assert analysis.candidates[0].startswith("input@0x0") and "gzip" in analysis.candidates[1]
    assert any("no kallsyms table" in e for e in analysis.errors)


@pytest.mark.parametrize("codec", ["gzip", "xz", "lzma", "bzip2", "lz4", "zstd"])
def test_arm64_image_with_every_codec(codec):
    image = kernel_image(Spec(header="arm64"))
    analysis = analyze(compress(codec, image.data), decoders=DECODERS)
    check(analysis, image, "linux-aarch64")
    assert analysis.payload.layers[-1].kind == codec and analysis.plan.base_source == "table-symbol"


@pytest.mark.parametrize("big", [False, True])
def test_arm_zimage(big):
    image = kernel_image(Spec(ptr=4, big=big, layout="relative"))
    analysis = analyze(arm_zimage(size_append(compress("gzip", image.data), len(image.data)), big=big))
    check(analysis, image, "linux-armv7eb" if big else "linux-armv7")


def test_efi_zboot_and_riscv():
    image = kernel_image(Spec(header="arm64"))
    check(analyze(efi_zboot(compress("zstd", image.data), comp=b"zstd"), decoders=DECODERS), image, "linux-aarch64")
    riscv = kernel_image(Spec(header="riscv"))
    check(analyze(riscv.data), riscv, "linux-rv64gc")


def test_mips_vmlinuz_wrapped_in_elf():
    image = kernel_image(Spec(ptr=4, big=True, layout="absolute", num_syms_width=4))
    analysis = analyze(elf_vmlinuz(compress("gzip", image.data)))
    check(analysis, image, "linux-mips")
    assert analysis.payload.arch.source == "wrapper ELF"


def test_headerless_image_takes_hints_from_the_view():
    image = kernel_image(Spec(ptr=4, layout="anchored", table_symbols=False))
    plain = analyze(image.data)
    assert plain.found and plain.plan.platform is None
    viewed = analyze(image.data, AnalyzeOptions(view=ViewFacts("linux-mipsel", 4, False)))
    assert viewed.plan.platform == "linux-mipsel" and viewed.kallsyms.layout.pointer_size == 4
    override = analyze(image.data, AnalyzeOptions(platform_override="linux-armv7"))
    assert override.plan.platform == "linux-armv7"


def test_nothing_found_collects_the_reasons():
    analysis = analyze(b"\x00" * 4096 + b"\x89LZO\x00\r\n\x1a\n" + bytes(64))
    assert not analysis.found and analysis.payload is None and analysis.plan is None
    assert any("LZO" in e for e in analysis.errors) and any("no kallsyms table" in e for e in analysis.errors)
    image = kernel_image(Spec())
    no_zstd = analyze(compress("zstd", image.data))
    assert not no_zstd.found and any("zstd transform" in e for e in no_zstd.errors)
    assert analyze(bytearray(b"tiny")).candidates == ("input@0x0 (4 bytes)",)


def test_progress_messages():
    image = kernel_image(Spec())
    steps = []
    analyze(compress("gzip", image.data), progress=steps.append)
    assert steps[0] == "Hashing the input" and any(s.startswith("Searching input@0x0 > gzip") for s in steps)


@pytest.mark.parametrize("after", [0, 1, 3, 6, 12])
def test_cancellation_at_several_polls(after):
    elf, _image = elf_kernel(Spec())
    blob = bzimage(compress("gzip", elf))
    polls = []

    def should_cancel():
        polls.append(1)
        return len(polls) > after

    with pytest.raises(AnalysisCancelled):
        analyze(blob, should_cancel=should_cancel)


def test_riscv_image_with_4_byte_aligned_64_bit_place_relative_tables():
    # 7.0 aligns every kallsyms label to 4 bytes: these tables are byte for byte those of a 32-bit kernel.
    image = kernel_image(Spec(layout="place-relative", ptr=4, base=0xFFFFFFFF80000000, header="riscv",
                              table_symbols=False))
    for blob in (image.data, compress("gzip", image.data)):
        for view in (ViewFacts("linux-rv64gc", 8, False), None, ViewFacts("linux-mipsel", 4, False)):
            analysis = analyze(blob, AnalyzeOptions(view=view))
            assert analysis.found and analysis.payload.container == "riscv-image"
            assert analysis.kallsyms.layout.pointer_size == 8 and analysis.plan.platform == "linux-rv64gc"
            inferred = any("do not record the pointer size" in w for w in analysis.warnings)
            assert inferred == (view is None or view.platform == "linux-mipsel")  # another machine's view is no hint
    rv32 = analyze(image.data, AnalyzeOptions(view=ViewFacts("linux-rv32gc", 4, False)))
    assert rv32.kallsyms.layout.pointer_size == 4 and rv32.plan.platform == "linux-rv32gc"


def test_riscv_image_symbols_land_on_their_code():
    data, image = riscv_image(Spec(table_symbols=False, base=0xFFFFFFFF80001000))
    for blob in (data, compress("gzip", data)):
        analysis = analyze(blob)
        plan = analysis.plan
        assert (plan.platform, plan.image_base, plan.base_source) == ("linux-rv64gc", 0xFFFFFFFF80000000,
                                                                       "linux_banner")
        payload = analysis.payload.data
        func = next(n for n, t, _a in image.symbols if t == "T" and n.startswith("alpha"))
        address = next(s.address for s in plan.symbols if s.name == func)
        assert address == image.address_of(func) and payload[address - plan.image_base:][:4] == ARM_ENTRY


@pytest.mark.parametrize("base", [0x40008000, 0xC0008000])
def test_7_0_non_relocatable_32_bit_kernels_keep_their_addresses(base):
    image = kernel_image(Spec(layout="abs-offsets", ptr=4, base=base, table_symbols=False))
    analysis = analyze(arm_zimage(compress("gzip", image.data)))
    plan = analysis.plan
    assert analysis.kallsyms.layout.address_mode == "offsets-absolute"
    assert (plan.platform, plan.image_base, plan.base_source) == ("linux-armv7", base, "_text")
    planned = {s.name: s.address for s in plan.symbols}
    exact = [(planned[name], address) for name, _type, address in image.symbols if name in planned]
    assert len(exact) > 600 and all(found == address for found, address in exact)
    labels = {t.name: t for t in plan.table_labels}
    assert "kallsyms_addresses" not in labels and labels["kallsyms_offsets"].element == "sint"
    assert labels["kallsyms_offsets"].address == base + image.tables["kallsyms_offsets"]
    assert not any("assumed" in w or "pointer size" in w for w in analysis.warnings)
