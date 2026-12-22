from __future__ import annotations

import dataclasses
import random

import pytest

from kernel_image_loader.core import mapping
from kernel_image_loader.core.elf import parse_elf
from kernel_image_loader.core.errors import AnalysisCancelled, ParseError
from kernel_image_loader.core.kallsyms import find_kallsyms
from kernel_image_loader.core.mapping import (detect_platform, find_banner, is_marker, plan_load,
                                              resolved_addresses)
from kernel_image_loader.core.model import ArchHint, ElfSegment, KernelPayload, Layer, ViewFacts

from kernelfixtures import ARM_ENTRY, BANNER, Spec, elf_file, elf_kernel, kernel_image, riscv_image


def raw_payload(spec: Spec, arch: ArchHint = ArchHint()):
    image = kernel_image(spec)
    payload = KernelPayload(image.data, (Layer("input", 0, len(image.data), "raw"),), arch)
    return image, payload, find_kallsyms(image.data)


def elf_payload(spec: Spec, machine: str = "x86_64", percpu: bool = False):
    elf, image = elf_kernel(spec, machine, percpu)
    info = parse_elf(elf)
    payload = KernelPayload(elf, (Layer("input", 0, len(elf), "elf"),), ArchHint(machine, 8 * spec.ptr, spec.big,
                                                                                    "ELF payload"), info)
    return image, payload, find_kallsyms(elf)


@pytest.mark.parametrize("machine, bits, big, expected", [
    ("x86", 32, False, "linux-x86"), ("x86", 64, False, "linux-x86_64"), ("x86_64", 64, False, "linux-x86_64"),
    ("x86_64", 32, False, "linux-x86"), ("arm", 32, False, "linux-armv7"), ("arm", 32, True, "linux-armv7eb"),
    ("aarch64", 64, False, "linux-aarch64"), ("aarch64", 64, True, None), ("mips", 32, True, "linux-mips"),
    ("mips", 32, False, "linux-mipsel"), ("mips", 64, True, "linux-mips64"), ("mips", 64, False, None),
    ("ppc", 32, True, "linux-ppc32"), ("ppc", 32, False, "linux-ppc32_le"), ("ppc", 64, True, "linux-ppc64"),
    ("ppc64", 64, False, "linux-ppc64_le"), ("ppc64", 32, True, "linux-ppc32"), ("riscv", 32, False, "linux-rv32gc"),
    ("riscv", 64, False, "linux-rv64gc"), ("loongarch", 64, False, None), ("s390", 64, True, None),
    (None, 64, False, None),
])
def test_platform_table(machine, bits, big, expected):
    assert detect_platform(machine, bits, big) == expected


def test_markers():
    for name in ("_text", "_etext", "__start___ksymtab", "__stop___param", "__end_rodata", "__bss_start",
                 "__init_begin", "__entry_text_start", "__irqentry_text_end", "_sinittext", "__per_cpu_start"):
        assert is_marker(name), name
    for name in ("start_kernel", "__x64_sys_read", "secondary_startup", "__memcpy", "irq_entries_start",
                 "__secure_start", "__pi__text"):
        assert not is_marker(name), name


def test_raw_arm64_image_plan():
    image, payload, kallsyms = raw_payload(Spec(header="arm64"), ArchHint("aarch64", 64, False, "arm64 Image header"))
    plan = plan_load(payload, kallsyms)
    assert (plan.platform, plan.platform_source) == ("linux-aarch64", "detected (arm64 Image header)")
    assert plan.image_base == image.base and plan.base_source == "table-symbol" and not plan.warnings
    names = [r.name for r in plan.regions]
    assert names == ["text", "rodata", "init", "data", "bss"]
    by_name = {r.name: r for r in plan.regions}
    assert by_name["text"].x and not by_name["text"].w and by_name["text"].semantics == "code"
    assert not by_name["rodata"].x and not by_name["rodata"].w
    assert by_name["init"].x and by_name["init"].w  # init text symbols make it executable
    assert by_name["bss"].backed == 0 and by_name["bss"].unbacked == 0x1000 and by_name["bss"].end == image.end
    assert by_name["data"].end == image.edata
    assert [s.name for s in plan.sections] == names
    symbols = {s.name: s for s in plan.symbols}
    assert not any(n.startswith(("__pfx_", "__cfi_", "$")) for n in symbols) and "absolute_value" not in symbols
    first = symbols[image.symbols[0][0]] if image.symbols[0][0] in symbols else None
    assert first is None or first.kind == "function"
    func = next(n for n, t, _a in image.symbols if t == "T" and n.startswith("alpha"))
    assert symbols[func].kind == "function" and symbols[func].type == "T"
    assert symbols["var_" + next(n for n, _t, _a in image.symbols if n.startswith("var_"))[4:]].kind == "data"
    head = next(s for s in plan.symbols if s.address == image.base)
    assert head.name == "head_entry" and set(head.aliases) == {"_text", "_stext", "_head"} and head.kind == "function"
    etext = next(s for s in plan.symbols if s.address == image.base + 0x5000)
    assert etext.kind == "data"  # only boundary markers at that address (and rodata objects)
    alias = next(s for s in plan.symbols if "__se_sys_" + s.name in s.aliases)
    assert alias.aliases[0].startswith("__se_sys_") and alias.aliases[1].startswith("__do_sys_")
    assert plan.count("aliases") >= 20 and plan.count("functions") > 600
    skipped = dict(plan.skipped)
    assert skipped["__pfx_ function padding labels"] == 200 and skipped["__cfi_ stubs"] == 10
    assert skipped["mapping symbols ($a, $d, $t, $x)"] == 2 and skipped["absolute symbols (type A)"] == 1
    assert plan.banner is not None and plan.banner.version == "6.6.0-synthetic"
    assert plan.banner.text == BANNER.decode().rstrip("\n") and plan.banner.address == image.base + 0x5000
    labels = {t.name: t for t in plan.table_labels}
    assert set(labels) == {"kallsyms_num_syms", "kallsyms_names", "kallsyms_markers", "kallsyms_token_table",
                           "kallsyms_token_index", "kallsyms_offsets", "kallsyms_relative_base",
                           "kallsyms_seqs_of_names"}
    assert all(t.has_symbol for t in labels.values())
    assert labels["kallsyms_token_index"].width == 2 and labels["kallsyms_token_index"].count == 256
    assert labels["kallsyms_offsets"].element == "sint" and labels["kallsyms_relative_base"].count == 0
    assert labels["kallsyms_names"].address == image.address_of("kallsyms_names")
    assert {p.address - p.offset for p in plan.probes} == {image.base}


def test_base_from_text_and_assumed():
    image, payload, kallsyms = raw_payload(Spec(table_symbols=False), ArchHint("aarch64", 64, False, "h"))
    plan = plan_load(payload, kallsyms)
    assert plan.base_source == "_text" and plan.image_base == image.base
    assert all(not t.has_symbol for t in plan.table_labels)
    stripped = dataclasses.replace(kallsyms, symbols=tuple(dataclasses.replace(e, name=f"x{e.index}_{e.name}")
                                                           if e.name in ("_text", "_head", "_stext") else e
                                                           for e in kallsyms.symbols))
    assumed = plan_load(payload, stripped)
    assert assumed.base_source == "assumed" and assumed.image_base == 0xFFFF800080000000
    assert any("assumed" in w for w in assumed.warnings)
    unknown = plan_load(dataclasses.replace(payload, arch=ArchHint()), stripped)
    assert unknown.image_base == 0 and any("offset 0 is mapped at address 0" in w for w in unknown.warnings)
    assert unknown.platform is None


def test_prefix_bytes_before_text_are_mapped_exactly():
    image, payload, kallsyms = raw_payload(Spec(prefix=0x123), ArchHint("aarch64", 64, False, "h"))
    plan = plan_load(payload, kallsyms)
    assert plan.image_base == image.base - 0x123 and plan.regions[0].start == image.base - 0x123


def test_inconsistent_table_symbols_are_warned():
    _image, payload, kallsyms = raw_payload(Spec(), ArchHint("aarch64", 64, False, "h"))
    moved = dataclasses.replace(kallsyms, symbols=tuple(dataclasses.replace(e, address=e.address + 8)
                                                        if e.name == "kallsyms_markers" else e
                                                        for e in kallsyms.symbols))
    assert any("do not agree" in w for w in plan_load(payload, moved).warnings)


def test_platform_override_view_platform_and_thumb():
    image, payload, kallsyms = raw_payload(Spec(ptr=4, thumb=True, layout="relative"))
    assert plan_load(payload, kallsyms).platform is None
    plan = plan_load(payload, kallsyms, platform_override="linux-armv7")
    assert plan.platform == "linux-armv7" and plan.platform_source == "setting"
    assert plan.thumb_platform == "linux-thumb2" and plan.machine == "arm"
    thumbs = [s for s in plan.symbols if s.thumb]
    assert thumbs and all(s.address % 2 == 0 and s.kind == "function" for s in thumbs)
    func = next(n for n, t, _a in image.symbols if t == "T" and n.startswith("alpha"))
    assert image.address_of(func) % 2 == 0  # nm, and so kallsyms, clears the Thumb bit: the code decides
    assert next(s for s in plan.symbols if s.name == func).address == image.address_of(func)
    view = plan_load(payload, kallsyms, view=ViewFacts("linux-armv7", 4, False))
    assert view.platform == "linux-armv7" and view.platform_source == "the view's platform"
    assert plan_load(payload, kallsyms, view=ViewFacts("linux-aarch64", 8, False)).platform is None
    mismatch = plan_load(payload, kallsyms, platform_override="linux-x86_64")
    assert any("does not match" in w for w in mismatch.warnings)
    unknown = plan_load(payload, kallsyms, platform_override="  custom-platform ")
    assert unknown.platform == "custom-platform" and unknown.thumb_platform is None
    even = plan_load(*raw_payload(Spec(ptr=4, layout="relative"))[1:], platform_override="linux-armv7")
    assert even.thumb_platform is None


def test_missing_platform_is_explained():
    _image, payload, kallsyms = raw_payload(Spec(big=True), ArchHint("aarch64", 64, True, "arm64 Image header"))
    plan = plan_load(payload, kallsyms)
    assert plan.platform is None and any("no platform" in w for w in plan.warnings)


def test_elf_payload_regions_sections_and_percpu():
    image, payload, kallsyms = elf_payload(Spec(layout="percpu", percpu_type="D"), percpu=True)
    plan = plan_load(payload, kallsyms)
    # The load address is the PT_LOAD holding _text, not the per-CPU PT_LOAD at address 0.
    assert plan.platform == "linux-x86_64" and plan.base_source == "elf" and plan.image_base == image.base
    assert sorted((r.name, r.x, r.w) for r in plan.regions) == [("load0", True, False), ("load1", True, True),
                                                                ("load2", False, True)]
    assert [r.start for r in plan.regions] == sorted(r.start for r in plan.regions)
    load1 = next(r for r in plan.regions if r.name == "load1")
    assert load1.unbacked == 0x1000 and load1.end == image.end
    assert {s.name for s in plan.sections} == {".text", ".rodata", ".init.text", ".data", ".bss"}
    assert {s.name: s.semantics for s in plan.sections}[".data"] == "data"
    percpu = [s for s in plan.symbols if s.name.startswith("percpu_")]
    assert len(percpu) == 6 and percpu[0].address == 0 and not plan.warnings


def test_elf_without_percpu_segment_skips_percpu_symbols():
    _image, payload, kallsyms = elf_payload(Spec(layout="percpu", percpu_type="D"))
    plan = plan_load(payload, kallsyms)
    assert plan.skipped_count("outside the mapped kernel") == 7  # the six per-CPU symbols and _end (one past)
    assert not any(s.name.startswith("percpu_") or s.name == "_end" for s in plan.symbols)


def test_elf_table_mismatch_is_warned():
    elf, image = elf_kernel(Spec())
    info = parse_elf(elf)
    shifted = dataclasses.replace(info, segments=tuple(dataclasses.replace(s, vaddr=s.vaddr + 0x1000)
                                                       for s in info.segments))
    payload = KernelPayload(elf, (Layer("input", 0, len(elf)),), ArchHint("x86_64", 64, False, "ELF payload"),
                            shifted)
    plan = plan_load(payload, find_kallsyms(elf))
    assert any("do not map" in w for w in plan.warnings)


def test_offsets_anchored_tables():
    image, payload, kallsyms = raw_payload(Spec(layout="anchored"), ArchHint("aarch64", 64, False, "h"))
    plan = plan_load(payload, kallsyms)
    assert plan.base_source == "assumed" and plan.image_base == 0xFFFF800080000000
    func = next(n for n, t, _a in image.symbols if t == "T" and n.startswith("alpha"))
    assert next(s for s in plan.symbols if s.name == func).address - plan.image_base == image.address_of(func) - \
        image.base
    _image, elf_payload_, elf_kallsyms = elf_payload(Spec(layout="anchored"))
    elf_plan = plan_load(elf_payload_, elf_kallsyms)
    assert next(s for s in elf_plan.symbols if s.name == func).address == image.address_of(func)
    no_tables = elf_payload(Spec(layout="anchored", table_symbols=False))
    text_plan = plan_load(no_tables[1], no_tables[2])
    assert next(s for s in text_plan.symbols if s.name == func).address == image.address_of(func)
    resolved = resolved_addresses(kallsyms, 0x1000)
    assert resolved[0] == 0x1000 + kallsyms.symbols[0].address


def test_anchored_elf_without_executable_or_text_symbols():
    elf, _image = elf_kernel(Spec(layout="anchored", table_symbols=False))
    info = parse_elf(elf)
    data_only = dataclasses.replace(info, segments=tuple(dataclasses.replace(s, flags=6) for s in info.segments))
    payload = KernelPayload(elf, (Layer("input", 0, len(elf)),), ArchHint("x86_64", 64, False, "ELF payload"),
                            data_only)
    plan = plan_load(payload, find_kallsyms(elf))
    assert plan.base_source == "elf"


def test_regions_without_boundaries_and_with_far_end():
    image, payload, kallsyms = raw_payload(Spec(), ArchHint("aarch64", 64, False, "h"))
    cuts = {"_etext", "__start_rodata", "__init_begin", "__init_end", "_sdata", "_edata", "__bss_start"}
    bare = dataclasses.replace(kallsyms, symbols=tuple(dataclasses.replace(e, name=f"y{e.index}")
                                                       if e.name in cuts else e for e in kallsyms.symbols))
    plan = plan_load(payload, bare)
    assert [(r.name, r.r, r.w, r.x, r.unbacked) for r in plan.regions] == [("image", True, True, True, 0x1000)]
    far = dataclasses.replace(bare, symbols=tuple(dataclasses.replace(e, address=e.address + (1 << 40))
                                                  if e.name == "_end" else e for e in bare.symbols))
    assert plan_load(payload, far).regions[0].unbacked == 0


def test_errors():
    _image, payload, kallsyms = raw_payload(Spec())
    with pytest.raises(ValueError):
        plan_load(payload, dataclasses.replace(kallsyms, symbols=kallsyms.symbols[:-1]))
    empty = dataclasses.replace(payload, data=b"")
    stripped = dataclasses.replace(kallsyms, symbols=tuple(dataclasses.replace(e, name=f"z{e.index}")
                                                           for e in kallsyms.symbols))
    with pytest.raises(ParseError, match="no bytes"):
        plan_load(empty, stripped)


def test_find_banner():
    data = b"xx" + b"Linux version 5.10.0-x (a@b) #1\n\x00junk"
    assert find_banner(data) == (2, "Linux version 5.10.0-x (a@b) #1", "5.10.0-x")
    assert find_banner(data, 2)[2] == "5.10.0-x"
    assert find_banner(b"no banner here") is None
    assert find_banner(b"Linux version \x00", 0) is None
    assert find_banner(data, 500) is None
    long = b"Linux version 9.9 " + b"y" * 1000
    assert len(find_banner(long)[1]) == mapping.MAX_BANNER
    assert find_banner(b"Linux version 1.2\xff tail")[1] == "Linux version 1.2"


def test_banner_falls_back_to_a_search():
    _image, payload, kallsyms = raw_payload(Spec(linux_banner=False), ArchHint("aarch64", 64, False, "h"))
    assert plan_load(payload, kallsyms).banner.version == "6.6.0-synthetic"
    _image, payload, kallsyms = raw_payload(Spec(banner=False), ArchHint("aarch64", 64, False, "h"))
    assert plan_load(payload, kallsyms).banner is None


def test_elf_file_helper_round_trip():
    elf, _positions = elf_file([(0x400000, b"\x90" * 16, 5, 16)], bits=64, big=False, machine=62)
    assert parse_elf(elf).segments[0].filesz == 16


def test_regions_are_clipped_to_the_address_space():
    _image, payload, kallsyms = elf_payload(Spec())
    info = payload.elf
    extra = (ElfSegment((1 << 64) - 0x100, 0, 0x1000, 1 << 40, 6), ElfSegment(1 << 64, 0, 16, 16, 6))
    plan = plan_load(dataclasses.replace(payload, elf=dataclasses.replace(info, segments=info.segments + extra)),
                     kallsyms)
    top = next(r for r in plan.regions if r.start == (1 << 64) - 0x100)
    assert top.end == 1 << 64 and top.backed == 0x100 and top.unbacked == 0
    assert all(r.end <= 1 << 64 for r in plan.regions)
    regions, _sections = mapping._raw_regions(0x1000, (1 << 32) - 0x100, {"_end": (1 << 32) + 0x5000}, 1 << 32)
    assert [(r.start, r.backed, r.unbacked) for r in regions] == [((1 << 32) - 0x100, 0x100, 0)]


def test_elf_segments_and_bss_left_out_of_the_plan_are_reported(monkeypatch):
    _image, payload, kallsyms = elf_payload(Spec())
    info = payload.elf
    plain = plan_load(payload, kallsyms)
    assert not any("not mapped" in w for w in plain.warnings)
    many = tuple(ElfSegment(0x10_0000_0000 + n * 0x1000, 0, 0x10, 0x10, 4) for n in range(70))
    plan = plan_load(dataclasses.replace(payload, elf=dataclasses.replace(info, segments=info.segments + many)),
                     kallsyms)
    dropped = len(info.segments) + 70 - mapping.MAX_REGIONS
    assert f"at least {dropped} PT_LOAD segments after the first {mapping.MAX_REGIONS} are not mapped" in plan.warnings
    extra = (ElfSegment((1 << 64) - 0x100, 0, 0x1000, 0x3000, 6), ElfSegment(1 << 64, 0, 16, 16, 6))
    plan = plan_load(dataclasses.replace(payload, elf=dataclasses.replace(info, segments=info.segments + extra)),
                     kallsyms)
    number = len(info.segments)
    assert (f"PT_LOAD {number} at {(1 << 64) - 0x100:#x} runs past the top of the address space; {0x1000 - 0x100} "
            "file bytes are not mapped") in plan.warnings
    assert any(w.startswith(f"PT_LOAD {number} at {(1 << 64) - 0x100:#x}: {0x2000} of its {0x2000} zero-filled")
               for w in plan.warnings)
    assert f"PT_LOAD {number + 1} at {1 << 64:#x} is outside the 64-bit address space; its 16 bytes are not mapped" \
        in plan.warnings
    monkeypatch.setattr(mapping, "MAX_FILL", 0x100)
    bss = (ElfSegment(0x20_0000_0000, 0, 0x10, 0x1010, 6),)
    plan = plan_load(dataclasses.replace(payload, elf=dataclasses.replace(info, segments=info.segments + bss)),
                     kallsyms)
    region = next(r for r in plan.regions if r.start == 0x20_0000_0000)
    assert region.unbacked == 0x100
    assert any(f"{0x1000 - 0x100} of its {0x1000} zero-filled (bss) bytes are not mapped" in w for w in plan.warnings)


def test_raw_bytes_and_bss_left_out_of_the_plan_are_reported():
    warnings = []
    regions, _sections = mapping._raw_regions(0x1000, (1 << 32) - 0x100, {"_end": (1 << 32) + 0x5000}, 1 << 32,
                                              warnings)
    assert [(r.start, r.backed, r.unbacked) for r in regions] == [((1 << 32) - 0x100, 0x100, 0)]
    assert f"the last {0x1000 - 0x100} bytes of the image lie at or above the top of the 32-bit address space and " \
        "are not mapped" in warnings
    assert any(w.startswith(f"_end ({(1 << 32) + 0x5000:#x})") and "bss up to it is not mapped" in w for w in warnings)
    warnings = []
    far = 0x8000_0000 + 0x1000 + mapping.MAX_FILL + 1
    regions, _sections = mapping._raw_regions(0x1000, 0x8000_0000, {"_end": far}, 1 << 32, warnings)
    assert regions[-1].end == 0x8000_1000
    assert warnings == [f"_end ({far:#x}) is {far - 0x8000_1000:#x} bytes past the end of the image, more than "
                        f"{mapping.MAX_FILL} bytes or past the top of the address space; the bss up to it is not "
                        "mapped"]
    warnings = []
    regions, _sections = mapping._raw_regions(0x1000, 0x8000_0000, {"_end": 0x8000_3000}, 1 << 32, warnings)
    assert regions[-1].end == 0x8000_3000 and warnings == []  # a bss within the cap is mapped, nothing to report


def in_space(plan, bits):
    top = 1 << bits
    assert all(0 <= r.start < r.end <= top for r in plan.regions)
    assert all(0 <= t.address < top for t in plan.table_labels) and all(0 <= p.address < top for p in plan.probes)
    assert all(0 <= s.address < top for s in plan.symbols)
    assert plan.banner is None or plan.banner.address is None or 0 <= plan.banner.address < top
    assert 0 <= plan.image_base < top


@pytest.mark.parametrize("layout", ["percpu", "nf-percpu"])
def test_real_percpu_layouts_load_at_the_text_segment(layout):
    image, payload, kallsyms = elf_payload(Spec(layout=layout), percpu=True)
    plan = plan_load(payload, kallsyms)
    assert plan.regions[0].start == 0 and plan.regions[0].name == "load2"  # the per-CPU PT_LOAD at address 0
    assert plan.image_base == image.base and plan.anchor_address() == image.base and plan.base_source == "elf"
    assert plan.skipped_count("absolute symbols (type A)") == 7  # six per-CPU symbols (type A) and absolute_value
    assert not any(s.name.startswith("percpu_") for s in plan.symbols)
    in_space(plan, 64)


def test_a_kernel_below_its_link_address_in_a_dump_is_clipped_at_zero():
    spec = Spec(ptr=4, layout="relative", base=0x8000, prefix=1 << 20, filler=False, functions=40)
    image, payload, kallsyms = raw_payload(spec, ArchHint("arm", 32, False, "h"))
    plan = plan_load(payload, kallsyms)
    assert plan.base_source == "table-symbol" and plan.image_base == 0
    assert plan.regions[0].start == 0 and plan.regions[0].offset == (1 << 20) - 0x8000
    assert any("below address 0" in w for w in plan.warnings)
    func = next(n for n, t, _a in image.symbols if t == "T" and n.startswith("alpha"))
    assert next(s for s in plan.symbols if s.name == func).address == image.address_of(func)
    labels = {t.name: t.address for t in plan.table_labels}
    assert labels["kallsyms_token_table"] == image.address_of("kallsyms_token_table")
    in_space(plan, 32)
    regions, _sections = mapping._raw_regions(0x1000, -0x2000, {}, 1 << 32)
    assert regions == []  # nothing of the image lands at or above address 0


def test_place_relative_tables_of_7_0():
    image, payload, kallsyms = raw_payload(Spec(layout="place-relative"), ArchHint("aarch64", 64, False, "h"))
    plan = plan_load(payload, kallsyms)
    assert plan.base_source == "assumed" and plan.image_base == 0xFFFF800080000000
    func = next(n for n, t, _a in image.symbols if t == "T" and n.startswith("alpha"))
    assert next(s for s in plan.symbols if s.name == func).address - plan.image_base == \
        image.address_of(func) - image.base
    shifted = raw_payload(Spec(layout="place-relative", prefix=0x100), ArchHint("aarch64", 64, False, "h"))
    shifted_plan = plan_load(shifted[1], shifted[2])
    assert shifted_plan.image_base == 0xFFFF800080000000 - 0x100  # _text lands on the usual address
    assert next(s for s in shifted_plan.symbols if s.address == 0xFFFF800080000000).name == "head_entry"
    for table_symbols in (True, False):
        spec = Spec(layout="place-relative", table_symbols=table_symbols)
        _image, elf_payload_, elf_kallsyms = elf_payload(spec)
        elf_plan = plan_load(elf_payload_, elf_kallsyms)
        assert elf_plan.image_base == image.base and not elf_plan.warnings
        assert next(s for s in elf_plan.symbols if s.name == func).address == image.address_of(func)
        labels = {t.name: t.address for t in elf_plan.table_labels}
        assert labels["kallsyms_offsets"] == image.base + kernel_image(spec).tables["kallsyms_offsets"]


def test_thumb_bit_symbols_still_mark_thumb_functions():
    image, payload, kallsyms = raw_payload(Spec(ptr=4, thumb=True, thumb_bit=True, layout="relative"))
    plan = plan_load(payload, kallsyms, platform_override="linux-armv7")
    func = next(n for n, t, _a in image.symbols if t == "T" and n.startswith("alpha"))
    assert image.address_of(func) % 2 == 1 and plan.thumb_platform == "linux-thumb2"
    assert next(s for s in plan.symbols if s.name == func).address == image.address_of(func) - 1


def test_thumb_kernel_reads_the_first_instruction():
    arm = b"\x10\x40\x2d\xe9" * 64
    thumb = b"\x70\xb5\x04\x46" * 64
    def at(address):
        return address

    assert mapping.thumb_kernel(list(range(0, 256, 4)), arm, at) == (False, 64)
    assert mapping.thumb_kernel(list(range(0, 256, 4)), thumb, at) == (True, 64)
    mixed = b"".join(arm[:4] if n % 2 else thumb[:4] for n in range(64))
    assert mapping.thumb_kernel(list(range(0, 256, 4)), mixed, at) == (None, 64)
    assert mapping.thumb_kernel([0, 4], arm, at) == (None, 2)  # too few to tell
    assert mapping.thumb_kernel([0, 1000, -8], arm, lambda a: None if a == 1000 else a)[1] == 1
    assert mapping.thumb_kernel(list(range(0, 64, 4)), bytes(64), at) == (None, 0)  # zero words are not code
    image, payload, kallsyms = raw_payload(Spec(ptr=4, layout="relative"))
    blob = bytearray(payload.data)
    coin = random.Random(5)
    for number in range(600):  # about half the functions look like Thumb-2
        if coin.random() < 0.5:
            offset = 0x100 + 0x20 * number
            blob[offset:offset + 4] = b"\x70\xb5\x04\x46"
    plan = plan_load(dataclasses.replace(payload, data=bytes(blob)), kallsyms, platform_override="linux-armv7")
    assert plan.thumb_platform is None and any("neither clearly ARM nor Thumb-2" in w for w in plan.warnings)


def test_plan_load_polls_for_cancellation():
    _image, payload, kallsyms = raw_payload(Spec(), ArchHint("aarch64", 64, False, "h"))
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 1

    with pytest.raises(AnalysisCancelled):
        plan_load(payload, kallsyms, should_cancel=cancel)
    many = dataclasses.replace(kallsyms.layout, count=len(kallsyms.symbols) * 20)
    symbols = tuple(dataclasses.replace(e, index=e.index + n * len(kallsyms.symbols))
                    for n in range(20) for e in kallsyms.symbols)
    big = dataclasses.replace(kallsyms, layout=many, symbols=symbols)
    calls.clear()
    with pytest.raises(AnalysisCancelled):
        plan_load(payload, big, should_cancel=lambda: calls.append(1) or len(calls) > 3)


def test_anchor_address_falls_back_to_the_first_region():
    _image, payload, kallsyms = raw_payload(Spec(), ArchHint("aarch64", 64, False, "h"))
    plan = plan_load(payload, kallsyms)
    assert plan.anchor_address() == plan.image_base
    moved = dataclasses.replace(plan, image_base=1)
    assert moved.anchor_address() == plan.regions[0].start
    assert dataclasses.replace(plan, regions=()).anchor_address() == plan.image_base


def test_elf_segments_without_bytes_or_memory_are_not_regions():
    _image, payload, kallsyms = elf_payload(Spec())
    info = payload.elf
    plan = plan_load(dataclasses.replace(payload, elf=dataclasses.replace(
        info, segments=info.segments + (ElfSegment(0x1000, 0, 0, 0x100, 6),))), kallsyms)
    assert any(r.start == 0x1000 for r in plan.regions)
    full = dataclasses.replace(info, segments=tuple(ElfSegment(0x100000 * n, 0, 0, mapping.MAX_FILL, 6)
                                                    for n in range(1, 4)) + info.segments)
    plan = plan_load(dataclasses.replace(payload, elf=full), kallsyms)
    assert all(r.end > r.start for r in plan.regions)  # the third fill-only segment finds the fill used up


# --------------------------------------------------------------------------- RISC-V Image head, banner size

RISCV_TEXT = 0xFFFFFFFF80001000


def riscv_payload(spec: Spec, head: int = 0x1000, data: bytes = b""):
    image_bytes, image = riscv_image(spec, head)
    data = data or image_bytes
    payload = KernelPayload(data, (Layer("input", 0, len(data), "riscv-image"),),
                            ArchHint("riscv", None, False, "RISC-V Image header"), container="riscv-image")
    return data, image, payload, find_kallsyms(data, machine_hint="riscv")


def entry_bytes(plan, data: bytes, address: int) -> bytes:
    region = next(r for r in plan.regions if r.start <= address < r.start + r.backed)
    offset = region.offset + address - region.start
    return data[offset:offset + 4]


def functions_land_on_their_code(plan, data: bytes, image) -> None:
    planned = {s.name: s.address for s in plan.symbols}
    names = [n for n, t, _a in image.symbols
             if t in "Tt" and n.startswith(("alpha", "bravo", "init_")) and n in planned]
    assert len(names) > 20
    for name in names:
        assert entry_bytes(plan, data, planned[name]) == ARM_ENTRY, name


@pytest.mark.parametrize("linux_banner, head, source", [(True, 0x1000, "linux_banner"), (False, 0x1000, "derived"),
                                                        (True, 0x2000, "linux_banner"), (False, 0x2000, "derived")])
def test_a_riscv_image_starts_at_start_a_page_or_more_before_text(linux_banner, head, source):
    spec = Spec(table_symbols=False, base=RISCV_TEXT + head - 0x1000, linux_banner=linux_banner)
    data, image, payload, kallsyms = riscv_payload(spec, head)
    plan = plan_load(payload, kallsyms)
    assert (plan.platform, plan.base_source, plan.image_base) == ("linux-rv64gc", source, spec.base - head)
    assert not plan.warnings and plan.regions[0].offset == 0
    functions_land_on_their_code(plan, data, image)
    assert plan.banner.address == spec.base + 0x5000 and entry_bytes(plan, data, plan.banner.address) == b"Linu"


def test_a_riscv_image_head_from_start_or_assumed():
    data, image, payload, kallsyms = riscv_payload(Spec(table_symbols=False, base=RISCV_TEXT, linux_banner=False))
    start = dataclasses.replace(kallsyms, symbols=tuple(
        dataclasses.replace(e, name="_start", address=RISCV_TEXT - 0x1000) if e.name == "head_entry" else e
        for e in kallsyms.symbols))
    plan = plan_load(payload, start)
    assert (plan.base_source, plan.image_base) == ("_start", RISCV_TEXT - 0x1000)
    functions_land_on_their_code(plan, data, image)
    only_start = dataclasses.replace(start, symbols=tuple(
        dataclasses.replace(e, name=f"q{e.index}") if e.name in ("_text", "_stext") else e for e in start.symbols))
    assert plan_load(payload, only_start).base_source == "_start"
    smudged = bytearray(data)
    smudged[0xFF0:0x1000] = b"\x13" * 16  # no zero padding before _text: nothing decides where it is
    _data, _image, smudged_payload, smudged_kallsyms = riscv_payload(Spec(table_symbols=False, base=RISCV_TEXT,
                                                                          linux_banner=False), data=bytes(smudged))
    assumed = plan_load(smudged_payload, smudged_kallsyms)
    assert (assumed.base_source, assumed.image_base) == ("assumed", RISCV_TEXT - 0x1000)
    assert any("RISC-V Image head" in w for w in assumed.warnings)
    arm64 = plan_load(dataclasses.replace(payload, container="arm64-image"), kallsyms)
    assert (arm64.base_source, arm64.image_base) == ("_text", RISCV_TEXT)  # other images start at _text


@pytest.mark.parametrize("layout", ["place-relative", "anchored"])
def test_riscv_relative_tables_put_start_at_the_link_address(layout):
    data, image, payload, kallsyms = riscv_payload(Spec(layout=layout, table_symbols=False, base=RISCV_TEXT))
    plan = plan_load(payload, kallsyms)
    assert (plan.base_source, plan.image_base) == ("assumed", 0xFFFFFFFF80000000)  # KERNEL_LINK_ADDR is _start
    functions_land_on_their_code(plan, data, image)
    planned = {s.name: s.address for s in plan.symbols}
    assert planned["head_entry"] == RISCV_TEXT  # the table values put _text a page after _start


def test_the_banner_size_counts_the_newline_and_the_nul():
    image, payload, kallsyms = raw_payload(Spec(header="arm64"), ArchHint("aarch64", 64, False, "h"))
    banner = plan_load(payload, kallsyms).banner
    assert banner.size == len(BANNER) + 1 and banner.text == BANNER.decode().rstrip("\n")
    assert mapping._banner(b"xxLinux version 5.10 (a)\n\x00tail", 2)[3] == len(b"Linux version 5.10 (a)\n") + 1
    assert mapping._banner(b"Linux version 1.2\xff tail")[3] == 0  # not ended by a NUL: no size
    assert mapping._banner(b"Linux version 9.9 " + b"y" * 1000)[3] == 0
    assert find_banner(b"xxLinux version 5.10 (a)\n\x00", 2) == (2, "Linux version 5.10 (a)", "5.10")


def test_a_banner_elsewhere_does_not_place_the_riscv_text():
    data, _image = riscv_image(Spec(table_symbols=False, base=RISCV_TEXT))
    decoy = bytearray(data)
    decoy[0x200:0x200 + len(BANNER) + 1] = BANNER + b"\x00"  # a first "Linux version" inside the head page
    _data, _image, payload, kallsyms = riscv_payload(Spec(table_symbols=False, base=RISCV_TEXT), data=bytes(decoy))
    plan = plan_load(payload, kallsyms)
    assert (plan.base_source, plan.image_base) == ("derived", RISCV_TEXT - 0x1000)
    bare = dataclasses.replace(kallsyms, symbols=tuple(dataclasses.replace(e, name=f"r{e.index}")
                                                       if e.name in ("_text", "_stext") else e
                                                       for e in kallsyms.symbols))
    assert plan_load(payload, bare).base_source == "_text"  # neither _text nor _start: the generic fallback
