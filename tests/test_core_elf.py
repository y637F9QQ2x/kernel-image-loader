from __future__ import annotations

import struct

import pytest

from kernel_image_loader.core.elf import (MAX_SECTIONS_USED, arch_hint, is_elf, offset_to_va, parse_elf,
                                          va_to_offset)
from kernel_image_loader.core.errors import LimitError, ParseError

from kernelfixtures import ELF_MACHINES, Spec, elf_file, elf_kernel


@pytest.mark.parametrize("bits, big", [(32, False), (32, True), (64, False), (64, True)])
def test_segments_sections_and_address_mapping(bits, big):
    segments = [(0x80000000, b"\x11" * 0x300, 5, 0x300), (0x80001000, b"\x22" * 0x80, 6, 0x400)]
    sections = [(".text", 0x80000000, 0, 0, 0x300, 6), (".data", 0x80001000, 1, 0, 0x80, 3),
                (".bss", 0x80001080, 1, 0x80, 0x380, 0x80000003), (".comment", 0, 0, 0, 8, 0)]
    elf, positions = elf_file(segments, bits=bits, big=big, machine=ELF_MACHINES["mips"], sections=sections,
                              entry=0x80000010)
    info = parse_elf(elf)
    assert (info.bits, info.big_endian, info.machine, info.machine_name, info.entry) == (bits, big, 8, "mips",
                                                                                            0x80000010)
    assert [(s.vaddr, s.offset, s.filesz, s.memsz, s.flags) for s in info.segments] == [
        (0x80000000, positions[0], 0x300, 0x300, 5), (0x80001000, positions[1], 0x80, 0x400, 6)]
    assert [(s.name, s.addr, s.size) for s in info.sections] == [(".text", 0x80000000, 0x300),
                                                                  (".data", 0x80001000, 0x80),
                                                                  (".bss", 0x80001080, 0x380)]
    assert info.sections[2].type == 8 and not info.warnings
    assert va_to_offset(info, 0x80000010) == positions[0] + 0x10 and va_to_offset(info, 0x80001100) is None
    assert offset_to_va(info, positions[1] + 4) == 0x80001004 and offset_to_va(info, 0) is None
    hint = arch_hint(info, "ELF payload")
    assert (hint.machine, hint.bits, hint.big_endian, hint.source) == ("mips", bits, big, "ELF payload")
    assert is_elf(elf) and not is_elf(b"MZ")


def test_arch_hint_normalizes_word_size():
    elf, _ = elf_file([(0x1000, b"x", 5, 1)], bits=64, big=False, machine=ELF_MACHINES["x86"])
    assert arch_hint(parse_elf(elf), "s").machine == "x86_64"
    elf, _ = elf_file([(0x1000, b"x", 5, 1)], bits=64, big=True, machine=ELF_MACHINES["ppc"])
    assert arch_hint(parse_elf(elf), "s").machine == "ppc64"
    elf, _ = elf_file([(0x1000, b"x", 5, 1)], bits=32, big=False, machine=0x9999)
    assert parse_elf(elf).machine_name is None


def test_kernel_elf_fixture():
    elf, image = elf_kernel(Spec(), "x86_64", True)
    info = parse_elf(elf)
    assert info.machine_name == "x86_64" and len(info.segments) == 3 and info.segments[2].vaddr == 0
    assert va_to_offset(info, image.address_of("kallsyms_token_table")) == image.tables["kallsyms_token_table"]


def header(bits=64, big=False):
    elf, _ = elf_file([(0x1000, b"abcd", 5, 4)], bits=bits, big=big, machine=62)
    return bytearray(elf)


def test_malformed_headers():
    with pytest.raises(ParseError, match="not an ELF"):
        parse_elf(b"\x7fELG" + bytes(60))
    with pytest.raises(ParseError):
        parse_elf(b"\x7fELF\x03\x01" + bytes(60))
    with pytest.raises(ParseError):
        parse_elf(b"\x7fELF\x02\x01")
    elf = header()
    struct.pack_into("<H", elf, 54, 20)  # phentsize too small
    with pytest.raises(ParseError, match="too small"):
        parse_elf(bytes(elf))
    elf = header()
    struct.pack_into("<H", elf, 56, 5000)
    with pytest.raises(LimitError):
        parse_elf(bytes(elf))
    elf = header()
    struct.pack_into("<H", elf, 56, 65535)  # phnum 65535 in a small file
    with pytest.raises(LimitError):
        parse_elf(bytes(elf))
    elf = header()
    struct.pack_into("<H", elf, 56, 4000)
    with pytest.raises(ParseError, match="past the end"):
        parse_elf(bytes(elf[:0x400]))
    elf = header()
    struct.pack_into("<Q", elf, 32, 1 << 40)  # phoff far beyond the file
    with pytest.raises(ParseError):
        parse_elf(bytes(elf))


def test_segments_past_the_end_are_clipped_or_ignored():
    elf = header()
    struct.pack_into("<Q", elf, 64 + 32, 1 << 30)  # p_filesz
    info = parse_elf(bytes(elf))
    assert info.segments[0].filesz == len(elf) - info.segments[0].offset and "cut" in info.warnings[0]
    elf = header()
    struct.pack_into("<Q", elf, 64 + 8, 1 << 40)  # p_offset
    info = parse_elf(bytes(elf))
    assert not info.segments and "ignored" in info.warnings[0]
    elf = header(32, True)
    struct.pack_into(">I", elf, 52 + 16, 1 << 30)
    assert parse_elf(bytes(elf)).segments[0].filesz < 1 << 30


def test_section_header_problems_only_drop_sections():
    elf = header()
    shoff = struct.unpack_from("<Q", elf, 40)[0]
    broken = bytearray(elf)
    struct.pack_into("<H", broken, 58, 10)  # shentsize too small
    info = parse_elf(bytes(broken))
    assert info.sections == () and "too small" in info.warnings[0] and info.segments
    broken = bytearray(elf)
    struct.pack_into("<H", broken, 60, 60000)
    assert "past the end" in parse_elf(bytes(broken)).warnings[0]
    broken = bytearray(elf)
    struct.pack_into("<Q", broken, 40, len(elf) + 100)
    assert parse_elf(bytes(broken)).sections == ()
    assert shoff < len(elf)
    named, _ = elf_file([(0x1000, b"abcd", 5, 4)], bits=64, big=False, machine=62,
                        sections=[(".text", 0x1000, 0, 0, 4, 6)])
    broken = bytearray(named)
    struct.pack_into("<H", broken, 62, 99)  # no usable string table: the name is made up
    assert [s.name for s in parse_elf(bytes(broken)).sections] == ["section1"]


def test_many_sections_are_capped_and_names_bounded():
    count = MAX_SECTIONS_USED + 20
    sections = [(f"s{n}", 0x1000 + n, 0, n, 1, 2) for n in range(count)]
    elf, _ = elf_file([(0x1000, bytes(count + 8), 5, count + 8)], bits=64, big=False, machine=62, sections=sections)
    info = parse_elf(elf)
    assert len(info.sections) == MAX_SECTIONS_USED - 1 and "only the first" in info.warnings[0]
    raw = bytearray(elf)
    shoff = struct.unpack_from("<Q", raw, 40)[0]
    struct.pack_into("<I", raw, shoff + 64, 0x7FFFFFF0)  # name offset of section 1 outside the string table
    assert parse_elf(bytes(raw)).sections[0].name == "section1"


def test_extended_section_count():
    sections = [(".text", 0x1000, 0, 0, 4, 6)]
    elf, _ = elf_file([(0x1000, b"abcd", 5, 4)], bits=64, big=False, machine=62, sections=sections)
    raw = bytearray(elf)
    shoff = struct.unpack_from("<Q", raw, 40)[0]
    struct.pack_into("<H", raw, 60, 0)
    struct.pack_into("<Q", raw, shoff + 32, 3)  # the real count in section 0's sh_size
    assert [s.name for s in parse_elf(bytes(raw)).sections] == [".text"]
    elf32, _ = elf_file([(0x1000, b"abcd", 5, 4)], bits=32, big=True, machine=8, sections=sections)
    raw = bytearray(elf32)
    shoff = struct.unpack_from(">I", raw, 32)[0]
    struct.pack_into(">H", raw, 48, 0)
    struct.pack_into(">I", raw, shoff + 20, 3)
    assert [s.name for s in parse_elf(bytes(raw)).sections] == [".text"]
