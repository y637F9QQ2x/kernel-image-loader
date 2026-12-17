"""A bounds-checked reader of the ELF facts a kernel needs: machine, class, byte order, PT_LOADs, ALLOC sections."""

from __future__ import annotations

from types import MappingProxyType
from typing import List, Optional, Tuple

from .errors import LimitError, ParseError
from .model import ArchHint, ElfInfo, ElfSection, ElfSegment
from .reader import ByteReader

__all__ = ["ELF_MAGIC", "MACHINES", "MAX_PHNUM", "MAX_SECTIONS_USED", "PF_R", "PF_W", "PF_X", "SHF_ALLOC",
           "SHF_EXECINSTR", "SHF_WRITE", "arch_hint", "is_elf", "offset_to_va", "parse_elf", "va_to_offset"]

ELF_MAGIC = b"\x7fELF"
PT_LOAD = 1
PF_X, PF_W, PF_R = 1, 2, 4
SHT_NOBITS = 8
SHF_WRITE, SHF_ALLOC, SHF_EXECINSTR = 1, 2, 4
MAX_PHNUM = 4096
MAX_SHNUM = 65535
MAX_SECTIONS_USED = 512
MAX_SECTION_NAME = 256

#: e_machine values and the architecture names the core uses.
MACHINES = MappingProxyType({
    3: "x86", 62: "x86_64", 40: "arm", 183: "aarch64", 8: "mips", 10: "mips", 20: "ppc", 21: "ppc64",
    243: "riscv", 258: "loongarch", 22: "s390", 2: "sparc", 43: "sparc64",
})


def is_elf(data: bytes) -> bool:
    return data[:4] == ELF_MAGIC


def parse_elf(data: bytes) -> ElfInfo:
    """Parse the header, program headers and ALLOC section headers of an ELF32/ELF64 (either byte order).

    Counts are checked against the bytes present; a segment whose file bytes
    run past the end is clipped and reported in ``warnings``; at most
    :data:`MAX_SECTIONS_USED` section headers are read.
    """
    probe = ByteReader(data)
    if probe.bytes_at(0, 4) != ELF_MAGIC:
        raise ParseError("not an ELF file", 0)
    klass = probe.u8(4)
    encoding = probe.u8(5)
    if klass not in (1, 2) or encoding not in (1, 2):
        raise ParseError("unknown ELF class or data encoding", 4)
    bits = 32 if klass == 1 else 64
    reader = ByteReader(data, big_endian=encoding == 2)
    word = 4 if bits == 32 else 8
    machine = reader.u16(18)
    if bits == 32:
        entry, phoff, shoff = reader.u32(24), reader.u32(28), reader.u32(32)
        phentsize, phnum, shentsize, shnum, shstrndx = (reader.u16(42), reader.u16(44), reader.u16(46),
                                                        reader.u16(48), reader.u16(50))
        min_ph, min_sh = 32, 40
    else:
        entry, phoff, shoff = reader.u64(24), reader.u64(32), reader.u64(40)
        phentsize, phnum, shentsize, shnum, shstrndx = (reader.u16(54), reader.u16(56), reader.u16(58),
                                                        reader.u16(60), reader.u16(62))
        min_ph, min_sh = 56, 64
    warnings: List[str] = []
    segments: List[ElfSegment] = []
    if phnum:
        if phentsize < min_ph:
            raise ParseError(f"ELF program header entries of {phentsize} bytes are too small", 42 if bits == 32
                             else 54)
        if phnum > MAX_PHNUM:
            raise LimitError(f"ELF declares {phnum} program headers", 44 if bits == 32 else 56)
        if phoff > reader.size or phnum * phentsize > reader.size - phoff:
            raise ParseError("ELF program headers run past the end of the file", phoff if phoff < reader.size
                             else None)
        for index in range(phnum):
            base = phoff + index * phentsize
            if reader.u32(base) != PT_LOAD:
                continue
            if bits == 32:
                offset, vaddr, filesz, memsz, flags = (reader.u32(base + 4), reader.u32(base + 8),
                                                       reader.u32(base + 16), reader.u32(base + 20),
                                                       reader.u32(base + 24))
            else:
                flags, offset, vaddr, filesz, memsz = (reader.u32(base + 4), reader.u64(base + 8),
                                                       reader.u64(base + 16), reader.u64(base + 32),
                                                       reader.u64(base + 40))
            if offset > reader.size:
                warnings.append(f"PT_LOAD at {vaddr:#x} starts past the end of the file; ignored")
                continue
            if filesz > reader.size - offset:
                warnings.append(f"PT_LOAD at {vaddr:#x} is cut to the {reader.size - offset} bytes present")
                filesz = reader.size - offset
            segments.append(ElfSegment(vaddr, offset, filesz, max(memsz, filesz), flags))
    sections = _sections(reader, bits, shoff, shentsize, shnum, shstrndx, min_sh, warnings)
    return ElfInfo(bits, reader.big_endian, machine, MACHINES.get(machine), entry, tuple(segments), sections,
                   tuple(warnings))


def _sections(reader: ByteReader, bits: int, shoff: int, shentsize: int, shnum: int, shstrndx: int, min_sh: int,
              warnings: List[str]) -> Tuple[ElfSection, ...]:
    if not shoff or shoff >= reader.size:
        return ()
    if shentsize < min_sh:
        warnings.append(f"section header entries of {shentsize} bytes are too small; sections ignored")
        return ()
    if shnum == 0 and reader.contains(shoff, shentsize):  # more than 0xff00 sections: the count is in entry 0
        shnum = reader.u64(shoff + 32) if bits == 64 else reader.u32(shoff + 20)
    if shnum > MAX_SHNUM or shnum * shentsize > reader.size - shoff:
        warnings.append("the section headers run past the end of the file; sections ignored")
        return ()
    if shnum > MAX_SECTIONS_USED:
        warnings.append(f"only the first {MAX_SECTIONS_USED} of {shnum} sections are used")
    raw = []
    for index in range(min(shnum, MAX_SECTIONS_USED)):
        base = shoff + index * shentsize
        if bits == 32:
            fields = (reader.u32(base), reader.u32(base + 4), reader.u32(base + 8), reader.u32(base + 12),
                      reader.u32(base + 16), reader.u32(base + 20))
        else:
            fields = (reader.u32(base), reader.u32(base + 4), reader.u64(base + 8), reader.u64(base + 16),
                      reader.u64(base + 24), reader.u64(base + 32))
        raw.append(fields)
    strtab: Optional[Tuple[int, int]] = None
    if shstrndx < len(raw):
        _name, _type, _flags, _addr, str_offset, str_size = raw[shstrndx]
        if str_offset < reader.size:
            strtab = (str_offset, min(str_size, reader.size - str_offset))
    result = []
    for index, (name_offset, sh_type, flags, addr, offset, size) in enumerate(raw):
        if not flags & SHF_ALLOC or not size or index == 0:
            continue
        name = f"section{index}"
        if strtab is not None and name_offset < strtab[1]:
            try:
                text = reader.cstring(strtab[0] + name_offset, min(MAX_SECTION_NAME, strtab[1] - name_offset))
                if text and all(0x21 <= b < 0x7F for b in text):
                    name = text.decode("ascii")
            except ParseError:
                pass
        result.append(ElfSection(name, addr, offset, size, flags, sh_type))
    return tuple(result)


def va_to_offset(info: ElfInfo, address: int) -> Optional[int]:
    """The file offset that holds the byte at virtual ``address`` (``None`` when no PT_LOAD's file bytes hold it)."""
    for segment in info.segments:
        if segment.vaddr <= address < segment.vaddr + segment.filesz:
            return segment.offset + (address - segment.vaddr)
    return None


def offset_to_va(info: ElfInfo, offset: int) -> Optional[int]:
    """The virtual address a PT_LOAD maps file ``offset`` to (``None`` when none does)."""
    for segment in info.segments:
        if segment.offset <= offset < segment.offset + segment.filesz:
            return segment.vaddr + (offset - segment.offset)
    return None


def arch_hint(info: ElfInfo, source: str) -> ArchHint:
    machine = info.machine_name
    if machine == "x86" and info.bits == 64:
        machine = "x86_64"
    elif machine == "ppc" and info.bits == 64:
        machine = "ppc64"
    return ArchHint(machine, info.bits, info.big_endian, source)
