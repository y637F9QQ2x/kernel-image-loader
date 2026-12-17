"""Fake Binary Ninja views of the synthetic kernels, as Binary Ninja would open them."""

from __future__ import annotations

from typing import Optional

import binaryninja as bn

from kernel_image_loader.core.elf import parse_elf


def raw_view(data: bytes, filename: str = "/samples/kernel") -> bn.BinaryView:
    return bn.BinaryView(data, view_type="Raw", filename=filename,
                         arch=bn.Architecture("unknown", 8, bn.Endianness.LittleEndian))


def mapped_view(data: bytes, *, platform: Optional[str] = None, start: int = 0, filename: str = "/samples/Image",
                address_size: int = 8, big: bool = False, with_raw: bool = True) -> bn.BinaryView:
    """What Open with Options makes of a raw file: the file mapped at ``start`` (often 0), maybe a platform."""
    raw = raw_view(data, filename) if with_raw else None
    plat = bn.Platform[platform] if platform else None
    arch = plat.arch if plat is not None else bn.Architecture(
        "generic", address_size, bn.Endianness.BigEndian if big else bn.Endianness.LittleEndian)
    return bn.BinaryView(data, start=start, arch=arch, platform=plat, view_type="Mapped", filename=filename,
                         raw=raw, parent_view=raw)


def elf_view(elf: bytes, *, platform: str = "linux-x86_64", filename: str = "/samples/vmlinux") -> bn.BinaryView:
    """An ELF view: every PT_LOAD's file bytes at its virtual address."""
    info = parse_elf(elf)
    raw = raw_view(elf, filename)
    plat = bn.Platform[platform]
    pieces = [(s.vaddr, elf[s.offset:s.offset + s.filesz]) for s in info.segments if s.filesz]
    return bn.BinaryView(b"", arch=plat.arch, platform=plat, view_type="ELF", filename=filename, raw=raw,
                         parent_view=raw, pieces=pieces)


def pe_view(data: bytes, *, filename: str = "/samples/bzImage", start: int = 0x10000000) -> bn.BinaryView:
    """The EFI-stub PE view Binary Ninja makes of a bzImage: a small image, an EFI platform."""
    raw = raw_view(data, filename)
    plat = bn.Platform["efi-x86_64"]
    return bn.BinaryView(data[:0x1000], start=start, arch=plat.arch, platform=plat, view_type="PE",
                         filename=filename, raw=raw, parent_view=raw)
