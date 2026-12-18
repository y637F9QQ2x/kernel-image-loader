"""Immutable records passed between the core modules and to the adapter."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

__all__ = ["Analysis", "ArchHint", "Banner", "ElfInfo", "ElfSection", "ElfSegment", "Kallsyms", "KallsymsLayout",
           "KernelPayload", "KsymEntry", "Layer", "LoadPlan", "PlannedRegion", "PlannedSection", "PlannedSymbol",
           "Probe", "TableLabel", "ViewFacts"]


@dataclass(frozen=True, slots=True)
class Layer:
    """One unwrapping step: ``kind`` (a container or codec) found at ``offset`` spanning ``size`` input bytes."""

    kind: str
    offset: int
    size: int
    note: str = ""


@dataclass(frozen=True, slots=True)
class ArchHint:
    """What a header says about the kernel's architecture (any field may be unknown)."""

    machine: Optional[str] = None
    bits: Optional[int] = None
    big_endian: Optional[bool] = None
    source: str = "none"


@dataclass(frozen=True, slots=True)
class ElfSegment:
    vaddr: int
    offset: int
    filesz: int
    memsz: int
    flags: int


@dataclass(frozen=True, slots=True)
class ElfSection:
    name: str
    addr: int
    offset: int
    size: int
    flags: int
    type: int


@dataclass(frozen=True, slots=True)
class ElfInfo:
    bits: int
    big_endian: bool
    machine: int
    machine_name: Optional[str]
    entry: int
    segments: Tuple[ElfSegment, ...]
    sections: Tuple[ElfSection, ...]
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class KernelPayload:
    """A candidate kernel: the bytes, how they were unwrapped, the best architecture hint and ELF facts.

    ``container`` is what the bytes themselves start with (``identify``'s kind: ``riscv-image``, ``elf``,
    ``raw``, ...), or empty when unknown.
    """

    data: bytes
    layers: Tuple[Layer, ...]
    arch: ArchHint
    elf: Optional[ElfInfo] = None
    warnings: Tuple[str, ...] = ()
    container: str = ""

    @property
    def description(self) -> str:
        return " > ".join(f"{layer.kind}@{layer.offset:#x}" for layer in self.layers) or "input"


@dataclass(frozen=True, slots=True)
class KsymEntry:
    """One kallsyms entry in table order; ``valid`` is False for a name that is not printable ASCII."""

    index: int
    name: str
    type: str
    address: int
    valid: bool = True


@dataclass(frozen=True, slots=True)
class KallsymsLayout:
    """Where the kallsyms tables are (payload offsets) and how they are encoded."""

    big_endian: bool
    count: int
    token_table: int
    token_table_end: int
    token_index: int
    num_syms: int
    num_syms_width: int
    names: int
    names_end: int
    markers: int
    marker_width: int
    marker_count: int
    pointer_size: int
    address_mode: str  # absolute, relative, relative-percpu, offsets-anchored, place-relative, offsets-absolute
    addresses: int  # kallsyms_addresses or kallsyms_offsets
    relative_base_offset: Optional[int]
    relative_base: Optional[int]
    order: str  # addresses-first (before 6.4) or names-first (6.4 and later)
    big_names: bool
    seqs: Optional[int]
    identity_tokens: bool

    def describe(self) -> str:
        endian = "big-endian" if self.big_endian else "little-endian"
        parts = [f"{self.count} symbols", f"{8 * self.pointer_size}-bit {endian}", self.order,
                 f"{self.address_mode} addresses", f"{self.marker_width}-byte markers"]
        if self.relative_base is not None:
            parts.append(f"relative base {self.relative_base:#x}")
        if self.big_names:
            parts.append("2-byte name lengths")
        if self.seqs is not None:
            parts.append("kallsyms_seqs_of_names")
        if self.identity_tokens:
            parts.append("identity token table")
        return ", ".join(parts)


@dataclass(frozen=True, slots=True)
class Kallsyms:
    layout: KallsymsLayout
    symbols: Tuple[KsymEntry, ...]
    out_of_order: int = 0
    invalid_names: int = 0
    warnings: Tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class PlannedRegion:
    """A memory region to map: ``backed`` bytes of the payload at ``offset`` followed by ``unbacked`` zero bytes."""

    name: str
    start: int
    offset: int
    backed: int
    unbacked: int
    r: bool
    w: bool
    x: bool
    semantics: str  # code, rodata, data

    @property
    def end(self) -> int:
        return self.start + self.backed + self.unbacked


@dataclass(frozen=True, slots=True)
class PlannedSection:
    name: str
    start: int
    length: int
    semantics: str


@dataclass(frozen=True, slots=True)
class PlannedSymbol:
    address: int
    name: str
    type: str
    kind: str  # function or data
    aliases: Tuple[str, ...] = ()
    thumb: bool = False


@dataclass(frozen=True, slots=True)
class Banner:
    """The ``Linux version`` banner: ``text`` without its trailing newline; ``size`` is the bytes of the C string
    (text, newline and the terminating NUL), or 0 when no NUL ended it within reach."""

    offset: int
    address: Optional[int]
    text: str
    version: str
    size: int = 0


@dataclass(frozen=True, slots=True)
class TableLabel:
    """A kallsyms table to type: ``element`` is u8, u16, u32, s32, u64 or ptr; ``count`` 0 means a scalar."""

    name: str
    address: int
    offset: int
    element: str
    width: int
    count: int
    has_symbol: bool


@dataclass(frozen=True, slots=True)
class Probe:
    """A virtual address and the payload offset whose bytes it must show when the kernel is already mapped."""

    address: int
    offset: int


@dataclass(frozen=True, slots=True)
class ViewFacts:
    """What the core needs to know about the open view (optional)."""

    platform: Optional[str] = None
    address_size: Optional[int] = None
    big_endian: Optional[bool] = None


@dataclass(frozen=True, slots=True)
class LoadPlan:
    platform: Optional[str]
    platform_source: str
    thumb_platform: Optional[str]
    machine: Optional[str]
    pointer_size: int
    big_endian: bool
    image_base: int  # where the kernel is loaded: its text PT_LOAD, or payload offset 0 of a raw image
    base_source: str  # elf, table-symbol, _text, _start, linux_banner, derived, assumed
    regions: Tuple[PlannedRegion, ...]
    sections: Tuple[PlannedSection, ...]
    symbols: Tuple[PlannedSymbol, ...]
    skipped: Tuple[Tuple[str, int], ...]
    counts: Tuple[Tuple[str, int], ...]
    banner: Optional[Banner]
    table_labels: Tuple[TableLabel, ...]
    probes: Tuple[Probe, ...]
    warnings: Tuple[str, ...] = ()

    def count(self, name: str) -> int:
        return dict(self.counts).get(name, 0)

    def anchor_address(self) -> int:
        """Where the kernel's summary comment goes: the load address when a planned region holds it."""
        if any(region.start <= self.image_base < region.end for region in self.regions):
            return self.image_base
        return self.regions[0].start if self.regions else self.image_base

    def skipped_count(self, name: str) -> int:
        return dict(self.skipped).get(name, 0)


@dataclass(frozen=True, slots=True)
class Analysis:
    source_size: int
    sha256: str
    payload: Optional[KernelPayload]
    kallsyms: Optional[Kallsyms]
    plan: Optional[LoadPlan]
    candidates: Tuple[str, ...] = ()
    warnings: Tuple[str, ...] = ()
    errors: Tuple[str, ...] = ()

    @property
    def found(self) -> bool:
        return self.kallsyms is not None and self.plan is not None
