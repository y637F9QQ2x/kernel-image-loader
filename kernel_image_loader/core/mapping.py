"""Planning how a decoded kernel is mapped and named: platform, load address, regions, symbols, banner, tables."""

from __future__ import annotations

import bisect
import re
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .elf import PF_W, PF_X, SHF_EXECINSTR, SHF_WRITE, offset_to_va, va_to_offset
from .errors import ParseError
from .kallsyms import RELATIVE_MODES, TABLE_SYMBOLS
from .model import (Banner, ElfInfo, Kallsyms, KernelPayload, KsymEntry, LoadPlan, PlannedRegion, PlannedSection,
                    PlannedSymbol, Probe, TableLabel, ViewFacts)
from .reader import ByteReader, Ticker, find_iter, poll

__all__ = ["DEFAULT_BASES", "MAX_FILL", "MAX_REGIONS", "MAX_TOTAL_FILL", "PLATFORMS", "PLATFORM_FACTS",
           "RISCV_HEAD_MAX", "RISCV_PAGE", "THUMB_SAMPLES", "detect_platform", "find_banner", "is_marker",
           "plan_load", "resolved_addresses", "thumb_kernel"]

MAX_REGIONS = 64
MAX_FILL = 256 << 20
MAX_TOTAL_FILL = 512 << 20
MAX_BANNER = 512
#: A RISC-V Image starts at _start (its header); _text follows the head text at the next page boundary
#: (arch/riscv/kernel/vmlinux.lds.S): the page size, and how far after _start _text is looked for.
RISCV_PAGE = 0x1000
RISCV_HEAD_MAX = 64 << 10
#: Function entries sampled to check where _text is in a RISC-V Image, and the zero bytes the head ends with.
HEAD_SAMPLES = 64
HEAD_PADDING = 16
#: Function entries whose first instruction word is looked at to tell an ARM kernel from a Thumb-2 one.
THUMB_SAMPLES = 256
#: Fewer sampled entries than this decide nothing; ARM-looking shares at or above ARM_SHARE mean ARM, at or below
#: THUMB_SHARE mean Thumb-2 (ARM function entries almost always start with an unconditional instruction).
THUMB_MIN_SAMPLES = 8
ARM_SHARE = 0.6
THUMB_SHARE = 0.3

#: (machine, pointer bits, big endian) and the Binary Ninja platform for a Linux kernel of that kind.
PLATFORMS = (
    (("x86", 32, False), "linux-x86"), (("x86_64", 64, False), "linux-x86_64"),
    (("arm", 32, False), "linux-armv7"), (("arm", 32, True), "linux-armv7eb"),
    (("aarch64", 64, False), "linux-aarch64"),
    (("mips", 32, True), "linux-mips"), (("mips", 32, False), "linux-mipsel"), (("mips", 64, True), "linux-mips64"),
    (("ppc", 32, True), "linux-ppc32"), (("ppc", 32, False), "linux-ppc32_le"),
    (("ppc64", 64, True), "linux-ppc64"), (("ppc64", 64, False), "linux-ppc64_le"),
    (("riscv", 32, False), "linux-rv32gc"), (("riscv", 64, False), "linux-rv64gc"),
)
#: What each known platform name implies: (machine, pointer bits, big endian).
PLATFORM_FACTS = tuple((name, facts) for facts, name in PLATFORMS) + (
    ("linux-thumb2", ("arm", 32, False)), ("linux-thumb2eb", ("arm", 32, True)),
    ("linux-mips3", ("mips", 32, True)), ("linux-mipsel3", ("mips", 32, False)),
)
_THUMB = (("linux-armv7", "linux-thumb2"), ("linux-armv7eb", "linux-thumb2eb"))

#: Where each architecture's kernel is usually linked, used only when nothing in the image says (flagged "assumed").
DEFAULT_BASES = (
    (("x86_64", 64), 0xFFFFFFFF81000000), (("x86", 32), 0xC1000000), (("aarch64", 64), 0xFFFF800080000000),
    (("arm", 32), 0xC0008000), (("mips", 32), 0x80100000), (("mips", 64), 0xFFFFFFFF80100000),
    (("ppc", 32), 0xC0000000), (("ppc64", 64), 0xC000000000000000), (("riscv", 32), 0xC0000000),
    (("riscv", 64), 0xFFFFFFFF80000000), (("loongarch", 64), 0x9000000000200000),
)

#: Section-boundary symbols: they never become functions or primary names when a real name shares the address.
BOUNDARY_NAMES = frozenset((
    "_text", "_stext", "_etext", "_sdata", "_edata", "_end", "_sinittext", "_einittext", "_sinitdata",
    "_einitdata", "__bss_start", "__bss_stop", "__init_begin", "__init_end", "__start_rodata", "__end_rodata",
    "__end_rodata_aligned", "__end_rodata_hpage_align", "__per_cpu_start", "__per_cpu_end", "__per_cpu_load",
    "_head", "_start", "__start", "_sbss", "_ebss", "__data_start", "_erodata", "_srodata", "__init_end_aligned",
))
_BOUNDARY_WORDS = ("text", "data", "init", "bss", "rodata", "table", "section", "entry")
_BOUNDARY_SUFFIXES = ("_start", "_end", "_begin", "_stop")
#: Cuts of a raw image (in any address order) and how the region that starts at each is mapped.
_CUTS = (("_etext", "post-text", "rodata"), ("__start_rodata", "rodata", "rodata"), ("__init_begin", "init", "data"),
         ("__init_end", "post-init", "data"), ("_sdata", "data", "data"), ("_edata", "post-data", "data"),
         ("__bss_start", "bss", "data"), ("_end", "", ""))
_CUT_NAMES = frozenset(name for name, _label, _semantics in _CUTS)
#: Names whose first valid address the plan needs (load address, cuts, banner, tables).
_NAMED = _CUT_NAMES | frozenset(TABLE_SYMBOLS) | frozenset(("_text", "_stext", "_head", "_start", "linux_banner"))
_TEXT_TYPES = frozenset("TtW")
_SKIPPED_PREFIXES = ("__pfx_", "__cfi_", "$")
_VERSION = re.compile(rb"Linux version ([\x21-\x7e]{1,64})")

ShouldCancel = Optional[Callable[[], bool]]


def is_marker(name: str) -> bool:
    """Whether ``name`` is a section-boundary or table-boundary label rather than a function or object."""
    if name in BOUNDARY_NAMES or name.startswith(("__start_", "__stop_", "__end_")):
        return True
    return name.startswith("__") and name.endswith(_BOUNDARY_SUFFIXES) and any(w in name for w in _BOUNDARY_WORDS)


def _platform_facts(name: Optional[str]) -> Optional[Tuple[str, int, bool]]:
    return dict(PLATFORM_FACTS).get(name) if name else None


def _normalize(machine: Optional[str], bits: Optional[int]) -> Optional[str]:
    if machine == "x86" and bits == 64:
        return "x86_64"
    if machine == "x86_64" and bits == 32:
        return "x86"
    if machine == "ppc" and bits == 64:
        return "ppc64"
    if machine == "ppc64" and bits == 32:
        return "ppc"
    return machine


def detect_platform(machine: Optional[str], bits: Optional[int], big_endian: Optional[bool]) -> Optional[str]:
    """The Binary Ninja platform for a Linux kernel of this kind (``None`` when Binary Ninja 6.0 has none)."""
    key = (_normalize(machine, bits), bits, big_endian)
    return next((name for facts, name in PLATFORMS if facts == key), None)


def resolved_addresses(kallsyms: Kallsyms, base: Optional[int]) -> List[int]:
    """The symbol addresses; offsets-anchored and place-relative tables are resolved with ``base``."""
    if kallsyms.layout.address_mode in RELATIVE_MODES:
        anchor = base or 0
        top = (1 << (8 * kallsyms.layout.pointer_size)) - 1
        return [(anchor + entry.address) & top for entry in kallsyms.symbols]
    return [entry.address for entry in kallsyms.symbols]


def _table_offsets(kallsyms: Kallsyms) -> Dict[str, int]:
    layout = kallsyms.layout
    offsets = {"kallsyms_num_syms": layout.num_syms, "kallsyms_names": layout.names,
               "kallsyms_markers": layout.markers, "kallsyms_token_table": layout.token_table,
               "kallsyms_token_index": layout.token_index,
               ("kallsyms_addresses" if layout.address_mode == "absolute" else "kallsyms_offsets"): layout.addresses}
    if layout.relative_base_offset is not None:
        offsets["kallsyms_relative_base"] = layout.relative_base_offset
    if layout.seqs is not None:
        offsets["kallsyms_seqs_of_names"] = layout.seqs
    return offsets


def _named(entries: Sequence[KsymEntry], should_cancel: ShouldCancel) -> Dict[str, int]:
    """The table value of the first valid entry of each name the plan needs (one pass)."""
    named: Dict[str, int] = {}
    ticker = Ticker(should_cancel)
    for entry in entries:
        ticker.tick()
        if entry.valid and entry.name in _NAMED and entry.name not in named:
            named[entry.name] = entry.address
    return named


def _first(named: Dict[str, int], names: Sequence[str]) -> Optional[int]:
    return next((named[name] for name in names if name in named), None)


# --------------------------------------------------------------------------- base and regions


def _holding(elf: ElfInfo, address: int) -> Optional[int]:
    """The vaddr of the PT_LOAD whose memory holds ``address``."""
    return next((s.vaddr for s in elf.segments if s.vaddr <= address < s.vaddr + max(s.memsz, 1)), None)


def _elf_base(elf: ElfInfo, text: Optional[int], relative_base: Optional[int]) -> int:
    """The load address of an ELF kernel: the PT_LOAD holding ``_text`` or the relative base, else the lowest
    executable one.  Never the lowest PT_LOAD as such: x86_64 SMP kernels before 6.15 link the per-CPU section at
    address 0, far below the kernel."""
    for address in (text, relative_base):
        vaddr = _holding(elf, address) if address is not None else None
        if vaddr is not None:
            return vaddr
    executable = [s.vaddr for s in elf.segments if s.flags & PF_X and s.memsz]
    return min(executable) if executable else min(s.vaddr for s in elf.segments)


def _riscv_head(data: bytes, named: Dict[str, int], entries: Sequence[KsymEntry], text: int) -> Tuple[int, str]:
    """The payload offset of ``_text`` in a RISC-V Image (payload offset 0 is ``_start``) and how it was found.

    ``text`` is _text's table value; the other values are in the same frame.
    In order: ``_start`` listed by kallsyms (exact); ``linux_banner`` listed
    and the banner found in the image (exact, when it puts _text on a page
    boundary within :data:`RISCV_HEAD_MAX`); else the first page boundary
    that the head's zero padding ends at and where sampled function entries
    land on instructions (``derived``: no RISC-V instruction is a zero
    halfword); else one page (``assumed``).
    """
    start = named.get("_start")
    if start is not None and 0 <= text - start <= RISCV_HEAD_MAX:
        return text - start, "_start"
    banner = named.get("linux_banner")
    found = _banner(data) if banner is not None else None
    if banner is not None and found is not None:
        head = text - (banner - found[0])
        if head % RISCV_PAGE == 0 and RISCV_PAGE <= head <= RISCV_HEAD_MAX:
            return head, "linux_banner"
    step = max(1, len(entries) // (4 * HEAD_SAMPLES))
    sample = [entry.address for entry in entries[::step]
              if entry.valid and entry.type in _TEXT_TYPES and entry.address >= text and not is_marker(entry.name)
              and not entry.name.startswith(_SKIPPED_PREFIXES)][:HEAD_SAMPLES]
    for head in range(RISCV_PAGE, min(RISCV_HEAD_MAX, len(data)) + 1, RISCV_PAGE):
        if data[head - HEAD_PADDING:head].strip(b"\x00"):
            continue  # the head text is padded with zero bytes up to _text's page
        landed = [data[offset:offset + 2] for offset in (address - text + head for address in sample)
                  if offset + 2 <= len(data)]
        if landed and b"\x00\x00" not in landed:
            return head, "derived"
    return RISCV_PAGE, "assumed"


def _base(payload: KernelPayload, kallsyms: Kallsyms, named: Dict[str, int], machine: Optional[str], bits: int,
          warnings: List[str]) -> Tuple[int, str, Optional[int]]:
    """``(VA of payload offset 0 (ELF: of the kernel's text segment), how it was found, anchor of relative tables)``.

    A RISC-V Image starts at ``_start``, a page or more before ``_text``
    (:func:`_riscv_head`); the arm64 and other raw images start at ``_text``.
    """
    layout = kallsyms.layout
    anchored = layout.address_mode in RELATIVE_MODES
    place = layout.address_mode == "place-relative"
    riscv = payload.container == "riscv-image"
    offsets = _table_offsets(kallsyms)
    tables = [(name, named[name]) for name in TABLE_SYMBOLS if name in named and name in offsets]
    default = dict(DEFAULT_BASES).get((_normalize(machine, bits), bits))
    top = (1 << bits) - 1
    elf = payload.elf
    if elf is not None and elf.segments:
        if anchored:
            anchor = None
            for name, value in tables:
                va = offset_to_va(elf, offsets[name])
                if va is not None:
                    anchor = va - value
                    break
            if anchor is None and place:
                va = offset_to_va(elf, layout.addresses)
                if va is not None:
                    anchor = va - layout.addresses  # place-relative values are file offsets in this segment
            if anchor is None:
                text = _first(named, ("_text", "_stext"))
                executable = [s.vaddr for s in elf.segments if s.flags & PF_X]
                if text is not None and executable:
                    anchor = min(executable) - text
            text = _first(named, ("_text", "_stext", "_head"))
            resolved = (text + (anchor or 0)) & top if text is not None else None
            return _elf_base(elf, resolved, None), "elf", anchor
        for name, value in tables:
            if va_to_offset(elf, value) != offsets[name]:
                warnings.append(f"{name} is at {value:#x}, which the ELF program headers do not map to the table "
                                f"found at offset {offsets[name]:#x}")
                break
        return _elf_base(elf, _first(named, ("_text", "_stext", "_head")), layout.relative_base), "elf", None
    if not anchored and tables:
        bases = {value - offsets[name] for name, value in tables}
        base = named["kallsyms_token_table"] - offsets["kallsyms_token_table"] \
            if "kallsyms_token_table" in named else tables[0][1] - offsets[tables[0][0]]
        if len(bases) > 1:
            warnings.append("the kallsyms table symbols do not agree on the load address; kallsyms_token_table's "
                            "is used")
        return base, "table-symbol", None
    if not anchored and riscv:
        text = _first(named, ("_text", "_stext"))
        if text is not None:
            head, how = _riscv_head(payload.data, named, kallsyms.symbols, text)
            if how == "assumed":
                warnings.append(f"where _text is after the RISC-V Image head is not known; {head:#x} bytes after "
                                "the start of the image is assumed")
            return text - head, how, None
        if "_start" in named:
            return named["_start"], "_start", None
    if not anchored:
        text = _first(named, ("_text", "_head", "_stext", "_start"))
        if text is not None:
            return text, "_text", None
    if default is None:
        default = 0
        warnings.append("no load address is known for this architecture; offset 0 is mapped at address 0")
    else:
        warnings.append(f"the load address {default:#x} is assumed (the usual one for {machine}); nothing in the "
                        "image confirms it")
    if anchored:
        text = _first(named, ("_text", "_head", "_stext")) or 0
        if riscv:  # the usual address (KERNEL_LINK_ADDR) is _start's, payload offset 0
            if place:  # the values are payload offsets
                return default, "assumed", default
            head, _how = _riscv_head(payload.data, named, kallsyms.symbols, text)
            return default, "assumed", default + head - text
        if place:  # the values are payload offsets: offset 0 goes where _text's offset puts _text at the default
            return default - text, "assumed", default - text
        return default, "assumed", default - text
    return default, "assumed", None


def _elf_regions(payload: KernelPayload, top: int,
                 warnings: List[str]) -> Tuple[List[PlannedRegion], List[PlannedSection]]:
    """One region per PT_LOAD (clipped to the ``top`` of the address space), and the ALLOC sections inside them.

    Every byte a cap or the address space leaves out is reported in ``warnings``.
    """
    elf = payload.elf
    assert elf is not None
    regions: List[PlannedRegion] = []
    fill_left = MAX_TOTAL_FILL
    if len(elf.segments) > MAX_REGIONS:
        warnings.append(f"at least {len(elf.segments) - MAX_REGIONS} PT_LOAD segments after the first {MAX_REGIONS} "
                        "are not mapped")
    for number, segment in enumerate(elf.segments[:MAX_REGIONS]):
        if not segment.memsz:
            continue
        if segment.vaddr >= top:
            warnings.append(f"PT_LOAD {number} at {segment.vaddr:#x} is outside the {top.bit_length() - 1}-bit "
                            f"address space; its {segment.memsz} bytes are not mapped")
            continue
        room = top - segment.vaddr
        backed = min(segment.filesz, room)
        unbacked = min(segment.memsz - segment.filesz, MAX_FILL, fill_left, room - backed)
        if backed < segment.filesz:
            warnings.append(f"PT_LOAD {number} at {segment.vaddr:#x} runs past the top of the address space; "
                            f"{segment.filesz - backed} file bytes are not mapped")
        if unbacked < segment.memsz - segment.filesz:
            warnings.append(f"PT_LOAD {number} at {segment.vaddr:#x}: {segment.memsz - segment.filesz - unbacked} "
                            f"of its {segment.memsz - segment.filesz} zero-filled (bss) bytes are not mapped (at "
                            f"most {MAX_FILL} per segment and {MAX_TOTAL_FILL} in all are)")
        if not backed + unbacked:
            continue
        fill_left -= unbacked
        executable = bool(segment.flags & PF_X)
        writable = bool(segment.flags & PF_W)
        semantics = "code" if executable else "data" if writable else "rodata"
        regions.append(PlannedRegion(f"load{number}", segment.vaddr, segment.offset, backed, unbacked, True,
                                     writable, executable, semantics))
    sections: List[PlannedSection] = []
    for section in elf.sections:
        if not any(r.start <= section.addr and section.addr + section.size <= r.end for r in regions):
            continue
        semantics = "code" if section.flags & SHF_EXECINSTR else "data" if section.flags & SHF_WRITE else "rodata"
        sections.append(PlannedSection(section.name, section.addr, section.size, semantics))
    return regions, sections


def _raw_regions(size: int, base: int, cuts: Dict[str, int], top: int,
                 warnings: Optional[List[str]] = None) -> Tuple[List[PlannedRegion], List[PlannedSection]]:
    """Regions of a raw image split at the section boundaries it names (clipped to the address space).

    Payload offset 0 goes to ``base``; bytes that would land below address 0
    (a kernel found inside a larger dump) or at or above ``top`` are left out.
    Bytes left out at the top and a bss that is not mapped are reported in ``warnings``.
    """
    if warnings is None:
        warnings = []
    low = max(base, 0)
    payload_end = min(base + size, top)
    if payload_end <= low:
        return [], []
    if base + size > top:
        warnings.append(f"the last {base + size - top} bytes of the image lie at or above the top of the "
                        f"{top.bit_length() - 1}-bit address space and are not mapped")
    end = cuts.get("_end")
    limit = end if end is not None and payload_end < end <= min(payload_end + MAX_FILL, top) else payload_end
    if end is not None and end > payload_end and limit == payload_end:
        warnings.append(f"_end ({end:#x}) is {end - payload_end:#x} bytes past the end of the image, more than "
                        f"{MAX_FILL} bytes or past the top of the address space; the bss up to it is not mapped")
    points = [(low, "text", "code")]
    for name, label, semantics in _CUTS:
        address = cuts.get(name)
        if address is not None and low < address <= limit and name != "_end":
            points.append((address, label, semantics))
    points.sort(key=lambda point: point[0])
    regions: List[PlannedRegion] = []
    for (start, label, semantics), following in zip(points, points[1:] + [(limit, "", "")]):
        stop = following[0]
        if stop <= start or len(regions) >= MAX_REGIONS:
            continue
        backed = max(0, min(stop, payload_end) - start)
        unbacked = stop - start - backed
        code = semantics == "code"
        regions.append(PlannedRegion(label or "image", start, start - base if backed else size, backed, unbacked,
                                     True, not code and label not in ("rodata", "post-text"), code, semantics))
    if len(points) == 1 and regions:  # no section boundaries: one region for everything (and bss up to _end)
        only = regions[0]
        regions = [PlannedRegion("image", only.start, only.offset, only.backed, only.unbacked, True, True, True,
                                 "code")]
    sections = [PlannedSection(r.name, r.start, r.backed + r.unbacked, r.semantics) for r in regions]
    return regions, sections


def _with_text(regions: List[PlannedRegion], text_addresses: Sequence[int]) -> List[PlannedRegion]:
    """Add the executable flag (and code semantics for a single-purpose region) where real text symbols are."""
    marked = []
    ordered = sorted(text_addresses)
    index = 0
    for region in sorted(regions, key=lambda r: r.start):
        while index < len(ordered) and ordered[index] < region.start:
            index += 1
        holds = index < len(ordered) and ordered[index] < region.end
        if holds and not region.x:
            region = PlannedRegion(region.name, region.start, region.offset, region.backed, region.unbacked, region.r,
                                   region.w, True, "code" if region.semantics == "rodata" else region.semantics)
        marked.append(region)
    return marked


class _Coverage:
    """Membership in the union of the planned regions, by binary search (regions may overlap)."""

    __slots__ = ("starts", "ends")

    def __init__(self, regions: Sequence[PlannedRegion]) -> None:
        self.starts: List[int] = []
        self.ends: List[int] = []
        for region in sorted(regions, key=lambda r: r.start):
            if self.starts and region.start <= self.ends[-1]:
                self.ends[-1] = max(self.ends[-1], region.end)
            else:
                self.starts.append(region.start)
                self.ends.append(region.end)

    def __contains__(self, address: int) -> bool:
        index = bisect.bisect_right(self.starts, address) - 1
        return index >= 0 and address < self.ends[index]


# --------------------------------------------------------------------------- Thumb-2


def thumb_kernel(addresses: Sequence[int], data: bytes,
                 to_offset: Callable[[int], Optional[int]]) -> Tuple[Optional[bool], int]:
    """Whether an ARM kernel's functions are Thumb-2, from the first instruction word at ``addresses``.

    ``nm`` (and so kallsyms) clears the Thumb bit of function symbols, so the
    code decides: an ARM function nearly always starts with an unconditional
    instruction (condition field 0b1110 in bits 28 to 31 of the little-endian
    word; ARMv7 big-endian kernels are BE8, whose instructions are
    little-endian too), while the same bits of a Thumb-2 entry belong to the
    second halfword.  Returns ``(True, False or None when undecided, words
    sampled)``.
    """
    step = max(1, len(addresses) // THUMB_SAMPLES)
    arm = sampled = 0
    for address in addresses[::step][:THUMB_SAMPLES]:
        offset = to_offset(address & ~1)
        if offset is None or offset < 0 or offset + 4 > len(data):
            continue
        word = int.from_bytes(data[offset:offset + 4], "little")
        if not word:
            continue
        sampled += 1
        arm += word >> 28 == 0xE
    if sampled < THUMB_MIN_SAMPLES:
        return None, sampled
    share = arm / sampled
    if share >= ARM_SHARE:
        return False, sampled
    if share <= THUMB_SHARE:
        return True, sampled
    return None, sampled


# --------------------------------------------------------------------------- symbols


def _plan_symbols(entries: Sequence[KsymEntry], addresses: Sequence[int], coverage: _Coverage, thumb_ok: bool,
                  thumb_all: bool, ticker: Ticker) -> Tuple[List[PlannedSymbol], Dict[str, int], int]:
    skipped = {"invalid": 0, "pfx": 0, "cfi": 0, "mapping": 0, "absolute": 0, "outside": 0}
    groups: Dict[int, List[Tuple[int, KsymEntry, bool]]] = {}
    for entry, address in zip(entries, addresses):
        ticker.tick()
        if not entry.valid:
            skipped["invalid"] += 1
            continue
        name = entry.name
        if name.startswith("__pfx_"):
            skipped["pfx"] += 1
            continue
        if name.startswith("__cfi_"):
            skipped["cfi"] += 1
            continue
        if name.startswith("$"):
            skipped["mapping"] += 1
            continue
        if entry.type in ("A", "a"):
            skipped["absolute"] += 1
            continue
        thumb = thumb_ok and entry.type in _TEXT_TYPES and (thumb_all or address & 1 == 1)
        where = address & ~1 if thumb else address
        if where not in coverage:
            skipped["outside"] += 1
            continue
        groups.setdefault(where, []).append((entry.index, entry, thumb))
    planned: List[PlannedSymbol] = []
    aliases = 0
    for address in sorted(groups):
        ticker.tick()
        members = groups[address]
        ranked = sorted(members, key=lambda m: (not m[1].type.isupper(), is_marker(m[1].name),
                                                len(m[1].name) - len(m[1].name.lstrip("_")), m[0]))
        primary = ranked[0][1]
        real_text = [m for m in members if m[1].type in _TEXT_TYPES and not is_marker(m[1].name)]
        kind = "function" if real_text else "data"
        thumb = any(m[2] for m in real_text)
        others = tuple(m[1].name for m in ranked[1:])
        aliases += len(others)
        planned.append(PlannedSymbol(address, primary.name, primary.type, kind, others, thumb))
    return planned, skipped, aliases


# --------------------------------------------------------------------------- banner and tables


def _banner(data: bytes, offset: Optional[int] = None, *,
            should_cancel: ShouldCancel = None) -> Optional[Tuple[int, str, str, int]]:
    """``(offset, text, version, size)`` of the banner; ``size`` counts the bytes up to and with the NUL that ends
    it, or is 0 when no NUL ends the printable text within :data:`MAX_BANNER` bytes."""
    reader = ByteReader(data)
    if offset is None:
        offset = next(iter(find_iter(data, b"Linux version ", limit=1, should_cancel=should_cancel)), None)
        if offset is None:
            return None
    if not reader.contains(offset, 14):
        return None
    chunk = bytes(reader.view[offset:offset + MAX_BANNER])
    stop = len(chunk)
    size = 0
    for number, byte in enumerate(chunk):
        if byte == 0 or not (0x20 <= byte < 0x7F or byte in (0x09, 0x0A)):
            stop = number
            size = number + 1 if byte == 0 else 0
            break
    text = chunk[:stop].decode("ascii").rstrip("\n")
    match = _VERSION.match(chunk[:stop])
    if match is None:
        return None
    return offset, text, match.group(1).decode("ascii"), size


def find_banner(data: bytes, offset: Optional[int] = None, *,
                should_cancel: ShouldCancel = None) -> Optional[Tuple[int, str, str]]:
    """``(offset, text, version)`` of the ``Linux version`` banner (at ``offset`` if given, else the first one)."""
    found = _banner(data, offset, should_cancel=should_cancel)
    return found[:3] if found is not None else None


def _tables(kallsyms: Kallsyms, to_va, present: frozenset) -> List[TableLabel]:
    layout = kallsyms.layout
    count = layout.count
    ptr = layout.pointer_size
    specs = [
        ("kallsyms_num_syms", layout.num_syms, "uint", layout.num_syms_width, 0),
        ("kallsyms_names", layout.names, "uint", 1, layout.names_end - layout.names),
        ("kallsyms_markers", layout.markers, "uint", layout.marker_width, layout.marker_count),
        ("kallsyms_token_table", layout.token_table, "uint", 1, layout.token_table_end - layout.token_table),
        ("kallsyms_token_index", layout.token_index, "uint", 2, 256),
    ]
    if layout.address_mode == "absolute":
        specs.append(("kallsyms_addresses", layout.addresses, "uint", ptr, count))
    else:
        specs.append(("kallsyms_offsets", layout.addresses, "sint", 4, count))
    if layout.relative_base_offset is not None:
        specs.append(("kallsyms_relative_base", layout.relative_base_offset, "uint", ptr, 0))
    if layout.seqs is not None:
        specs.append(("kallsyms_seqs_of_names", layout.seqs, "uint", 1, 3 * count))
    labels = []
    for name, offset, element, width, items in specs:
        address = to_va(offset)
        if address is not None:
            labels.append(TableLabel(name, address, offset, element, width, items, name in present))
    return labels


# --------------------------------------------------------------------------- plan


def plan_load(payload: KernelPayload, kallsyms: Kallsyms, *, platform_override: Optional[str] = None,
              view: Optional[ViewFacts] = None, should_cancel: ShouldCancel = None) -> LoadPlan:
    """Decide the platform, the load address, the regions to map and the symbols to create for ``kallsyms``.

    Every address planned (regions, symbols, table labels, the banner and
    the probes) lies in ``[0, 2**bits)``.  ``should_cancel`` is polled
    throughout the per-symbol work.
    """
    if kallsyms.layout.count != len(kallsyms.symbols):
        raise ValueError("the kallsyms layout and symbols disagree")
    layout = kallsyms.layout
    warnings: List[str] = []
    bits = 8 * layout.pointer_size
    big = layout.big_endian
    machine = _normalize(payload.arch.machine, bits)
    detected = detect_platform(machine, bits, big)
    override = (platform_override or "").strip() or None
    if override is not None:
        platform, source = override, "setting"
        facts = _platform_facts(override)
        if facts is not None and (facts[1] != bits or facts[2] != big):
            warnings.append(f"the platform setting {override} does not match the {bits}-bit "
                            f"{'big' if big else 'little'}-endian kernel")
        if facts is not None and machine is None:
            machine = facts[0]
    elif detected is not None:
        platform, source = detected, f"detected ({payload.arch.source})"
    elif view is not None and view.platform and view.address_size == layout.pointer_size and \
            view.big_endian == big:
        platform, source = view.platform, "the view's platform"
        facts = _platform_facts(view.platform)
        if facts is not None and machine is None:
            machine = facts[0]
    else:
        platform, source = None, "none"
        if machine is not None:
            warnings.append(f"Binary Ninja has no platform for a {bits}-bit {'big' if big else 'little'}-endian "
                            f"{machine} Linux kernel; set the platform setting to apply the symbols")
    ticker = Ticker(should_cancel)
    entries = kallsyms.symbols
    named = _named(entries, should_cancel)
    base, base_source, anchor = _base(payload, kallsyms, named, machine, bits, warnings)
    poll(should_cancel)
    addresses = resolved_addresses(kallsyms, anchor)
    top = 1 << bits
    size = len(payload.data)
    elf = payload.elf
    if elf is not None and elf.segments:
        regions, sections = _elf_regions(payload, top, warnings)

        def to_va(offset: int) -> Optional[int]:
            address = offset_to_va(elf, offset)
            return address if address is not None and 0 <= address < top else None

        def to_offset(address: int) -> Optional[int]:
            return va_to_offset(elf, address)
    else:
        cuts: Dict[str, int] = {}
        for name in _CUT_NAMES:
            if name in named:
                cuts[name] = (named[name] + anchor) & (top - 1) if anchor is not None else named[name]
        regions, sections = _raw_regions(size, base, cuts, top, warnings)
        if base < 0 and regions:
            warnings.append(f"the image starts {-base:#x} bytes below address 0 at this load address; those bytes "
                            "are not mapped")

        def to_va(offset: int) -> Optional[int]:
            address = base + offset
            return address if 0 <= offset < size and 0 <= address < top else None

        def to_offset(address: int) -> Optional[int]:
            return address - base if base <= address < base + size and address >= 0 else None
    thumb_platform = dict(_THUMB).get(platform or "")
    text_addresses: List[int] = []
    present = set()
    for entry, address in zip(entries, addresses):
        ticker.tick()
        if not entry.valid:
            continue
        if entry.name in TABLE_SYMBOLS:
            present.add(entry.name)
        if entry.type in _TEXT_TYPES and not is_marker(entry.name) and not entry.name.startswith(_SKIPPED_PREFIXES):
            text_addresses.append(address & ~1 if thumb_platform else address)
    thumb_all = False
    if thumb_platform is not None:
        verdict, sampled = thumb_kernel(text_addresses, payload.data, to_offset)
        thumb_all = verdict is True
        if verdict is None and sampled >= THUMB_MIN_SAMPLES:
            warnings.append(f"the first instructions of {sampled} functions look neither clearly ARM nor Thumb-2; "
                            "functions are created as ARM")
    poll(should_cancel)
    regions = _with_text(regions, text_addresses)
    symbols, skipped, aliases = _plan_symbols(entries, addresses, _Coverage(regions), thumb_platform is not None,
                                              thumb_all, ticker)
    if not any(symbol.thumb for symbol in symbols):
        thumb_platform = None
    tables = _tables(kallsyms, to_va, frozenset(present))
    banner = None
    banner_va = (named["linux_banner"] + anchor) & (top - 1) if "linux_banner" in named and anchor is not None \
        else named.get("linux_banner")
    found = None
    if banner_va is not None and to_offset(banner_va) is not None:
        found = _banner(payload.data, to_offset(banner_va))
    if found is None:
        found = _banner(payload.data, should_cancel=should_cancel)
    if found is not None:
        banner = Banner(found[0], to_va(found[0]), found[1], found[2], found[3])
    probes = []
    for offset in (layout.token_table, layout.names, banner.offset if banner else None):
        address = to_va(offset) if offset is not None else None
        if address is not None and offset + 256 <= size:
            probes.append(Probe(address, offset))
    functions = sum(1 for s in symbols if s.kind == "function")
    counts = (("symbols", len(symbols)), ("functions", functions), ("data", len(symbols) - functions),
              ("aliases", aliases), ("regions", len(regions)), ("kallsyms", layout.count))
    skipped_rows = (("names that are not printable ASCII", skipped["invalid"]),
                    ("__pfx_ function padding labels", skipped["pfx"]), ("__cfi_ stubs", skipped["cfi"]),
                    ("mapping symbols ($a, $d, $t, $x)", skipped["mapping"]),
                    ("absolute symbols (type A)", skipped["absolute"]),
                    ("outside the mapped kernel", skipped["outside"]))
    if not regions:
        raise ParseError("the kernel has no bytes to map")
    return LoadPlan(platform, source, thumb_platform, machine, layout.pointer_size, big, max(base, 0), base_source,
                    tuple(regions), tuple(sections), tuple(symbols), skipped_rows, counts, banner, tuple(tables),
                    tuple(probes), tuple(warnings))
