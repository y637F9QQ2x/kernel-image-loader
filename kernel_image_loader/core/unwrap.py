"""Recognizing kernel image containers and unwrapping the kernel payload.

Header facts come from the public boot protocol documents: the x86 setup
header (``Documentation/arch/x86/boot.rst``), the ARM zImage header
(``Documentation/arch/arm/booting.rst``), the arm64 and RISC-V ``Image``
headers (``Documentation/arch/arm64/booting.rst``,
``Documentation/arch/riscv/boot-image-header.rst``) and the EFI zboot header
(``MZ``, ``zimg``, payload offset and size, compression type) and the U-Boot
legacy image header (``include/image.h``: a 64-byte big-endian header with
the magic 0x27051956, a header CRC, the data size, load address, entry
point, architecture, image type and compression).

:func:`candidates` yields the input itself, then each payload it can unwrap:
the header-declared payload first, then compressed streams found by their
magic bytes, in file order.  Unwrapping is iterative (an explicit stack, at
most :data:`MAX_DEPTH` levels) and bounded (:data:`MAX_DECODES` full
decodes, :data:`MAX_HITS` plausible streams and :data:`MAX_RAW_HITS` magic
hits per codec, a 64 KiB trial decode before each full one that may read at
most :data:`TRIAL_INPUT` bytes, all trials of one buffer reading at most
twice its size plus :data:`TRIAL_INPUT` in all, and :data:`MAX_TOTAL_OUTPUT`
decoded bytes in all).  A cap that leaves streams untried is also added to
the ``limits`` list, so callers can show it as a warning.
"""

from __future__ import annotations

import zlib
from dataclasses import dataclass, field
from typing import Callable, Iterator, List, Mapping, Optional, Set, Tuple

from .decompress import MAGICS, MAX_OUTPUT, Decoded, Decoder, InputMeter, decode_stream, size_trailer, sniff
from .elf import ELF_MAGIC, arch_hint, parse_elf
from .errors import LimitError, ParseError, UnsupportedError
from .model import ArchHint, ElfInfo, KernelPayload, Layer
from .reader import ByteReader, Ticker, find_iter, poll

__all__ = ["MAX_DECODES", "MAX_DEPTH", "MAX_HITS", "MAX_RAW_HITS", "MAX_TOTAL_OUTPUT", "PE_MACHINES", "TRIAL_INPUT",
           "TRIAL_OUTPUT", "UIMAGE_ARCHES", "UIMAGE_HEADER", "UIMAGE_MAGIC", "ImageInfo", "candidates", "identify",
           "merge_hints"]

MAX_DEPTH = 3
MAX_DECODES = 4
#: Streams per codec whose header is plausible (:func:`~.decompress.sniff`) that are tried.
MAX_HITS = 256
#: Magic-byte hits per codec that are looked at (ordinary data holds many ``5d 00 00``).
MAX_RAW_HITS = 1 << 16
TRIAL_OUTPUT = 64 << 10
#: Input one trial decode may read (a real stream gives 64 KiB of output from far less; one bzip2 block is < 3 MB).
TRIAL_INPUT = 4 << 20
#: Bytes all decoded streams of one input may add up to (parents stay in memory while children are searched).
MAX_TOTAL_OUTPUT = 512 << 20
#: The ARM zImage endianness flag at 0x30, as the kernel stores it in its own byte order.
ZIMAGE_ENDIAN_FLAG = 0x04030201

#: PE machine values (EFI zboot and other PE images) and the architecture they name.
PE_MACHINES = (
    (0x014C, ("x86", 32)), (0x8664, ("x86_64", 64)), (0x01C0, ("arm", 32)), (0x01C2, ("arm", 32)),
    (0x01C4, ("arm", 32)), (0xAA64, ("aarch64", 64)), (0x5032, ("riscv", 32)), (0x5064, ("riscv", 64)),
    (0x6232, ("loongarch", 32)), (0x6264, ("loongarch", 64)),
)

#: The U-Boot legacy image (uImage) magic and header size (``struct legacy_img_hdr``, big-endian).
UIMAGE_MAGIC = 0x27051956
UIMAGE_HEADER = 64
#: uImage ``ih_arch`` values (U-Boot ``IH_ARCH_*``) and the architecture they name; PowerPC covers both widths.
UIMAGE_ARCHES = (
    (2, ("arm", 32)), (3, ("x86", 32)), (5, ("mips", 32)), (6, ("mips", 64)), (7, ("ppc", None)),
    (22, ("aarch64", 64)), (24, ("x86_64", 64)), (26, ("riscv", None)),
)
#: uImage ``ih_type`` values whose data is the kernel itself (IH_TYPE_KERNEL, IH_TYPE_KERNEL_NOLOAD).
_UIMAGE_KERNEL_TYPES = (2, 14)
#: uImage ``ih_comp`` values (U-Boot ``IH_COMP_*``).
_UIMAGE_COMP = ((0, "none"), (1, "gzip"), (2, "bzip2"), (3, "lzma"), (4, "lzo"), (5, "lz4"), (6, "zstd"))

#: How much a hint is trusted, by where it came from.
_RANKS = (("ELF payload", 5), ("wrapper ELF", 4), ("bzImage header", 3), ("ARM zImage header", 3),
          ("arm64 Image header", 3), ("RISC-V Image header", 3), ("uImage header", 3), ("EFI zboot PE header", 2),
          ("PE header", 1))

Progress = Optional[Callable[[str], None]]
ShouldCancel = Optional[Callable[[], bool]]


@dataclass(frozen=True, slots=True)
class ImageInfo:
    """What the first bytes of a buffer say: its ``kind``, an architecture hint and a declared payload."""

    kind: str  # uimage, bzimage, arm-zimage, arm64-image, riscv-image, efi-zboot, pe, elf, raw
    arch: ArchHint
    payload_offset: Optional[int] = None
    payload_size: Optional[int] = None
    codec: Optional[str] = None
    notes: Tuple[str, ...] = ()
    #: The declared payload is stored uncompressed: it is cut out and searched instead of the whole buffer.
    uncompressed: bool = False


def _pe_machine(reader: ByteReader) -> Optional[Tuple[str, int]]:
    if not reader.contains(0x3C, 4):
        return None
    header = reader.u32(0x3C)
    if not reader.contains(header, 6) or reader.bytes_at(header, 4) != b"PE\x00\x00":
        return None
    machine = reader.u16(header + 4)
    return next((arch for value, arch in PE_MACHINES if value == machine), None)


def _uimage(data: bytes) -> Optional[ImageInfo]:
    """The U-Boot legacy header at the start of ``data``, when its magic and header CRC match."""
    reader = ByteReader(data, True)
    if reader.size < UIMAGE_HEADER or reader.u32(0) != UIMAGE_MAGIC:
        return None
    header = bytearray(reader.bytes_at(0, UIMAGE_HEADER))
    header[4:8] = bytes(4)
    if zlib.crc32(bytes(header)) != reader.u32(4):
        return None
    length, load, entry = reader.u32(12), reader.u32(16), reader.u32(20)
    arch_code, image_type, comp = reader.u8(29), reader.u8(30), reader.u8(31)
    raw_name = reader.bytes_at(32, 32).split(b"\x00", 1)[0]
    name = raw_name.decode("ascii") if raw_name and all(0x20 <= b < 0x7F for b in raw_name) else "?"
    known = dict(UIMAGE_ARCHES).get(arch_code)
    arch = ArchHint(known[0], known[1], None, "uImage header") if known else ArchHint()
    comp_name = dict(_UIMAGE_COMP).get(comp, f"unknown ({comp})")
    notes = [f"U-Boot uImage {name}: architecture {arch_code}, type {image_type}, {comp_name} data of {length} "
             f"bytes, load address {load:#x}, entry point {entry:#x}"]
    if image_type not in _UIMAGE_KERNEL_TYPES or not length:
        notes.append("the uImage data is not a single kernel: it is searched by its magic bytes")
        return ImageInfo("uimage", arch, notes=tuple(notes))
    codec = sniff(data, UIMAGE_HEADER) if UIMAGE_HEADER < reader.size else None
    if comp and codec is None:
        notes.append(f"the header names {comp_name} data, but the data has no known compression magic: it is "
                     "searched as uncompressed data")
    return ImageInfo("uimage", arch, UIMAGE_HEADER, length, codec, tuple(notes), uncompressed=codec is None)


def identify(data: bytes) -> ImageInfo:
    """Recognize the container format at the start of ``data`` (never raises for short or odd input)."""
    reader = ByteReader(data)
    size = reader.size
    uimage = _uimage(data)
    if uimage is not None:
        return uimage
    if size >= 0x250 and reader.u16(0x1FE) == 0xAA55 and reader.bytes_at(0x202, 4) == b"HdrS":
        version = reader.u16(0x206)
        setup = reader.u8(0x1F1) or 4
        protected = (setup + 1) * 512
        notes = [f"x86 boot protocol {version >> 8}.{version & 0xFF:02d}, {setup} setup sectors"]
        bits64 = version >= 0x20C and bool(reader.u16(0x236) & 1)
        arch = ArchHint("x86_64" if bits64 else "x86", 64 if bits64 else None, False, "bzImage header")
        if version >= 0x208:
            offset = protected + reader.u32(0x248)
            length = reader.u32(0x24C)
            codec = sniff(data, offset) if offset < size else None
            return ImageInfo("bzimage", arch, offset, length, codec, tuple(notes))
        notes.append("boot protocol before 2.08: the payload is found by its magic bytes")
        return ImageInfo("bzimage", arch, None, None, None, tuple(notes))
    if size >= 0x34 and 0x016F2818 in (reader.u32(0x24), ByteReader(data, True).u32(0x24)):
        # BE8 kernels store the magic little-endian (ZIMAGE_MAGIC swaps it) and the endianness flag in their
        # own byte order; a BE32 kernel stores both big-endian.  The flag decides when it is present.
        flag = reader.u32(0x30)
        if flag == ZIMAGE_ENDIAN_FLAG:
            big = False
        elif ByteReader(data, True).u32(0x30) == ZIMAGE_ENDIAN_FLAG:
            big = True
        else:
            big = reader.u32(0x24) != 0x016F2818
        return ImageInfo("arm-zimage", ArchHint("arm", 32, big, "ARM zImage header"),
                         notes=("the compressed kernel is found by its magic bytes",))
    if size >= 0x40 and reader.bytes_at(0x38, 4) == b"ARM\x64":
        flags = reader.u64(0x18)
        text_offset = reader.u64(0x08)
        return ImageInfo("arm64-image", ArchHint("aarch64", 64, bool(flags & 1), "arm64 Image header"),
                         notes=(f"text_offset {text_offset:#x}, image_size {reader.u64(0x10):#x}",))
    if size >= 0x40 and (reader.bytes_at(0x38, 4) == b"RSC\x05" or reader.bytes_at(0x30, 5) == b"RISCV"):
        return ImageInfo("riscv-image", ArchHint("riscv", None, False, "RISC-V Image header"))
    if size >= 0x40 and reader.bytes_at(0, 2) == b"MZ" and reader.bytes_at(4, 4) == b"zimg":
        offset, length = reader.u32(8), reader.u32(12)
        name = bytes(reader.view[0x18:0x38]).split(b"\x00", 1)[0]
        comp = name.decode("ascii", "replace") if name and all(0x21 <= b < 0x7F for b in name) else "?"
        machine = _pe_machine(reader)
        arch = ArchHint(machine[0], machine[1], False, "EFI zboot PE header") if machine else ArchHint()
        codec = sniff(data, offset) if offset < size else None
        return ImageInfo("efi-zboot", arch, offset, length, codec, (f"EFI zboot, {comp} payload",))
    if size >= 4 and reader.bytes_at(0, 4) == ELF_MAGIC:
        return ImageInfo("elf", ArchHint())
    if size >= 0x40 and reader.bytes_at(0, 2) == b"MZ":
        machine = _pe_machine(reader)
        if machine is not None:
            return ImageInfo("pe", ArchHint(machine[0], machine[1], False, "PE header"))
    return ImageInfo("raw", ArchHint())


def _rank(hint: ArchHint) -> int:
    return dict(_RANKS).get(hint.source, 0) if hint.machine or hint.bits or hint.big_endian is not None else -1


def merge_hints(*hints: ArchHint) -> ArchHint:
    """The most trusted hint, its unknown fields filled from the others (in trust order)."""
    ordered = sorted((h for h in hints if _rank(h) >= 0), key=_rank, reverse=True)
    if not ordered:
        return ArchHint()
    best = ordered[0]
    machine, bits, big = best.machine, best.bits, best.big_endian
    for other in ordered[1:]:
        if machine is None:
            machine = other.machine
        if bits is None and (other.machine in (None, machine)):
            bits = other.bits
        if big is None and (other.machine in (None, machine)):
            big = other.big_endian
    return ArchHint(machine, bits, big, best.source)


@dataclass(frozen=True, slots=True)
class _Node:
    data: bytes
    layers: Tuple[Layer, ...]
    depth: int
    inherited: ArchHint
    # Offsets whose result does not depend on where the buffer ends, shared by the two cut-outs of an uncompressed
    # uImage (same start): the second one does not decode them again.
    settled: Optional[Set[int]] = field(default=None, compare=False)


class _Budget:
    __slots__ = ("decodes", "output")

    def __init__(self) -> None:
        self.decodes = 0
        self.output = 0


def _limit(errors: List[str], limits: Optional[List[str]], text: str) -> None:
    """Record a cap that leaves data untried: in ``errors`` (as before) and in ``limits`` (shown as a warning).

    A text already recorded is not repeated (the two cut-outs of an uncompressed uImage share one ``_where``).
    """
    if text not in errors:
        errors.append(text)
    if limits is not None and text not in limits:
        limits.append(text)


def _error(errors: List[str], node: _Node, text: str) -> None:
    """Record a stream problem; the two cut-outs of an uncompressed uImage share one ``_where``, so not twice."""
    if node.settled is None or text not in errors:
        errors.append(text)


def _settles(decoded: Decoded) -> bool:
    """True when a decode's result cannot change with a longer buffer: decoded to its end marker, not cut short."""
    return decoded.complete and not decoded.open_end


def _streams(node: _Node, info: ImageInfo, errors: List[str],
             should_cancel: ShouldCancel, limits: Optional[List[str]] = None) -> List[Tuple[int, str, str, Optional[int]]]:
    """``(offset, codec, how found, declared size)`` of the streams to try, declared payload first."""
    data = node.data
    streams: List[Tuple[int, str, str, Optional[int]]] = []
    seen = set()
    if info.payload_offset is not None:
        offset, length = info.payload_offset, info.payload_size
        if length is None or offset >= len(data) or length > len(data) - offset:
            errors.append(f"{info.kind}: the declared payload ({offset:#x}, {length} bytes) runs past the end of "
                          f"the {len(data)}-byte input")
        else:
            codec = info.codec or sniff(data, offset)
            if codec is None:
                errors.append(f"{info.kind}: the declared payload at {offset:#x} has no known compression magic")
            else:
                streams.append((offset, codec, "declared", length))
                seen.add(offset)
    scanned = []
    ticker = Ticker(should_cancel)
    for codec, magic in MAGICS:
        plausible = 0
        raw = 0
        # One hit more than the caps allow is looked for, so that a cap is reported only when it drops a hit.
        for hit in find_iter(data, magic, limit=MAX_RAW_HITS + 1, should_cancel=should_cancel):
            ticker.tick()
            raw += 1
            if raw > MAX_RAW_HITS:
                _limit(errors, limits, f"{_where(node)}: more than {MAX_RAW_HITS} {codec} magic hits were found; "
                                       f"only the first {MAX_RAW_HITS} are looked at (the next is at {hit:#x})")
                break
            if hit not in seen and sniff(data, hit) == codec:
                if plausible >= MAX_HITS:
                    _limit(errors, limits, f"{_where(node)}: more than {MAX_HITS} plausible {codec} streams were "
                                           f"found; only the first {MAX_HITS} are tried (the next is at {hit:#x})")
                    break
                scanned.append((hit, codec, "magic", None))
                seen.add(hit)
                plausible += 1
    streams.extend(sorted(scanned))
    return streams


def _events(node: _Node, budget: _Budget, decoders: Optional[Mapping[str, Decoder]], max_out: int,
            max_decodes: int, max_depth: int, errors: List[str], should_cancel: ShouldCancel,
            progress: Progress, limits: Optional[List[str]] = None) -> Iterator[Tuple[str, object]]:
    info = identify(node.data)
    if info.uncompressed and node.depth < max_depth:
        # The header is not part of the kernel: search the declared data alone, so offset 0 is the kernel's start.
        offset, length = info.payload_offset or 0, info.payload_size or 0
        if offset + length <= len(node.data):
            hint = merge_hints(info.arch, node.inherited)
            layer = Layer(info.kind, offset, length, "; ".join(info.notes))
            settled: Set[int] = set()
            yield "child", _Node(node.data[offset:offset + length], node.layers + (layer,), node.depth + 1, hint,
                                 settled)
            if offset + length < len(node.data):
                # A header that understates the size must not hide the kernel: the rest of the input is searched
                # too (only when the declared data did not have it, as candidates are lazy).
                rest = len(node.data) - offset
                note = (f"the declared {length} bytes did not hold the kernel: searched from the header to the end "
                        f"of the input ({rest} bytes)")
                layer = Layer(info.kind, offset, rest, "; ".join(info.notes + (note,)))
                yield "child", _Node(node.data[offset:], node.layers + (layer,), node.depth + 1, hint, settled)
            return
        errors.append(f"{info.kind}: the declared uncompressed data ({offset:#x}, {length} bytes) runs past the end "
                      f"of the {len(node.data)}-byte input")
    elf_info: Optional[ElfInfo] = None
    hints = [info.arch, node.inherited]
    warnings: List[str] = []
    if info.kind == "elf":
        try:
            elf_info = parse_elf(node.data)
            hints.append(arch_hint(elf_info, "ELF payload"))
            warnings.extend(elf_info.warnings)
        except ParseError as exc:
            errors.append(f"{_where(node)}: not a usable ELF file: {exc}")
    hint = merge_hints(*hints)
    yield "payload", KernelPayload(node.data, node.layers, hint, elf_info, tuple(warnings) + tuple(info.notes),
                                   info.kind)
    if node.depth >= max_depth:
        return
    child_hint = ArchHint(hint.machine, hint.bits, hint.big_endian, "wrapper ELF") if elf_info is not None else hint
    # Every trial of this buffer draws its input from one allowance: hostile data cannot make hundreds of trials
    # each read the whole buffer (a gzip header whose file name never ends, a chain of empty stored blocks).
    allowance = 2 * len(node.data) + TRIAL_INPUT
    trial_read = 0
    settled = node.settled
    for offset, codec, how, declared in _streams(node, info, errors, should_cancel, limits):
        if settled is not None and offset in settled:
            continue  # decoded already from the declared data, with a result the input's end did not affect
        if budget.decodes >= max_decodes:
            _limit(errors, limits, f"{_where(node)}: more compressed streams than the {max_decodes} that are decoded")
            return
        poll(should_cancel)
        if trial_read >= allowance:
            _limit(errors, limits, _allowance_used(node, allowance))
            return
        where = f"{_where(node)}: {codec} stream at {offset:#x}"
        meter = InputMeter(min(TRIAL_INPUT, allowance - trial_read))
        try:
            decode_stream(codec, node.data, offset, max_out=TRIAL_OUTPUT, external=decoders,
                          should_cancel=should_cancel, meter=meter)
        except LimitError:
            pass  # more than the trial's 64 KiB: a real stream so far
        except UnsupportedError as exc:
            trial_read += meter.used
            _error(errors, node, f"{where}: {exc.message}")
            if settled is not None:
                settled.add(offset)
            continue
        except ParseError as exc:
            trial_read += meter.used
            if trial_read >= allowance:  # this trial may have been cut short by the allowance, not by its data
                _limit(errors, limits, _allowance_used(node, allowance))
                return
            if how == "declared":  # may be the cut-out's end: the wider cut-out tries it again
                _error(errors, node, f"{where}: {exc.message}")
            continue
        trial_read += meter.used
        room = MAX_TOTAL_OUTPUT - budget.output
        if room <= 0:
            _limit(errors, limits, f"{_where(node)}: the streams decoded so far add up to {MAX_TOTAL_OUTPUT} bytes; "
                                   "no more are decoded")
            return
        budget.decodes += 1
        if progress is not None:
            progress(f"Decompressing the {codec} stream at {offset:#x}")
        try:
            decoded = decode_stream(codec, node.data, offset, max_out=min(max_out, room), external=decoders,
                                    should_cancel=should_cancel, progress=progress)
        except LimitError as exc:  # a cap (output, room left, memory, block count) leaves the stream undecoded
            _limit(errors, limits, f"{where}: {exc.message}")
            if settled is not None:
                settled.add(offset)
            continue
        except ParseError as exc:  # may be the cut-out's end: the wider cut-out tries it again
            _error(errors, node, f"{where}: {exc.message}")
            continue
        budget.output += len(decoded.data)
        if settled is not None and _settles(decoded):
            settled.add(offset)
        notes = list(info.notes) if how == "declared" and info.kind == "uimage" else []
        if not decoded.complete:
            notes.append(decoded.note)
        elif decoded.note:
            notes.append(decoded.note)
        if declared is not None and info.kind != "uimage":  # a uImage's ih_size has no appended size in it
            # A bzImage's payload_length and a gzip zboot payload include the 4-byte size the build appends; an
            # EFI zboot header declares the other codecs' payload without it (Makefile.zboot's size length).
            appended = info.kind == "efi-zboot" and codec != "gzip"
            trailer = size_trailer(node.data, offset + declared - (0 if appended else 4))
            if trailer is not None and trailer != len(decoded.data) & 0xFFFFFFFF:
                notes.append(f"the appended size ({trailer}) differs from the {len(decoded.data)} bytes decoded")
        elif size_trailer(node.data, offset + decoded.consumed) == len(decoded.data) & 0xFFFFFFFF:
            notes.append("the appended size matches")
        layer = Layer(codec, offset, decoded.consumed, "; ".join(n for n in notes if n))
        yield "child", _Node(decoded.data, node.layers + (layer,), node.depth + 1, child_hint)


def _where(node: _Node) -> str:
    return " > ".join(f"{layer.kind}@{layer.offset:#x}" for layer in node.layers)


def _allowance_used(node: _Node, allowance: int) -> str:
    return (f"{_where(node)}: the trial decodes read the {allowance} input bytes allowed for this buffer; the "
            "remaining streams are not tried")


def candidates(data: bytes, decoders: Optional[Mapping[str, Decoder]] = None, *, max_out: int = MAX_OUTPUT,
               max_decodes: int = MAX_DECODES, max_depth: int = MAX_DEPTH, errors: Optional[List[str]] = None,
               should_cancel: ShouldCancel = None, progress: Progress = None,
               limits: Optional[List[str]] = None) -> Iterator[KernelPayload]:
    """Yield ``data`` itself, then every payload unwrapped from it, depth first, lazily.

    Problems with a stream (corrupt, unsupported, over the size cap) are
    appended to ``errors`` and the next candidate is tried; a cap that leaves
    streams untried is also appended to ``limits`` when it is given.  The
    uncompressed data of a uImage is yielded in place of the whole input.
    :class:`AnalysisCancelled` propagates.
    """
    if not isinstance(data, bytes):
        data = bytes(data)
    if max_depth < 0 or max_decodes < 0 or max_depth > MAX_DEPTH:
        raise ValueError("max_depth must be 0 to 3 and max_decodes non-negative")
    sink: List[str] = errors if errors is not None else []
    budget = _Budget()
    root = _Node(data, (Layer("input", 0, len(data), identify(data).kind),), 0, ArchHint())
    stack = [_events(root, budget, decoders, max_out, max_decodes, max_depth, sink, should_cancel, progress,
                     limits)]
    while stack:
        try:
            kind, value = next(stack[-1])
        except StopIteration:
            stack.pop()
            continue
        if kind == "payload":
            yield value  # type: ignore[misc]
        else:
            node: _Node = value  # type: ignore[assignment]
            stack.append(_events(node, budget, decoders, max_out, max_decodes, max_depth, sink, should_cancel,
                                 progress, limits))
