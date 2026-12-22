"""Synthetic kernel images for the tests, generated in memory (no kernel image is stored in the repository).

* A deterministic symbol set: every type letter, digits and letters, aliases at one
  address, ``__pfx_`` padding labels, ``__cfi_`` stubs, section-boundary markers,
  ``linux_banner``, the kallsyms table symbols, optionally names longer than 127
  bytes and hostile names.
* A simple token compressor of our own (single characters for the characters used,
  frequent pairs in the unused slots), or identity tokens.
* A kallsyms block builder for each layout (absolute, base-relative, base-relative
  with absolute per-CPU values (their symbols typed ``A`` as ``--absolute-percpu``
  makes them), 6.1 big names, 6.2 seqs between the markers and the token table, 6.4
  names first, names first with absolute per-CPU values (x86_64 6.4 to 6.14), offsets
  without a relative base, 7.0 place-relative offsets, the 7.0 absolute 32-bit
  addresses of a kernel that is not relocatable (``abs-offsets``, not in the
  matrix), identity tokens), in 32/64-bit, little/big endian, 4/8-byte markers.
* Function entries hold an ARM (or, for Thumb-2 kernels, a Thumb-2) prologue; like
  ``nm``, the symbol addresses of Thumb functions are even unless ``thumb_bit`` asks
  for the Thumb bit.
* Raw images (arm64 and RISC-V headers, headerless, a RISC-V Image whose head page
  comes before _text), ELF32/64 images, and the
  containers and codecs the plugin unwraps: bzImage, ARM zImage, EFI zboot, an
  ELF-wrapped vmlinuz, gzip, xz, LZMA, bzip2, an LZ4 legacy frame (from a test-only
  greedy encoder written from the LZ4 block format description) and zstd frames of
  raw and RLE blocks (with a test decoder injected as the external ``zstd``).
"""

from __future__ import annotations

import bz2
import functools
import gzip
import lzma
import struct
import zlib
from collections import Counter
from dataclasses import dataclass, field, replace
from typing import Dict, List, Optional, Sequence, Tuple

WORDS = ("alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india", "juliet", "kilo",
         "lima", "mike", "november", "oscar", "papa", "quebec", "romeo", "sierra", "tango", "uniform", "victor",
         "whiskey", "xray", "yankee", "zulu")
BANNER = b"Linux version 6.6.0-synthetic (builder@buildhost) (gcc 13.2.0) #1 SMP PREEMPT 2026\n"
BASE64 = 0xFFFFFFC008000000
BASE32 = 0xC0008000
LAYOUTS = ("absolute", "relative", "percpu", "seqs", "names-first", "nf-percpu", "anchored", "place-relative")
#: Layouts whose kallsyms_offsets hold absolute per-CPU values (negative), and those after the token index.
PERCPU_LAYOUTS = ("percpu", "nf-percpu")
NAMES_FIRST_LAYOUTS = ("names-first", "nf-percpu", "anchored", "place-relative", "abs-offsets")
#: Layouts without kallsyms_relative_base.
NO_BASE_LAYOUTS = ("absolute", "anchored", "place-relative", "abs-offsets")
#: The first instruction of every synthetic function: push {r4, lr} (ARM) or push {r4-r6, lr}; mov r4, r0 (Thumb-2).
ARM_ENTRY = b"\x10\x40\x2d\xe9"
THUMB_ENTRY = b"\x70\xb5\x04\x46"
HOSTILE_VALID = ("hostile`tick", "pipe|name", "star*name*", "<b>html</b>", "brackets[0]", "hash#tag")
HOSTILE_INVALID = (b"bad\nnewline", b"ctl\x01char", b"bidi\xe2\x80\xaeevil")

# Offsets (from _text) of the parts of a synthetic kernel.
HEADER_SIZE = 0x40
FUNC0 = 0x100
FUNC_STEP = 0x20
FUNCTIONS = 600
TEXT_END = 0x5000
RODATA = 0x5000
RODATA_SYMBOLS = 0x5100
BLOCK = 0x5400


@dataclass(frozen=True)
class Spec:
    layout: str = "names-first"
    ptr: int = 8
    big: bool = False
    marker_width: int = 4
    num_syms_width: int = 4
    big_names: bool = False
    identity: bool = False
    table_symbols: bool = True
    header: str = "none"  # arm64, riscv, none
    thumb: bool = False
    thumb_bit: bool = False
    percpu_type: str = "A"
    hostile: bool = False
    drop_digit: str = ""
    prefix: int = 0
    functions: int = FUNCTIONS
    banner: bool = True
    linux_banner: bool = True
    seqs: bool = True
    base: Optional[int] = None
    filler: bool = True

    @property
    def text_base(self) -> int:
        if self.base is not None:
            return self.base
        return BASE64 if self.ptr == 8 else BASE32


@dataclass
class Block:
    data: bytes
    offsets: Dict[str, int]
    order: List[Tuple[str, str, int]]
    relative_base: Optional[int]
    tokens: Tuple[bytes, ...]


@dataclass
class KernelImage:
    data: bytes
    spec: Spec
    base: int
    symbols: List[Tuple[str, str, int]]
    tables: Dict[str, int]
    banner_offset: int
    relative_base: Optional[int]
    edata: int
    end: int
    extra: Dict[str, int] = field(default_factory=dict)

    def address_of(self, name: str) -> int:
        return next(a for n, _t, a in self.symbols if n == name)


# --------------------------------------------------------------------------- symbols


def scrambled(length: int, seed: int = 1) -> str:
    """A deterministic string of letters and digits that the token compressor cannot shorten much."""
    alphabet = "abcdefghijklmnopqrstuvwxyz0123456789_"
    out = []
    state = seed
    for _ in range(length):
        state = (state * 1103515245 + 12345) & 0x7FFFFFFF
        out.append(alphabet[(state >> 16) % len(alphabet)])
    return "".join(out)


def _name(number: int, drop: str) -> str:
    text = f"{WORDS[number % 26]}_{WORDS[(number * 7 + 3) % 26]}_{number}"
    return text.replace(drop, "") if drop else text


def symbol_set(spec: Spec) -> List[Tuple[str, str, object]]:
    """``(name, type, address)`` of the symbols of ``spec``.

    The address is an offset from _text, ``("table", name)``, ``("init", offset)``, ``("data", offset)`` or
    ``("abs", value)``.
    """
    out: List[Tuple[str, str, object]] = []
    drop = spec.drop_digit
    thumb = 1 if spec.thumb and spec.thumb_bit else 0
    text_types = ("T", "t", "T", "W", "t")
    for number in range(spec.functions):
        offset = FUNC0 + number * FUNC_STEP
        name = _name(number, drop)
        out.append((name, text_types[number % len(text_types)], offset + thumb))
        if number % 3 == 0:
            out.append((f"__pfx_{name}", "t", offset - 0x10))
        if number % 61 == 5:
            out.append((f"__cfi_{name}", "t", offset - 0x8))
        if number % 59 == 7:
            out.append((f"__se_sys_{name}", "T", offset + thumb))
            out.append((f"__do_sys_{name}", "t", offset + thumb))
    out += [("_text", "T", 0), ("_stext", "T", 0), ("_head", "T", 0), ("_etext", "T", TEXT_END),
            ("__start_rodata", "R", RODATA), ("__entry_text_start", "T", FUNC0), ("$x", "t", FUNC0 + 8),
            ("$d", "t", FUNC0 + 0x18)]
    out.append(("head_entry", "T", 0))
    if spec.linux_banner:
        out.append(("linux_banner", "R", RODATA))
    bulk = 1 if spec.filler else 0
    for number in range(60 if bulk else 3):
        out.append((f"const_{_name(number + 900, drop)}", "r" if number % 2 else "R", RODATA_SYMBOLS + 8 * number))
    if spec.table_symbols:
        for table in ("kallsyms_num_syms", "kallsyms_names", "kallsyms_markers", "kallsyms_token_table",
                      "kallsyms_token_index"):
            out.append((table, "R", ("table", table)))
        if spec.layout == "absolute":
            out.append(("kallsyms_addresses", "R", ("table", "kallsyms_addresses")))
        else:
            out.append(("kallsyms_offsets", "R", ("table", "kallsyms_offsets")))
        if spec.layout not in NO_BASE_LAYOUTS:
            out.append(("kallsyms_relative_base", "R", ("table", "kallsyms_relative_base")))
        if spec.layout in ("seqs",) + NAMES_FIRST_LAYOUTS and spec.seqs:
            out.append(("kallsyms_seqs_of_names", "R", ("table", "kallsyms_seqs_of_names")))
    out += [("__init_begin", "T", ("init", 0)), ("_sinittext", "T", ("init", 0))]
    for number in range(30 if bulk else 3):
        out.append((f"init_{_name(number + 700, drop)}", "T" if number % 2 else "t",
                    ("init", 0x40 + 0x20 * number + thumb)))
    out += [("__init_end", "D", ("init", 0x1000)), ("_sdata", "D", ("data", 0))]
    for number in range(100 if bulk else 3):
        out.append((f"var_{_name(number + 800, drop)}", "D" if number % 3 else "d", ("data", 0x10 + 8 * number)))
    out += [("weak_object_0", "V", ("data", 0x400)), ("weak_object_1", "v", ("data", 0x408))]
    out += [("_edata", "D", ("data", 0x1000)), ("__bss_start", "B", ("data", 0x1000))]
    for number in range(60 if bulk else 3):
        out.append((f"zero_{_name(number + 1000, drop)}", "b" if number % 2 else "B", ("data", 0x1000 + 8 * number)))
    out += [("_end", "B", ("data", 0x2000)), ("absolute_value", "A", 0x200)]
    if spec.layout in PERCPU_LAYOUTS:
        out += [(f"percpu_{_name(n + 1100, drop)}", spec.percpu_type, ("abs", 0x40 * n)) for n in range(6)]
    if spec.big_names:
        out.append(("long_" + scrambled(400) + "_end", "T",
                    FUNC0 + FUNC_STEP * 3 + 0x10 + thumb))
    if spec.hostile:
        for number, name in enumerate(HOSTILE_VALID):
            out.append((name, "D", ("data", 0x500 + 8 * number)))
        for number, raw in enumerate(HOSTILE_INVALID):
            out.append((raw.decode("latin-1"), "D", ("data", 0x600 + 8 * number)))
        if spec.big_names:
            out.append(("k" * 1024, "D", ("data", 0x700)))
            out.append(("m" * 1100, "D", ("data", 0x708)))
    return out


# --------------------------------------------------------------------------- token compression (test-only)


@functools.lru_cache(maxsize=16)
def _token_table(texts: Tuple[bytes, ...], identity: bool) -> Tuple[Tuple[bytes, ...], Tuple[bytes, ...]]:
    used = sorted({byte for text in texts for byte in text})
    tokens: List[bytes] = [b""] * 256
    for byte in used:
        tokens[byte] = bytes([byte])
    encoded = [list(text) for text in texts]
    if not identity:
        free = [slot for slot in range(256) if slot not in used]
        for slot in free:
            pairs: Counter = Counter()
            for codes in encoded:
                pairs.update(zip(codes, codes[1:]))
            if not pairs:
                break
            (first, second), count = max(pairs.items(), key=lambda item: (item[1], -item[0][0], -item[0][1]))
            if count < 2 or len(tokens[first]) + len(tokens[second]) > 64:
                break
            tokens[slot] = tokens[first] + tokens[second]
            for number, codes in enumerate(encoded):
                merged: List[int] = []
                index = 0
                while index < len(codes):
                    if index + 1 < len(codes) and codes[index] == first and codes[index + 1] == second:
                        merged.append(slot)
                        index += 2
                    else:
                        merged.append(codes[index])
                        index += 1
                encoded[number] = merged
    return tuple(tokens), tuple(bytes(codes) for codes in encoded)


def compress_names(texts: Sequence[bytes], identity: bool) -> Tuple[Tuple[bytes, ...], Tuple[bytes, ...]]:
    """Our own simple token table: single characters for the characters used, frequent pairs in the free slots.

    The table depends only on the set of texts (not their order).  Returns ``(256 tokens, the compressed
    form of each text)``.
    """
    canonical = tuple(sorted(set(texts)))
    tokens, encoded = _token_table(canonical, identity)
    lookup = dict(zip(canonical, encoded))
    return tokens, tuple(lookup[text] for text in texts)


# --------------------------------------------------------------------------- the kallsyms block


def _int(value: int, width: int, big: bool, signed: bool = False) -> bytes:
    return value.to_bytes(width, "big" if big else "little", signed=signed)


def build_block(symbols: Sequence[Tuple[str, str, int]], spec: Spec, *, percpu: frozenset = frozenset(),
                offsets_va: Optional[int] = None) -> Block:
    """The kallsyms tables for ``symbols`` (sorted by address) in the layout of ``spec``.

    ``offsets_va`` is the address of kallsyms_offsets, which place-relative values are relative to (any nearby
    value gives the right sizes).
    """
    order = sorted(symbols, key=lambda s: (s[2], s[0]))
    texts = tuple(t.encode("latin-1") + n.encode("latin-1") for n, t, _a in order)
    tokens, compressed = compress_names(texts, spec.identity)
    count = len(order)
    names = bytearray()
    markers = []
    for number, comp in enumerate(compressed):
        if number % 256 == 0:
            markers.append(len(names))
        if len(comp) >= 0x80:
            if not spec.big_names:
                raise ValueError("a name longer than 127 bytes needs the big-names layout")
            names += bytes([(len(comp) & 0x7F) | 0x80, len(comp) >> 7])
        else:
            names.append(len(comp))
        names += comp
    big, ptr = spec.big, spec.ptr
    token_table = b"".join(token + b"\x00" for token in tokens)
    index = []
    position = 0
    for token in tokens:
        index.append(position)
        position += len(token) + 1
    token_index = b"".join(_int(value, 2, big) for value in index)
    addresses = [a for _n, _t, a in order]
    rb = min(a for (n, _t, a) in order if n not in percpu)
    offsets_bytes = b""
    addresses_bytes = b""
    if spec.layout == "absolute":
        addresses_bytes = b"".join(_int(a, ptr, big) for a in addresses)
    elif spec.layout in PERCPU_LAYOUTS:
        values = [a if n in percpu else rb - 1 - a for (n, _t, a) in order]
        offsets_bytes = b"".join(_int(v, 4, big, signed=True) for v in values)
    elif spec.layout == "anchored":
        offsets_bytes = b"".join(_int(a - rb, 4, big, signed=True) for a in addresses)
    elif spec.layout == "place-relative":  # 7.0: address = &kallsyms_offsets[i] + offsets[i]
        place = rb if offsets_va is None else offsets_va
        offsets_bytes = b"".join(_int(a - (place + 4 * i), 4, big, signed=True) for i, a in enumerate(addresses))
    elif spec.layout == "abs-offsets":  # 7.0, 32-bit and not relocatable: kallsyms_offsets[i] is the address
        offsets_bytes = b"".join(_int(a, 4, big) for a in addresses)
    else:
        offsets_bytes = b"".join(_int(a - rb, 4, big, signed=False) for a in addresses)
    by_name = sorted(range(count), key=lambda i: texts[i][1:])
    seqs = b"".join(i.to_bytes(3, "big") for i in by_name)
    num_width = spec.num_syms_width
    pieces: List[Tuple[str, bytes]] = []
    if spec.layout in ("absolute", "relative", "percpu", "seqs"):
        if spec.layout == "absolute":
            pieces.append(("kallsyms_addresses", addresses_bytes))
        else:
            pieces.append(("kallsyms_offsets", offsets_bytes))
            pieces.append(("kallsyms_relative_base", _int(rb, ptr, big)))
        pieces += [("kallsyms_num_syms", _int(count, num_width, big)), ("kallsyms_names", bytes(names)),
                   ("kallsyms_markers", b"".join(_int(m, spec.marker_width, big) for m in markers))]
        if spec.layout == "seqs":
            pieces.append(("kallsyms_seqs_of_names", seqs))
        pieces += [("kallsyms_token_table", token_table), ("kallsyms_token_index", token_index)]
    else:
        pieces += [("kallsyms_num_syms", _int(count, num_width, big)), ("kallsyms_names", bytes(names)),
                   ("kallsyms_markers", b"".join(_int(m, spec.marker_width, big) for m in markers)),
                   ("kallsyms_token_table", token_table), ("kallsyms_token_index", token_index),
                   ("kallsyms_offsets", offsets_bytes)]
        if spec.layout in ("names-first", "nf-percpu"):
            pieces.append(("kallsyms_relative_base", _int(rb, ptr, big)))
        if spec.seqs:
            pieces.append(("kallsyms_seqs_of_names", seqs))
    data = bytearray()
    offsets: Dict[str, int] = {}
    for name, piece in pieces:
        data += bytes(-len(data) % ptr)
        offsets[name] = len(data)
        data += piece
    data += bytes(-len(data) % ptr)
    return Block(bytes(data), offsets, [(n, t, a) for n, t, a in order],
                 None if spec.layout in NO_BASE_LAYOUTS else rb, tokens)


# --------------------------------------------------------------------------- raw images


def _header(spec: Spec, size: int) -> bytes:
    head = bytearray(HEADER_SIZE)
    if spec.header == "arm64":
        head[0:4] = b"\x4d\x5a\x00\x91" if not spec.big else b"\x91\x00\x5a\x4d"
        struct.pack_into("<QQQ", head, 8, 0, size, 0x0A | (1 if spec.big else 0))
        head[0x38:0x3C] = b"ARM\x64"
    elif spec.header == "riscv":
        struct.pack_into("<QQQ", head, 8, 0x200000, size, 0)
        head[0x30:0x38] = b"RISCV\x00\x00\x00"
        head[0x38:0x3C] = b"RSC\x05"
    else:
        head[:] = bytes(range(0x40, 0x80))
    return bytes(head)


def _resolve(raw: Sequence[Tuple[str, str, object]], base: int, tables: Dict[str, int], init: int,
             data: int) -> List[Tuple[str, str, int]]:
    resolved = []
    for name, symbol_type, where in raw:
        if isinstance(where, tuple):
            kind, value = where
            if kind == "table":
                address = tables.get(value, base)
            elif kind == "init":
                address = base + init + value
            elif kind == "data":
                address = base + data + value
            else:
                address = value
        else:
            address = base + where
        resolved.append((name, symbol_type, address))
    return resolved


@functools.lru_cache(maxsize=256)
def kernel_image(spec: Spec) -> KernelImage:
    """A raw kernel image for ``spec`` whose kallsyms table symbols point at the tables themselves."""
    base = spec.text_base
    raw = symbol_set(spec)
    percpu = frozenset(n for n, _t, w in raw if isinstance(w, tuple) and w[0] == "abs")
    first = build_block(_resolve(raw, base, {}, 0x10000, 0x11000), spec, percpu=percpu)
    block_end = BLOCK + len(first.data)
    init = (block_end + 0xFFF) & ~0xFFF
    data = init + 0x1000
    tables = {name: base + BLOCK + offset for name, offset in first.offsets.items()}
    symbols = _resolve(raw, base, tables, init, data)
    block = build_block(symbols, spec, percpu=percpu, offsets_va=tables.get("kallsyms_offsets"))
    assert block.offsets == first.offsets and len(block.data) == len(first.data)
    edata = data + 0x1000
    image = bytearray(edata)
    image[0:HEADER_SIZE] = _header(spec, edata + 0x1000)
    pattern = bytes(range(0x40, 0x60))
    for offset in range(FUNC0 - 0x40, TEXT_END, len(pattern)):
        image[offset:offset + len(pattern)] = pattern
    entry = THUMB_ENTRY if spec.thumb else ARM_ENTRY
    for number in range(spec.functions):
        image[FUNC0 + number * FUNC_STEP:FUNC0 + number * FUNC_STEP + 4] = entry
    if spec.banner:
        image[RODATA:RODATA + len(BANNER) + 1] = BANNER + b"\x00"
    for number in range(60):
        image[RODATA_SYMBOLS + 8 * number:RODATA_SYMBOLS + 8 * number + 8] = _int(number * 3 + 1, 8, spec.big)
    image[BLOCK:BLOCK + len(block.data)] = block.data
    for offset in range(init, init + 0x400, len(pattern)):
        image[offset:offset + len(pattern)] = pattern
    for number in range(30 if spec.filler else 3):
        image[init + 0x40 + 0x20 * number:init + 0x44 + 0x20 * number] = entry
    for number in range(0x100):
        image[data + 0x10 + 4 * number:data + 0x14 + 4 * number] = _int(number * 0x01010101 & 0xFFFFFFFF, 4,
                                                                         spec.big)
    prefix = bytes((0xA5 + n) & 0xFF for n in range(spec.prefix))
    offsets = {name: spec.prefix + BLOCK + offset for name, offset in block.offsets.items()}
    return KernelImage(prefix + bytes(image), spec, base, symbols, offsets, spec.prefix + RODATA,
                       block.relative_base, base + edata, base + edata + 0x1000,
                       {"init": base + init, "data": base + data, "block": spec.prefix + BLOCK})


def riscv_image(spec: Spec, head: int = 0x1000) -> Tuple[bytes, KernelImage]:
    """A RISC-V Image as the kernel's linker script lays it out: _start (the Image header) at offset 0, the head
    text padded with zero bytes up to _text, ``head`` bytes later.  ``spec.base`` is _text's address."""
    image = kernel_image(spec)
    page = bytearray(head)
    page[0:HEADER_SIZE] = _header(replace(spec, header="riscv"), head + len(image.data))
    page[HEADER_SIZE:0x100] = bytes(range(0x40, 0x80)) * 3  # head code, then zero padding up to _text
    return bytes(page) + image.data, image


# --------------------------------------------------------------------------- ELF


ELF_MACHINES = {"x86": 3, "x86_64": 62, "arm": 40, "aarch64": 183, "mips": 8, "ppc": 20, "ppc64": 21, "riscv": 243,
                "loongarch": 258}


def elf_file(segments: Sequence[Tuple[int, bytes, int, int]], *, bits: int, big: bool, machine: int,
             sections: Sequence[Tuple[str, int, int, int, int, int]] = (), entry: int = 0,
             data_offset: int = 0x1000) -> Tuple[bytes, List[int]]:
    """An ELF file: ``segments`` are ``(vaddr, bytes, p_flags, memsz)`` laid out from ``data_offset``.

    ``sections`` are ``(name, addr, segment index, offset in segment, size, sh_flags)``.  Returns the
    file and each segment's file offset.
    """
    order = ">" if big else "<"
    word = "I" if bits == 32 else "Q"
    ehsize, phentsize, shentsize = (52, 32, 40) if bits == 32 else (64, 56, 64)
    phoff = ehsize
    body = bytearray()
    positions = []
    for _vaddr, data, _flags, _memsz in segments:
        body += bytes(-(data_offset + len(body)) % 0x1000)
        positions.append(data_offset + len(body))
        body += data
    shstr = bytearray(b"\x00")
    name_offsets = []
    for name, *_rest in sections:
        name_offsets.append(len(shstr))
        shstr += name.encode() + b"\x00"
    shstr_name = len(shstr)
    shstr += b".shstrtab\x00"
    shstr_offset = data_offset + len(body)
    body += shstr
    body += bytes(-len(body) % 8)
    shoff = data_offset + len(body)
    shnum = len(sections) + 2
    head = bytearray(data_offset)
    head[0:16] = b"\x7fELF" + bytes([1 if bits == 32 else 2, 2 if big else 1, 1]) + bytes(9)
    struct.pack_into(order + "HHI" + word + word + word + "IHHHHHH", head, 16, 2, machine, 1, entry, phoff, shoff,
                     0, ehsize, phentsize, len(segments), shentsize, shnum, shnum - 1)
    for number, ((vaddr, data, flags, memsz), position) in enumerate(zip(segments, positions)):
        at = phoff + number * phentsize
        if bits == 32:
            struct.pack_into(order + "IIIIIIII", head, at, 1, position, vaddr, vaddr, len(data), memsz, flags, 0x1000)
        else:
            struct.pack_into(order + "IIQQQQQQ", head, at, 1, flags, position, vaddr, vaddr, len(data), memsz,
                             0x1000)
    shdrs = bytearray(shentsize)
    for (name, addr, segment, offset, size, flags), name_offset in zip(sections, name_offsets):
        entry_bytes = bytearray(shentsize)
        sh_type = 8 if flags & 0x80000000 else 1
        flags &= 0x7FFFFFFF
        if bits == 32:
            struct.pack_into(order + "IIIIIIIIII", entry_bytes, 0, name_offset, sh_type, flags, addr,
                             positions[segment] + offset, size, 0, 0, 8, 0)
        else:
            struct.pack_into(order + "IIQQQQIIQQ", entry_bytes, 0, name_offset, sh_type, flags, addr,
                             positions[segment] + offset, size, 0, 0, 8, 0)
        shdrs += entry_bytes
    strtab = bytearray(shentsize)
    if bits == 32:
        struct.pack_into(order + "IIIIIIIIII", strtab, 0, shstr_name, 3, 0, 0, shstr_offset, len(shstr), 0, 0, 1, 0)
    else:
        struct.pack_into(order + "IIQQQQIIQQ", strtab, 0, shstr_name, 3, 0, 0, shstr_offset, len(shstr), 0, 0, 1, 0)
    shdrs += strtab
    return bytes(head) + bytes(body) + bytes(shdrs), positions


@functools.lru_cache(maxsize=64)
def elf_kernel(spec: Spec, machine: str = "x86_64", percpu_segment: bool = False) -> Tuple[bytes, KernelImage]:
    """The kernel of ``spec`` as a vmlinux-style ELF: text+rodata (R X), init+data (RW, bss in memsz)."""
    image = kernel_image(spec)
    base = image.base
    data = image.data[spec.prefix:]
    split = image.extra["init"] - base
    segments = [(base, data[:split], 5, split), (base + split, data[split:], 6, image.end - base - split)]
    if percpu_segment:
        segments.append((0, bytes(range(256)) * 4, 6, 0x1000))
    sections = [(".text", base + FUNC0, 0, FUNC0, TEXT_END - FUNC0, 6), (".rodata", base + RODATA, 0, RODATA,
                                                                           split - RODATA, 2),
                (".init.text", base + split, 1, 0, 0x1000, 7), (".data", image.extra["data"], 1, 0x1000, 0x1000, 3),
                (".bss", image.edata, 1, len(data) - split, 0x1000, 0x80000003), (".comment", 0, 0, 0, 16, 0)]
    elf, positions = elf_file(segments, bits=8 * spec.ptr, big=spec.big, machine=ELF_MACHINES[machine],
                              sections=sections, entry=base)
    shift = positions[0] - spec.prefix
    moved = KernelImage(elf, spec, base, image.symbols, {n: o + shift for n, o in image.tables.items()},
                        image.banner_offset + shift, image.relative_base, image.edata, image.end, dict(image.extra))
    return elf, moved


# --------------------------------------------------------------------------- codecs


def lz4_block_compress(data: bytes) -> bytes:
    """A greedy LZ4 block encoder (test-only), written from the LZ4 block format description."""
    out = bytearray()
    size = len(data)
    anchor = 0
    position = 0
    table: Dict[bytes, int] = {}
    limit = size - 12

    def length_bytes(value: int) -> bytes:
        extra = bytearray()
        while value >= 255:
            extra.append(255)
            value -= 255
        extra.append(value)
        return bytes(extra)

    def emit(literals: bytes, offset: int, match: int) -> None:
        lit = len(literals)
        token = (min(lit, 15) << 4) | (min(match - 4, 15) if match else 0)
        out.append(token)
        if lit >= 15:
            out.extend(length_bytes(lit - 15))
        out.extend(literals)
        if match:
            out.extend(offset.to_bytes(2, "little"))
            if match - 4 >= 15:
                out.extend(length_bytes(match - 4 - 15))

    while position < limit:
        key = data[position:position + 4]
        candidate = table.get(key)
        table[key] = position
        if candidate is not None and position - candidate <= 0xFFFF:
            length = 4
            while position + length < size - 5 and data[candidate + length] == data[position + length]:
                length += 1
            emit(data[anchor:position], position - candidate, length)
            position += length
            anchor = position
        else:
            position += 1
    emit(data[anchor:], 0, 0)
    return bytes(out)


def lz4_legacy(data: bytes, *, block: int = 8 << 20, trailer: bool = True) -> bytes:
    out = bytearray(b"\x02\x21\x4c\x18")
    for start in range(0, len(data), block):
        compressed = lz4_block_compress(data[start:start + block])
        out += len(compressed).to_bytes(4, "little") + compressed
    if trailer:
        out += (len(data) & 0xFFFFFFFF).to_bytes(4, "little")
    return bytes(out)


def zstd_frame(data: bytes, *, fcs: int = 4, checksum: bool = False, single: bool = True, window_byte: int = 0x58,
               dict_id: int = 0, block: int = 128 << 10) -> bytes:
    """A zstd frame (RFC 8878) of Raw and RLE blocks only."""
    flag = {0: 0, 1: 0, 2: 1, 4: 2, 8: 3}[fcs]
    dict_flag = {0: 0, 1: 1, 2: 2, 4: 3}[dict_id]
    descriptor = (flag << 6) | (0x20 if single else 0) | (0x04 if checksum else 0) | dict_flag
    out = bytearray(b"\x28\xb5\x2f\xfd") + bytes([descriptor])
    if not single:
        out.append(window_byte)
    if dict_id:
        out += (0x12345678 & ((1 << (8 * dict_id)) - 1)).to_bytes(dict_id, "little")
    if fcs == 2:
        out += (len(data) - 256).to_bytes(2, "little")
    elif fcs:
        out += len(data).to_bytes(fcs, "little")
    chunks = [data[i:i + block] for i in range(0, len(data), block)] or [b""]
    for number, chunk in enumerate(chunks):
        last = 1 if number == len(chunks) - 1 else 0
        if chunk and chunk == bytes([chunk[0]]) * len(chunk):
            out += ((len(chunk) << 3) | (1 << 1) | last).to_bytes(3, "little") + chunk[:1]
        else:
            out += ((len(chunk) << 3) | last).to_bytes(3, "little") + chunk
    if checksum:
        out += b"\x00\x00\x00\x00"
    return bytes(out)


def zstd_decode(frame: bytes) -> Optional[bytes]:
    """Test decoder for :func:`zstd_frame` output (Raw and RLE blocks); ``None`` for anything else."""
    if frame[:4] != b"\x28\xb5\x2f\xfd":
        return None
    descriptor = frame[4]
    single = bool(descriptor & 0x20)
    position = 5 + (0 if single else 1) + (0, 1, 2, 4)[descriptor & 3]
    position += (1 if single else 0, 2, 4, 8)[descriptor >> 6]
    out = bytearray()
    while position + 3 <= len(frame):
        header = int.from_bytes(frame[position:position + 3], "little")
        position += 3
        kind, size = (header >> 1) & 3, header >> 3
        if kind == 0:
            out += frame[position:position + size]
            position += size
        elif kind == 1:
            out += frame[position:position + 1] * size
            position += 1
        else:
            return None
        if header & 1:
            return bytes(out)
    return None


def compress(codec: str, data: bytes) -> bytes:
    if codec == "gzip":
        return gzip.compress(data, 6, mtime=0)
    if codec == "xz":
        return lzma.compress(data, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32)
    if codec == "lzma":
        return lzma.compress(data, format=lzma.FORMAT_ALONE)
    if codec == "bzip2":
        return bz2.compress(data, 9)
    if codec == "lz4":
        return lz4_legacy(data)
    if codec == "zstd":
        # Raw blocks keep the bytes as they are: small blocks interleave headers, as compression would
        # scramble them, so the kernel is not found in the input itself.
        return zstd_frame(data, block=1000)
    raise ValueError(codec)


def xz_unknown_filter(data: bytes) -> bytes:
    """An xz stream whose first filter ID is replaced by 0x0F, which liblzma does not know (block header CRC fixed)."""
    stream = bytearray(lzma.compress(data, format=lzma.FORMAT_XZ, check=lzma.CHECK_CRC32,
                                     filters=[{"id": lzma.FILTER_X86}, {"id": lzma.FILTER_LZMA2}]))
    return _swap_first_filter(stream, 0x04, 0x0F)


def _swap_first_filter(stream: bytearray, old: int, new: int) -> bytes:
    size = (stream[12] + 1) * 4
    position = 14 + (1 if stream[13] & 0x40 else 0) + (1 if stream[13] & 0x80 else 0)
    if size < 8 or len(stream) < 12 + size or stream[position] != old:
        return bytes(stream)
    stream[position] = new
    stream[12 + size - 4:12 + size] = zlib.crc32(bytes(stream[12:12 + size - 4])).to_bytes(4, "little")
    return bytes(stream)


def xz_decode(stream: bytes) -> Optional[bytes]:
    """Test stand-in for Binary Ninja's XZ transform: liblzma, which here also knows filter 0x0F (as x86 BCJ)."""
    known = _swap_first_filter(bytearray(stream), 0x0F, 0x04) if len(stream) > 16 else stream
    try:
        return lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=1 << 28).decompress(known)
    except lzma.LZMAError:
        return None


DECODERS = {"zstd": lambda frame, max_out: zstd_decode(frame) or b"",
            "xz": lambda stream, max_out: xz_decode(stream) or b""}


def size_append(data: bytes, size: int) -> bytes:
    return data + (size & 0xFFFFFFFF).to_bytes(4, "little")


# --------------------------------------------------------------------------- containers


def bzimage(payload: bytes, *, version: int = 0x20F, setup_sects: int = 4, bits64: bool = True,
            stub: int = 0x300, tail: int = 0x40, declared_length: Optional[int] = None) -> bytes:
    setup = (setup_sects or 4) + 1
    head = bytearray(setup * 512)
    head[0:2] = b"MZ"
    head[0x1F1] = setup_sects
    head[0x1FE:0x200] = b"\x55\xaa"
    head[0x202:0x206] = b"HdrS"
    struct.pack_into("<H", head, 0x206, version)
    struct.pack_into("<H", head, 0x236, 1 if bits64 else 0)
    struct.pack_into("<II", head, 0x248, stub, len(payload) if declared_length is None else declared_length)
    protected = bytes((n * 13 + 7) & 0x7F for n in range(stub))
    return bytes(head) + protected + payload + bytes(tail)


def arm_zimage(payload: bytes, *, big: bool = False, stub: int = 0x800, be32: bool = False) -> bytes:
    """An ARM zImage: big-endian means BE8 (the magic little-endian, the endianness flag big-endian) unless
    ``be32``, an older layout with the magic big-endian and no flag."""
    head = bytearray(stub)
    order = ">" if big else "<"
    struct.pack_into((order if be32 else "<") + "III", head, 0x24, 0x016F2818, 0, stub + len(payload))
    if not be32:
        struct.pack_into(order + "I", head, 0x30, 0x04030201)
    for offset in range(0x40, stub, 4):
        head[offset:offset + 4] = b"\xe1\xa0\x00\x00"
    return bytes(head) + payload


def efi_zboot(payload: bytes, *, comp: bytes = b"gzip", machine: int = 0xAA64,
              appended_size: Optional[int] = None) -> bytes:
    """An EFI zboot image; ``appended_size`` adds the 4-byte size after a payload whose declared size excludes it
    (how Makefile.zboot packs every codec but gzip)."""
    head = bytearray(0x200)
    head[0:2] = b"MZ"
    head[4:8] = b"zimg"
    struct.pack_into("<II", head, 8, 0x200, len(payload))
    if appended_size is not None:
        payload = size_append(payload, appended_size)
    head[0x18:0x18 + len(comp)] = comp
    struct.pack_into("<I", head, 0x3C, 0x80)
    head[0x80:0x84] = b"PE\x00\x00"
    struct.pack_into("<H", head, 0x84, machine)
    return bytes(head) + payload


def elf_vmlinuz(payload: bytes, *, machine: str = "mips", big: bool = True, bits: int = 32) -> bytes:
    stub = bytes((n * 5 + 1) & 0x7F for n in range(0x400))
    elf, _positions = elf_file([(0x80400000, stub + payload, 5, len(stub) + len(payload))], bits=bits, big=big,
                               machine=ELF_MACHINES[machine])
    return elf


def variants(**overrides) -> Spec:
    return replace(Spec(), **overrides)


def uimage(payload: bytes, *, arch: int = 5, comp: int = 1, image_type: int = 2, load: int = 0x80060000,
           entry: int = 0x80060000, name: bytes = b"MIPS OpenWrt Linux-6.6.0", size: Optional[int] = None,
           good_crc: bool = True) -> bytes:
    """A U-Boot legacy image: the 64-byte big-endian header (U-Boot ``include/image.h``) and ``payload``."""
    head = bytearray(64)
    struct.pack_into(">IIIIIII", head, 0, 0x27051956, 0, 0x5F000000, len(payload) if size is None else size, load,
                     entry, zlib.crc32(payload))
    head[28:32] = bytes((5, arch, image_type, comp))
    head[32:32 + len(name)] = name[:32]
    struct.pack_into(">I", head, 4, zlib.crc32(bytes(head)) ^ (0 if good_crc else 1))
    return bytes(head) + payload
