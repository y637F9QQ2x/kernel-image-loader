"""Finding and decoding the kallsyms tables of a kernel image without ``/proc/kallsyms``.

The tables a kernel build emits (``kallsyms_num_syms``, ``kallsyms_names``,
``kallsyms_markers``, ``kallsyms_token_table``, ``kallsyms_token_index``,
``kallsyms_addresses`` or ``kallsyms_offsets`` with ``kallsyms_relative_base``,
and ``kallsyms_seqs_of_names`` since 6.2) are located from the inside out,
assuming only adjacencies seen in every version:

1. The token table holds 256 NUL-terminated strings; the digits ``0`` to ``9``
   (or the letters ``a`` to ``z``) are single-character tokens in a row.  Each
   such anchor is extended to all 256 tokens and accepted only if the exact
   256-entry ``kallsyms_token_index`` follows it (which also fixes the byte
   order and the length of token 0).
2. The markers (one offset per 256 names, the first one 0) end just before the
   token table (or, in 6.2 and 6.3, before ``kallsyms_seqs_of_names``).
3. The names end just before the markers; the last group's markers bound
   where they start, and ``kallsyms_num_syms`` sits right in front of them.
   Every marker must match the walked names.
4. The address table is either after the token index (6.4 and later) or
   before ``kallsyms_num_syms``; its encoding (absolute, base-relative,
   base-relative with absolute per-CPU values, or, from 7.0, offsets relative
   to their own place in ``kallsyms_offsets`` with no relative base, or the
   absolute 32-bit addresses of a 32-bit kernel that is not relocatable) is
   chosen by which reading is sorted, cross-checked with the tables' own
   symbols when the kernel lists them.  From 7.0 every table is only 4-byte
   aligned, so there the pointer size comes from the hints, not from the
   alignment.

All searches and decodes of one call share a :class:`~.reader.WorkBudget`
(window scans, marker chains and name decoding are charged by the work they
do), so input crafted to make them slow ends with :class:`~.errors.LimitError`.
"""

from __future__ import annotations

import struct
from dataclasses import dataclass
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple

from .errors import LimitError, ParseError
from .model import Kallsyms, KallsymsLayout, KsymEntry
from .reader import DEFAULT_WINDOW, ByteReader, Ticker, WorkBudget, find_iter, int_array, poll

__all__ = ["ADDRESS_MODES", "DIGIT_ANCHOR", "LETTER_ANCHOR", "MAX_SYMBOLS", "MAX_TABLES", "MAX_WORK",
           "PLACE_RELATIVE_64", "RELATIVE_MODES", "TABLE_SYMBOLS", "TokenTable", "decode_names", "find_kallsyms",
           "find_token_tables", "token_table_at"]

MAX_SYMBOLS = 1 << 22
MAX_TOKEN = 255
MAX_NAME = 1024
MAX_NAME_BYTES = 64 << 20
MAX_ANCHOR_HITS = 4096
#: Bytes after the token table searched for the token index.
INDEX_WINDOW = 4096
#: Smallest and largest difference of two consecutive markers (256 names of 2 to about 1100 bytes).
MIN_GROUP = 256 * 2
MAX_GROUP = 256 * 1100
#: Most bytes one 256-name group can take (2 length bytes and up to 513 token bytes per name).
GROUP_SPAN = 256 * 515
#: How far before the token table the 6.2/6.3 markers can start (3-byte seqs of 2**22 names, plus slack).
SEQS_WINDOW = 3 * MAX_SYMBOLS + (1 << 17)
#: Out-of-order addresses tolerated (as a fraction of the symbols: 1/1000), with a warning.
DISORDER_DIVISOR = 1000
#: Most kallsyms_num_syms candidates checked for one set of markers, and most 6.2/6.3 marker candidates.
MAX_COUNT_CANDIDATES = 4096
MAX_SEQS_CANDIDATES = 256
#: Most zero runs looked at for the first 6.2/6.3 marker, per table and marker width (nearest the table first;
#: in a real kernel only a few lie between that marker and the token table).
MAX_SEQS_RUNS = 4096
#: Most confirmed token tables decoded per buffer (a kernel has one, an image with an embedded kernel two).
MAX_TABLES = 64
#: Work units (about a microsecond each) one find_kallsyms call may spend on its searches.
MAX_WORK = 4_000_000
#: Words of a kallsyms_num_syms search window scanned per work unit (the scan runs at C level).
WORDS_PER_UNIT = 64
#: 6.2/6.3 marker chains at least this long are read once per search and remembered for the other token tables.
CACHED_CHAIN = 64
#: How the address table is encoded.  The relative modes give offsets that need an anchor to become addresses:
#: offsets-anchored values are relative to an unknown base, place-relative values (7.0 and later, recovered as
#: ``offset of kallsyms_offsets + 4 * index + value``) are payload offsets.  offsets-absolute is the 7.0 form of a
#: 32-bit kernel that is not relocatable: kallsyms_offsets holds the absolute 32-bit addresses.
ADDRESS_MODES = ("absolute", "relative", "relative-percpu", "offsets-anchored", "place-relative", "offsets-absolute")
RELATIVE_MODES = ("offsets-anchored", "place-relative")
#: Machines whose kernels with place-relative tables are, without other evidence, taken to be 64-bit (place-relative
#: tables are emitted for every 64-bit kernel and for relocatable 32-bit ones, which are rare on these).
PLACE_RELATIVE_64 = ("riscv", "aarch64", "x86_64", "ppc64")

DIGIT_ANCHOR = b"0\x001\x002\x003\x004\x005\x006\x007\x008\x009\x00"
LETTER_ANCHOR = b"".join(bytes((letter, 0)) for letter in range(0x61, 0x7B))
_PRINTABLE = bytes(range(0x21, 0x7F))
_LETTERS = frozenset(range(0x41, 0x5B)) | frozenset(range(0x61, 0x7B))

#: Symbols that name the tables themselves (listed when the kernel has CONFIG_KALLSYMS_ALL).
TABLE_SYMBOLS = ("kallsyms_num_syms", "kallsyms_names", "kallsyms_markers", "kallsyms_seqs_of_names",
                 "kallsyms_token_table", "kallsyms_token_index", "kallsyms_addresses", "kallsyms_offsets",
                 "kallsyms_relative_base")

Progress = Optional[Callable[[str], None]]
ShouldCancel = Optional[Callable[[], bool]]


@dataclass(frozen=True, slots=True)
class TokenTable:
    start: int
    end: int
    tokens: Tuple[bytes, ...]
    index: int
    big_endian: bool

    @property
    def identity(self) -> bool:
        return all(not token or token == bytes([number]) for number, token in enumerate(self.tokens))


@dataclass(frozen=True, slots=True)
class _Markers:
    start: int
    width: int
    values: Tuple[int, ...]
    seqs: Optional[int] = None


@dataclass(frozen=True, slots=True)
class _Names:
    start: int
    end: int
    count: int
    #: Where kallsyms_num_syms may start and how wide it is: the first is the likelier reading.
    num_syms: Tuple[Tuple[int, int], ...]
    big_names: bool


@dataclass(frozen=True, slots=True)
class _Addresses:
    mode: str
    pointer_size: int
    position: int
    relative_base_offset: Optional[int]
    relative_base: Optional[int]
    order: str
    values: Tuple[int, ...]
    out_of_order: int
    score: Tuple[int, ...]
    seqs: Optional[int]
    num_syms: int


# --------------------------------------------------------------------------- token table


def token_table_at(data: bytes, anchor: int, first: int, budget: Optional[WorkBudget] = None) -> Optional[TokenTable]:
    """The token table whose token ``first`` starts at ``anchor`` (``None`` unless the token index confirms it).

    ``kallsyms_token_index`` holds 0 and then, for token ``n``, ``starts[n] -
    (terminator of token 0 - L)`` where ``L`` is the length of token 0.  So the
    u16 after a u16 zero fixes ``L`` (and the byte order), and one comparison
    of all 256 entries confirms the table: a single pass over the bytes after
    the table, whatever ``L`` is.
    """
    size = len(data)
    starts = [0] * 256
    position = anchor
    for number in range(first, 256):
        stop = data.find(b"\x00", position, min(size, position + MAX_TOKEN + 1))
        if stop < 0:
            return None
        starts[number] = position
        position = stop + 1
    end = position
    current = anchor
    for number in range(first - 1, 0, -1):
        terminator = current - 1
        if terminator < 0 or data[terminator] != 0:
            return None
        previous = data.rfind(b"\x00", max(0, terminator - MAX_TOKEN - 1), terminator)
        if previous < 0:
            return None
        current = previous + 1
        starts[number] = current
    terminator = current - 1
    if terminator < 0 or data[terminator] != 0:
        return None
    low = max(0, terminator - MAX_TOKEN)
    previous = data.rfind(b"\x00", low, terminator)
    longest = terminator - (previous + 1) if previous >= 0 else terminator - low
    relative = [start - terminator for start in starts[1:]]  # index entry n is L + relative[n - 1]
    longest = min(longest, 0xFFFF - relative[-1])
    last = min(size, end + INDEX_WINDOW + 512) - 512
    position = end
    while longest >= 0 and position <= last:
        hit = data.find(b"\x00\x00", position, last + 2)
        if hit < 0:
            break
        if budget is not None:
            budget.spend()
        position = hit + 1
        second = data[hit + 2:hit + 4]
        if second == b"\x00\x00":  # inside a run of zero bytes: only its last two positions can start the index
            run = data[hit:last + 4]
            position = max(position, hit + len(run) - len(run.lstrip(b"\x00")) - 3)
            continue
        for big_endian in (False, True):
            order = "big" if big_endian else "little"
            length = int.from_bytes(second, order) - 1
            if not 0 <= length <= longest or int.from_bytes(data[hit + 4:hit + 6], order) != length + relative[1]:
                continue
            fmt = ">" if big_endian else "<"
            if budget is not None:
                budget.spend(4)
            if data[hit:hit + 32] != struct.pack(fmt + "16H", 0, *(length + r for r in relative[:15])):
                continue
            if budget is not None:
                budget.spend(32)
            needle = struct.pack(fmt + "256H", 0, *(length + r for r in relative))
            if data[hit:hit + 512] == needle:
                start = terminator - length
                tokens = [data[start:terminator]]
                tokens += [data[starts[n]:(starts[n + 1] if n < 255 else end) - 1] for n in range(1, 256)]
                return TokenTable(start, end, tuple(tokens), hit, big_endian)
    return None


def find_token_tables(data: bytes, *, should_cancel: ShouldCancel = None,
                      budget: Optional[WorkBudget] = None, notes: Optional[List[str]] = None) -> List[TokenTable]:
    """Every confirmed token table: digit anchors first, the letter anchor only when no digit anchor confirms one.

    When an anchor has more than :data:`MAX_ANCHOR_HITS` hits, the rest are not looked at and a message is
    appended to ``notes``.
    """
    budget = budget if budget is not None else WorkBudget(MAX_WORK, "the kallsyms search", should_cancel)
    tables: Dict[int, TokenTable] = {}
    for anchor, first, kind in ((DIGIT_ANCHOR, 0x30, "digit"), (LETTER_ANCHOR, 0x61, "letter")):
        hits = 0
        # One hit more than the cap is looked for, so that the cap is reported only when it drops a hit.
        for hit in find_iter(data, anchor, limit=MAX_ANCHOR_HITS + 1, should_cancel=should_cancel):
            hits += 1
            if hits > MAX_ANCHOR_HITS:
                if notes is not None:
                    notes.append(f"more than {MAX_ANCHOR_HITS} {kind} anchors of a token table were found; only "
                                 f"the first {MAX_ANCHOR_HITS} are looked at (the next is at {hit:#x})")
                break
            budget.spend(64)  # walking 256 tokens: about 500 short searches
            table = token_table_at(data, hit, first, budget)
            if table is not None and table.start not in tables:
                tables[table.start] = table
        if tables:
            break
    return [tables[start] for start in sorted(tables)]


# --------------------------------------------------------------------------- markers


def _markers_before(reader: ByteReader, end: int, width: int) -> Optional[_Markers]:
    """Markers ending at ``end``: values strictly decreasing backwards by plausible group sizes, down to 0."""
    values: List[int] = []
    position = end
    previous: Optional[int] = None
    limit = MAX_SYMBOLS // 256 + 1
    while len(values) <= limit:
        position -= width
        if position < 0:
            return None
        value = reader.uint(position, width)
        if previous is not None and not MIN_GROUP <= previous - value <= MAX_GROUP:
            return None
        values.append(value)
        previous = value
        if value == 0:
            values.reverse()
            return _Markers(position, width, tuple(values))
    return None


def _zero_runs_backward(data: bytes, low: int, high: int, width: int,
                        should_cancel: ShouldCancel) -> Iterator[Tuple[int, int]]:
    """``(start, end)`` of the runs of at least ``width`` zero bytes in ``data[low:high]``, nearest ``high`` first.

    Searched backwards window by window (``bytes.rfind``); a run's start is
    found 4 KiB at a time, so long runs cost little.
    """
    zero = bytes(width)
    end = high
    ticker = Ticker(should_cancel)
    while end - low >= width:
        ticker.tick()
        start = max(low, end - DEFAULT_WINDOW)
        hit = data.rfind(zero, start, end)
        if hit < 0:
            if start == low:
                return
            end = start + width - 1  # overlap: a run across the window boundary is found in the next window
            continue
        run_start = hit
        while run_start > low:
            chunk = data[max(low, run_start - 4096):run_start]
            stripped = chunk.rstrip(b"\x00")
            run_start -= len(chunk) - len(stripped)
            if stripped:
                break
        yield run_start, hit + width
        end = run_start


def _seqs_starts(data: bytes, low: int, table: int, width: int, should_cancel: ShouldCancel,
                 budget: WorkBudget) -> Iterator[int]:
    """Where the first (zero) 6.2/6.3 marker may be: aligned zero words in the :data:`MAX_SEQS_RUNS` zero runs
    nearest before ``table``, nearest first."""
    for number, (run_start, run_end) in enumerate(_zero_runs_backward(data, low, table, width, should_cancel)):
        if number >= MAX_SEQS_RUNS:
            return
        budget.spend(3)
        last = run_end - width
        last -= (last - table) % width
        if last >= run_start:
            yield last
        if table - run_end <= 3 * 256 + 4 * width:  # one group of up to 256 names: any zero word may be m[0]
            position = max(run_start, table - 3 * 256 - 4 * width)
            position += (table - position) % width
            near = []
            while position + width <= run_end:
                if position != last:
                    near.append(position)
                position += width
            yield from reversed(near)


def _chain_length(reader: ByteReader, start: int, width: int, chains: Dict[Tuple[int, int, bool], int],
                  budget: WorkBudget) -> int:
    """How many markers (the 0 at ``start`` included) climb by plausible group sizes from ``start``.

    Read up to the end of the data, not to one token table, so the length is
    the same for every table of the search: a chain of at least
    :data:`CACHED_CHAIN` markers is remembered in ``chains`` and read once
    however many tables share it.  Every marker read is charged to ``budget``.
    """
    key = (start, width, reader.big_endian)
    known = chains.get(key)
    if known is not None:
        return known
    limit = MAX_SYMBOLS // 256 + 1
    previous = 0
    length = 1
    position = start + width
    size = reader.size
    while position + width <= size and length <= limit:
        value = reader.uint(position, width)
        if not MIN_GROUP <= value - previous <= MAX_GROUP:
            break
        previous = value
        length += 1
        position += width
    budget.spend(length)
    if length >= CACHED_CHAIN:
        chains[key] = length
    return length


def _seqs_markers(reader: ByteReader, data: bytes, table: int, should_cancel: ShouldCancel,
                  budget: WorkBudget, chains: Optional[Dict[Tuple[int, int, bool], int]] = None) -> Iterator[_Markers]:
    """6.2/6.3: markers followed by ``kallsyms_seqs_of_names`` (3 bytes per name) before the token table.

    Candidates come nearest the table first; at most :data:`MAX_SEQS_RUNS`
    zero runs per marker width are looked at and :data:`MAX_SEQS_CANDIDATES`
    candidates are yielded.  ``chains`` carries the marker chains already
    read (:func:`_chain_length`) from one table of a search to the next.
    """
    chains = {} if chains is None else chains
    low = max(0, table - SEQS_WINDOW)
    found = 0
    for width in (4, 8):
        for start in _seqs_starts(data, low, table, width, should_cancel, budget):
            budget.spend(3)
            # The markers that end before the table: the chain read to the end of the data, cut at the table.
            length = min(_chain_length(reader, start, width, chains, budget), max(1, (table - start) // width))
            for count in range(length, max(0, length - 3), -1):
                end = start + count * width
                for align in (4, 8):
                    seqs = end + (table - end) % align
                    room = table - seqs
                    low_n = max(256 * (count - 1) + 1, (room - align + 1 + 2) // 3)
                    high_n = min(256 * count, room // 3)
                    if room > 0 and low_n <= high_n:
                        values = tuple(int_array(reader, start, count, width, reader.big_endian))
                        yield _Markers(start, width, values, seqs)
                        found += 1
                        if found >= MAX_SEQS_CANDIDATES:
                            return


# --------------------------------------------------------------------------- names


def _walk(data: bytes, start: int, count: int, limit: int) -> Optional[int]:
    position = start
    for _ in range(count):
        if position >= limit:
            return None
        length = data[position]
        if length & 0x80:
            if position + 1 >= limit:
                return None
            length = (length & 0x7F) | (data[position + 1] << 7)
            position += 2
        else:
            position += 1
        if not length:
            return None
        position += length
    return position if position <= limit else None


def _validate_names(data: bytes, start: int, count: int, markers: Sequence[int], limit: int,
                    should_cancel: ShouldCancel) -> Optional[Tuple[int, bool]]:
    """Walk all ``count`` names; every 256th must start at its marker.  Returns ``(end, big_names)``."""
    position = start
    big = False
    for number in range(count):
        if not number & 0xFF:
            if position - start != markers[number >> 8]:
                return None
            if not number & 0xFFF:
                poll(should_cancel)
        if position >= limit:
            return None
        length = data[position]
        if length & 0x80:
            if position + 1 >= limit:
                return None
            length = (length & 0x7F) | (data[position + 1] << 7)
            position += 2
            big = True
        else:
            position += 1
        if not length:
            return None
        position += length
    return (position, big) if position <= limit else None


def _lane_mask(lane: bytes, first: int, last: int) -> int:
    """An integer whose byte ``i`` is 1 where ``first <= lane[i] <= last``, else 0 (one C-level translate)."""
    table = bytes(first) + b"\x01" * (last - first + 1) + bytes(255 - last)
    return int.from_bytes(lane.translate(table), "little")


def _words_in_range(raw: bytes, low: int, high: int, big_endian: bool) -> List[int]:
    """Indexes of the 32-bit words of ``raw`` whose value lies in ``[low, high]``, ascending.

    No Python loop runs over the words: the four byte lanes are cut out with
    strided slices, each lane is mapped to a 0/1 mask with one ``translate``,
    and the masks are combined as big integers.  ``high - low`` below 256
    (one marker group of names) needs at most two passes.
    """
    count = len(raw) // 4
    if not count or low > high or low < 0 or high >> 32:
        return []
    lanes = [raw[lane:4 * count:4] for lane in range(4)]
    if big_endian:
        lanes.reverse()  # lanes[0] holds the least significant byte of every word
    found = 0
    for prefix in range(low >> 8, (high >> 8) + 1):  # the value without its low byte
        mask = _lane_mask(lanes[0], max(low, prefix << 8) & 0xFF, min(high, prefix << 8 | 0xFF) & 0xFF)
        for lane in (1, 2, 3):
            if not mask:
                break
            byte = (prefix >> (8 * (lane - 1))) & 0xFF
            mask &= _lane_mask(lanes[lane], byte, byte)
        found |= mask
    if not found:
        return []
    flags = found.to_bytes(count, "little")
    hits = []
    position = flags.find(1)
    while position >= 0:
        hits.append(position)
        position = flags.find(1, position + 1)
    return hits


def _names_for(reader: ByteReader, data: bytes, markers: _Markers, table: int, should_cancel: ShouldCancel,
               budget: WorkBudget) -> Optional[_Names]:
    count_k = len(markers.values)
    last = markers.values[-1]
    low_n, high_n = 256 * (count_k - 1) + 1, min(256 * count_k, MAX_SYMBOLS)
    if low_n > high_n:
        return None
    limit = markers.start
    high_s = limit - last - 2
    low_s = max(0, limit - last - GROUP_SPAN - 8)
    if high_s < 0:
        return None
    low_q = max(0, low_s - 8)
    low_q += (table - low_q) % 4
    high_q = high_s - 4
    if high_q < low_q:
        return None
    words = (high_q - low_q) // 4 + 1
    reader.check(low_q, 4 * words)
    budget.spend(1 + words // WORDS_PER_UNIT)  # the window scan, before it runs
    raw = bytes(reader.view[low_q:low_q + 4 * words])
    checked_candidates = 0
    for index in _words_in_range(raw, low_n, high_n, reader.big_endian):
        checked_candidates += 1
        if checked_candidates > MAX_COUNT_CANDIDATES:
            return None
        poll(should_cancel)
        q = low_q + 4 * index
        count = reader.u32(q)
        for start in (q + 4, q + 8):
            if not low_s <= start <= high_s:
                continue
            budget.spend(1 + (count - 256 * (count_k - 1)) // 8)
            end = _walk(data, start + last, count - 256 * (count_k - 1), limit)
            if end is None or not limit - 8 < end <= limit:
                continue
            budget.spend(count // 8)
            checked = _validate_names(data, start, count, markers.values, limit, should_cancel)
            if checked is None:
                continue
            options = [(q, 4)]  # a little-endian 64-bit count reads the same as a 32-bit one and padding
            if start - q == 4 and reader.big_endian and q >= 4 and reader.u32(q - 4) == 0:
                options.append((q - 4, 8))  # a big-endian 64-bit count, or a 32-bit one after zero bytes
            return _Names(start, checked[0], count, tuple(options), checked[1])
    return None


def decode_names(data: bytes, names: int, count: int, tokens: Sequence[bytes],
                 should_cancel: ShouldCancel = None) -> Tuple[List[Tuple[str, str, bool]], int]:
    """Expand ``count`` compressed names at ``names``: ``[(type, name, valid)]`` and the number of invalid names."""
    if len(tokens) != 256:
        raise ValueError("a token table has 256 tokens")
    result: List[Tuple[str, str, bool]] = []
    invalid = 0
    total = 0
    position = names
    size = len(data)
    lookup = tokens.__getitem__
    ticker = Ticker(should_cancel)
    for _ in range(count):
        ticker.tick()
        if not 0 <= position < size:
            raise ParseError("kallsyms names run past the end of the data", position if position >= 0 else None)
        length = data[position]
        if length & 0x80:
            if position + 1 >= size:
                raise ParseError("kallsyms names run past the end of the data", position)
            length = (length & 0x7F) | (data[position + 1] << 7)
            position += 2
        else:
            position += 1
        if position + length > size:
            raise ParseError("kallsyms names run past the end of the data", position)
        text = b"".join(map(lookup, data[position:position + length]))
        position += length
        total += len(text)
        if total > MAX_NAME_BYTES:
            raise LimitError(f"the kallsyms names expand to more than {MAX_NAME_BYTES} bytes", names)
        symbol_type = text[:1]
        name = text[1:MAX_NAME + 1]
        valid = (bool(symbol_type) and symbol_type[0] in _LETTERS and 0 < len(text) - 1 <= MAX_NAME
                 and not name.translate(None, _PRINTABLE))
        if not valid:
            invalid += 1
        result.append((symbol_type.decode("ascii", "backslashreplace"),
                       name.decode("ascii", "backslashreplace"), valid))
    return result, invalid


# --------------------------------------------------------------------------- addresses


def _plausible_high(value: int) -> bool:
    return value >> 32 >= 0x80000000


def _roughly_sorted(values: Sequence[int]) -> bool:
    """A cheap first look: 65 evenly spaced samples of a sorted sequence are (nearly) ascending."""
    step = max(1, len(values) // 64)
    sample = values[::step]
    return sum(1 for a, b in zip(sample, sample[1:]) if b < a) <= max(1, len(sample) // 16)


def _disorder(values: Sequence[int]) -> Tuple[int, int]:
    """``(out of order, distinct values)`` of a sequence that should be ascending."""
    disorder = sum(1 for a, b in zip(values, values[1:]) if b < a)
    return disorder, len(set(values))


def _crosscheck(values: Sequence[int], table_offsets: Dict[int, int]) -> Tuple[int, int]:
    """Pairs of table symbols whose address difference equals their file-offset difference: (matches, mismatches)."""
    items = sorted(table_offsets.items())
    matches = mismatches = 0
    for (index_a, offset_a), (index_b, offset_b) in zip(items, items[1:]):
        if values[index_b] - values[index_a] == offset_b - offset_a:
            matches += 1
        else:
            mismatches += 1
    return matches, mismatches


def _seqs_at(data: bytes, position: int, count: int) -> bool:
    """Whether ``3 * count`` bytes at ``position`` are big-endian 24-bit numbers forming a permutation of 0..count-1."""
    if position < 0 or position + 3 * count > len(data) or count <= 0:
        return False
    block = data[position:position + 3 * count]
    values = [(block[i] << 16) | (block[i + 1] << 8) | block[i + 2] for i in range(0, 3 * count, 3)]
    return max(values) < count and len(set(values)) == count


def _address_candidates(reader: ByteReader, data: bytes, table: TokenTable, names: _Names,
                        entries: Sequence[Tuple[str, str, bool]], pointer_hint: Optional[int],
                        markers: _Markers, should_cancel: ShouldCancel,
                        machine_hint: Optional[str] = None) -> List[_Addresses]:
    count = names.count
    big = table.big_endian
    index_end = table.index + 512
    known = {name: number for number, (_type, name, valid) in enumerate(entries) if valid and name in TABLE_SYMBOLS}
    fixed = {"kallsyms_num_syms": names.num_syms[0][0], "kallsyms_names": names.start,
             "kallsyms_markers": markers.start, "kallsyms_token_table": table.start,
             "kallsyms_token_index": table.index}
    if markers.seqs is not None:
        fixed["kallsyms_seqs_of_names"] = markers.seqs
    candidates: List[_Addresses] = []

    def rel(position: int, alignment: int) -> int:
        return position + (table.start - position) % alignment

    def consider(mode: str, ptr: int, position: int, rb_offset: Optional[int], rb: Optional[int], order: str,
                 values: List[int], field: Optional[int] = None, plausible: int = 1,
                 seqs: Optional[int] = None, flat: bool = False) -> None:
        """Score one reading.  ``flat`` marks the 7.0 layouts (no relative base, kallsyms_seqs_of_names right after
        kallsyms_offsets), whose labels are only 4-byte aligned whatever the pointer size."""
        poll(should_cancel)
        if not values or not _roughly_sorted(values):
            return
        disorder, distinct = _disorder(values)
        if count >= 4 and (disorder > count // DISORDER_DIVISOR or distinct < max(2, count // 4)):
            return
        if any(value < 0 or value >> (8 * ptr) for value in (values[0], values[-1], min(values), max(values))):
            return
        if seqs is None and order == "names-first":
            width = 4 if mode != "absolute" else ptr
            after = (rb_offset + ptr) if rb_offset is not None else position + width * count
            seqs = _seqs_after(after, ptr)
        if mode == "absolute" and ptr == 4 and order == "names-first" and seqs is not None:
            # 7.0, a 32-bit kernel that is not relocatable: kallsyms_offsets holds the absolute addresses (u32).
            mode, flat = "offsets-absolute", True
        offsets = dict(fixed)
        if field is not None:
            offsets["kallsyms_num_syms"] = field
        offsets["kallsyms_addresses" if mode == "absolute" else "kallsyms_offsets"] = position
        if rb_offset is not None:
            offsets["kallsyms_relative_base"] = rb_offset
        if seqs is not None:
            offsets["kallsyms_seqs_of_names"] = seqs
        pairs = {known[name]: offset for name, offset in offsets.items() if name in known}
        matches, mismatches = _crosscheck(values, pairs)
        if mismatches and not matches:
            return
        if mode in ("absolute", "offsets-absolute"):
            plausible = int(values[0] != 0 or order == "addresses-first")

        def aligned_to(alignment: int) -> int:
            return int(all((offset - table.start) % alignment == 0 for name, offset in offsets.items()
                           if name not in ("kallsyms_num_syms", "kallsyms_seqs_of_names", "kallsyms_token_index")))

        natural = aligned_to(ptr)
        # 7.0 aligns every label to 4 bytes: there, alignment says nothing about the pointer size, and the
        # pointer-sized reading only wins a tie that nothing else decides (the last element of the score).
        score = (matches - 3 * mismatches, int(pointer_hint == ptr), aligned_to(4) if flat else natural, plausible,
                 int(seqs is not None or markers.seqs is not None), int(rb is not None and rb & 0xFFF == 0), -disorder,
                 natural)
        candidates.append(_Addresses(mode, ptr, position, rb_offset, rb, order, tuple(values), disorder, score, seqs,
                                     field if field is not None else names.num_syms[0][0]))

    def _seqs_after(position: int, ptr: int) -> Optional[int]:
        for alignment in sorted({4, ptr}):
            if _seqs_at(data, rel(position, alignment), count):
                return rel(position, alignment)
        return None

    def relative_family(position: int, rb_offset: Optional[int], ptr: int, order: str,
                        field: Optional[int] = None) -> None:
        if not reader.contains(position, 4 * count):
            return
        offsets = int_array(reader, position, count, 4, big, signed=True)
        negative = min(offsets) < 0
        adjacent = _seqs_after(position + 4 * count, ptr) if order == "names-first" else None
        if adjacent is not None:  # kallsyms_seqs_of_names right after the offsets: there is no relative base
            if not negative:  # offsets from the first symbol (a first value of 0), else the absolute form above
                consider("offsets-anchored", ptr, position, None, None, order, list(offsets), field,
                         int(offsets[0] == 0), adjacent, True)
            else:  # 7.0 and later: each value is relative to its own place in kallsyms_offsets
                # Emitted for every 64-bit kernel and for relocatable 32-bit ones: on a machine whose Linux is
                # nearly always 64-bit, the 64-bit reading is the likelier one when no pointer-size hint decides.
                likely = int(ptr == 8) if machine_hint in PLACE_RELATIVE_64 else 1
                consider("place-relative", ptr, position, None, None, order,
                         [position + 4 * number + value for number, value in enumerate(offsets)], field, likely,
                         adjacent, True)
            return
        rb = reader.uint(rb_offset, ptr) if rb_offset is not None and reader.contains(rb_offset, ptr) else None
        top = 1 << (8 * ptr)
        if rb and rb % 4 == 0:
            if ptr == 4 and pointer_hint != 4 and reader.contains(rb_offset, 8) and order == "names-first" and \
                    _plausible_high(reader.uint(rb_offset, 8)) and not big:
                return  # the low half of a 64-bit base: the 8-byte reading is the real one
            if negative:
                values = [value if value >= 0 else rb - 1 - value for value in offsets]
                if max(values) < top:
                    consider("relative-percpu", ptr, position, rb_offset, rb, order, values, field)
            values = [rb + (value & 0xFFFFFFFF) for value in offsets]
            if values and max(values) < top:
                consider("relative", ptr, position, rb_offset, rb, order, values, field)
        elif not negative:
            consider("offsets-anchored", ptr, position, None, None, order, list(offsets), field, 0)

    for ptr in (8, 4):
        # 6.4 and later: after the token index.
        for alignment in sorted({4, ptr}):
            position = rel(index_end, alignment)
            relative_family(position, rel(position + 4 * count, ptr), ptr, "names-first")
        position = rel(index_end, ptr)
        if reader.contains(position, ptr * count):
            consider("absolute", ptr, position, None, None, "names-first",
                     int_array(reader, position, count, ptr, big))
        # Before 6.4: in front of kallsyms_num_syms.
        for field, _width in names.num_syms:
            rb_offset = field - ptr
            for position in (rb_offset - 4 * count, rb_offset - 4 * count - 4):
                if position >= 0 and (table.start - position) % 4 == 0:
                    relative_family(position, rb_offset, ptr, "addresses-first", field)
            position = field - ptr * count
            if position >= 0:
                consider("absolute", ptr, position, None, None, "addresses-first",
                         int_array(reader, position, count, ptr, big), field)
    return candidates


# --------------------------------------------------------------------------- driver


def _from_table(data: bytes, table: TokenTable, pointer_hint: Optional[int], should_cancel: ShouldCancel,
                budget: WorkBudget, machine_hint: Optional[str] = None,
                chains: Optional[Dict[Tuple[int, int, bool], int]] = None) -> Kallsyms:
    reader = ByteReader(data, table.big_endian)
    found: Optional[Tuple[_Markers, _Names]] = None
    attempts: List[_Markers] = []
    for width, pad in ((4, 0), (4, 4), (8, 0)):
        markers = _markers_before(reader, table.start - pad, width)
        if markers is not None:
            attempts.append(markers)
    for markers in attempts:
        names = _names_for(reader, data, markers, table.start, should_cancel, budget)
        if names is not None:
            found = (markers, names)
            break
    if found is None:
        for markers in _seqs_markers(reader, data, table.start, should_cancel, budget, chains):
            names = _names_for(reader, data, markers, table.start, should_cancel, budget)
            if names is None or markers.seqs is None:
                continue
            if not 0 <= table.start - (markers.seqs + 3 * names.count) < 8:
                continue
            if not _seqs_at(data, markers.seqs, names.count):
                markers = _Markers(markers.start, markers.width, markers.values, None)
            found = (markers, names)
            break
    if found is None:
        raise ParseError("token table found, but no kallsyms names and markers in front of it", table.start)
    markers, names = found
    budget.spend(1 + names.count // 8)  # decoding every name, charged before it runs
    entries, invalid = decode_names(data, names.start, names.count, table.tokens, should_cancel)
    budget.spend(1 + names.count // 8)  # reading and sorting the address table candidates
    candidates = _address_candidates(reader, data, table, names, entries, pointer_hint, markers, should_cancel,
                                     machine_hint)
    if not candidates:
        raise ParseError("kallsyms names found, but no sorted address table", names.start)
    best = max(candidates, key=lambda c: c.score)
    warnings = []
    if best.out_of_order:
        warnings.append(f"{best.out_of_order} kallsyms addresses are out of order")
    if invalid:
        warnings.append(f"{invalid} kallsyms names are not printable ASCII and are not applied")
    symbols = tuple(KsymEntry(number, name, symbol_type, address, valid)
                    for number, ((symbol_type, name, valid), address) in enumerate(zip(entries, best.values)))
    layout = KallsymsLayout(
        big_endian=table.big_endian, count=names.count, token_table=table.start, token_table_end=table.end,
        token_index=table.index, num_syms=best.num_syms, num_syms_width=dict(names.num_syms)[best.num_syms],
        names=names.start,
        names_end=names.end, markers=markers.start, marker_width=markers.width, marker_count=len(markers.values),
        pointer_size=best.pointer_size, address_mode=best.mode, addresses=best.position,
        relative_base_offset=best.relative_base_offset, relative_base=best.relative_base, order=best.order,
        big_names=names.big_names, seqs=best.seqs if best.seqs is not None else markers.seqs,
        identity_tokens=table.identity)
    return Kallsyms(layout, symbols, best.out_of_order, invalid, tuple(warnings))


def find_kallsyms(data: bytes, *, pointer_size_hint: Optional[int] = None, big_endian_hint: Optional[bool] = None,
                  machine_hint: Optional[str] = None, should_cancel: ShouldCancel = None,
                  progress: Progress = None) -> Kallsyms:
    """Find and decode the kallsyms tables of the kernel in ``data``.

    Raises :class:`ParseError` ("no kallsyms table") when there is none.  When
    several complete tables are found (an embedded second kernel), the one
    with the most symbols is returned with a warning; only that one is kept
    while the others are decoded.  At most :data:`MAX_TABLES` tables are
    decoded, and all searches and decodes share a budget of :data:`MAX_WORK`
    units (:class:`LimitError` when input makes them run longer).
    ``machine_hint`` (the architecture a header names) only breaks a tie
    that the tables cannot decide: the pointer size of 7.0 place-relative
    tables (:data:`PLACE_RELATIVE_64`).
    """
    if not isinstance(data, bytes):
        data = bytes(data)
    if pointer_size_hint not in (None, 4, 8):
        raise ValueError("pointer_size_hint must be 4, 8 or None")
    budget = WorkBudget(MAX_WORK, "the kallsyms search", should_cancel)
    if progress is not None:
        progress("Searching for the kallsyms token table")
    capped: List[str] = []  # caps that may have dropped a table: reported even when a table decodes
    tables = find_token_tables(data, should_cancel=should_cancel, budget=budget, notes=capped)
    if big_endian_hint is not None:
        tables.sort(key=lambda t: t.big_endian != big_endian_hint)
    best: Optional[Kallsyms] = None
    best_number = -1
    decoded: List[Tuple[int, int]] = []  # (count, token table) of every table decoded, for the warning
    chains: Dict[Tuple[int, int, bool], int] = {}
    reasons: List[str] = []
    if len(tables) > MAX_TABLES:
        capped.append(f"{len(tables)} token tables were found; only the first {MAX_TABLES} are decoded")
        tables = tables[:MAX_TABLES]
    for number, table in enumerate(tables):
        poll(should_cancel)
        if progress is not None:
            progress(f"Decoding kallsyms at {table.start:#x}")
        try:
            result = _from_table(data, table, pointer_size_hint, should_cancel, budget, machine_hint, chains)
        except LimitError as exc:
            capped.append(f"at least {len(tables) - number} token tables were not decoded: {exc}")
            break
        except ParseError as exc:
            reasons.append(str(exc))
            continue
        decoded.append((result.layout.count, result.layout.token_table))
        if best is None or result.layout.count > best.layout.count:
            best, best_number = result, len(decoded) - 1
        del result  # a smaller table is dropped at once: only the largest stays in memory
    if best is None:
        reasons = capped + reasons
        detail = f" ({'; '.join(reasons[:3])})" if reasons else ""
        raise ParseError(f"no kallsyms table{detail}")
    if len(decoded) > 1:
        others = ", ".join(f"{count} at {start:#x}" for number, (count, start) in enumerate(decoded)
                           if number != best_number)
        best = Kallsyms(best.layout, best.symbols, best.out_of_order, best.invalid_names,
                        best.warnings + (f"other kallsyms tables were found ({others}); the largest is used",))
    if capped:
        best = Kallsyms(best.layout, best.symbols, best.out_of_order, best.invalid_names,
                        best.warnings + tuple(capped))
    return best
