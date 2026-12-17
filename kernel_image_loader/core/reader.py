"""Bounds-checked reading of untrusted bytes, windowed searching and cancellation polling.

Every parser of the core reads through :class:`ByteReader`: a read that would
leave the buffer raises :class:`~.errors.ParseError`, never ``IndexError`` or
``struct.error``.  :func:`find_iter` searches large buffers in overlapping
windows so that no single C-level call holds the interpreter for long and
cancellation is polled between windows.
"""

from __future__ import annotations

import array
import sys
from typing import Callable, Iterator, List, Optional, Union

from .errors import AnalysisCancelled, LimitError, ParseError

__all__ = ["DEFAULT_WINDOW", "POLL_EVERY", "ByteReader", "Ticker", "WorkBudget", "align_down", "align_up", "find_iter",
           "int_array", "poll", "u32_array"]

#: Bytes searched by one ``bytes.find`` call of :func:`find_iter`.
DEFAULT_WINDOW = 4 << 20
#: Loop iterations between two cancellation polls of :class:`Ticker`.
POLL_EVERY = 4096

Buffer = Union[bytes, bytearray, memoryview]
ShouldCancel = Optional[Callable[[], bool]]


def poll(should_cancel: ShouldCancel, what: str = "analysis cancelled") -> None:
    """Raise :class:`AnalysisCancelled` when ``should_cancel`` says so."""
    if should_cancel is not None and should_cancel():
        raise AnalysisCancelled(what)


class Ticker:
    """Counts loop iterations and polls ``should_cancel`` every :data:`POLL_EVERY` of them."""

    __slots__ = ("should_cancel", "every", "count")

    def __init__(self, should_cancel: ShouldCancel, every: int = POLL_EVERY) -> None:
        if every <= 0:
            raise ValueError("every must be positive")
        self.should_cancel = should_cancel
        self.every = every
        self.count = 0

    def tick(self) -> None:
        self.count += 1
        if self.count % self.every == 0:
            poll(self.should_cancel)


class WorkBudget:
    """A shared allowance of work units (about a microsecond each) for one search over untrusted data.

    :meth:`spend` raises :class:`LimitError` once ``units`` are used up and
    polls ``should_cancel`` every :data:`POLL_EVERY` units, so a search that
    hostile input makes long ends in bounded time with the core's own error.
    """

    __slots__ = ("left", "what", "should_cancel", "_next_poll")

    def __init__(self, units: int, what: str, should_cancel: ShouldCancel = None) -> None:
        if units <= 0:
            raise ValueError("units must be positive")
        self.left = units
        self.what = what
        self.should_cancel = should_cancel
        self._next_poll = units - POLL_EVERY

    def spend(self, units: int = 1) -> None:
        self.left -= units
        if self.left < 0:
            raise LimitError(f"{self.what} needs more work than the input justifies; it was stopped")
        if self.left <= self._next_poll:
            self._next_poll = self.left - POLL_EVERY
            poll(self.should_cancel)


def align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return -(-value // alignment) * alignment


def align_down(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise ValueError("alignment must be positive")
    return value // alignment * alignment


class ByteReader:
    """Bounds-checked little- or big-endian reads over a memoryview of ``data``."""

    __slots__ = ("_view", "_size", "big_endian", "_order")

    def __init__(self, data: Buffer, big_endian: bool = False) -> None:
        if not isinstance(data, (bytes, bytearray, memoryview)):
            raise TypeError("ByteReader needs bytes, bytearray or memoryview")
        view = memoryview(data)
        if view.ndim != 1 or view.itemsize != 1:
            view = view.cast("B")
        self._view = view
        self._size = len(view)
        self.big_endian = bool(big_endian)
        self._order = "big" if big_endian else "little"

    @property
    def size(self) -> int:
        return self._size

    @property
    def view(self) -> memoryview:
        return self._view

    def with_endianness(self, big_endian: bool) -> "ByteReader":
        return ByteReader(self._view, big_endian)

    def check(self, offset: int, length: int) -> None:
        """Raise :class:`ParseError` unless ``length`` bytes at ``offset`` are inside the buffer."""
        if not isinstance(offset, int) or not isinstance(length, int):
            raise TypeError("offsets and lengths are integers")
        if offset < 0 or length < 0 or offset + length > self._size:
            raise ParseError(f"read of {length} bytes outside the {self._size}-byte buffer", offset if offset >= 0
                             else None)

    def contains(self, offset: int, length: int) -> bool:
        return isinstance(offset, int) and offset >= 0 and length >= 0 and offset + length <= self._size

    def uint(self, offset: int, width: int) -> int:
        self.check(offset, width)
        return int.from_bytes(self._view[offset:offset + width], self._order)

    def sint(self, offset: int, width: int) -> int:
        self.check(offset, width)
        return int.from_bytes(self._view[offset:offset + width], self._order, signed=True)

    def u8(self, offset: int) -> int:
        self.check(offset, 1)
        return self._view[offset]

    def u16(self, offset: int) -> int:
        return self.uint(offset, 2)

    def u32(self, offset: int) -> int:
        return self.uint(offset, 4)

    def u64(self, offset: int) -> int:
        return self.uint(offset, 8)

    def s32(self, offset: int) -> int:
        return self.sint(offset, 4)

    def bytes_at(self, offset: int, length: int) -> bytes:
        self.check(offset, length)
        return bytes(self._view[offset:offset + length])

    def cstring(self, offset: int, limit: int) -> bytes:
        """The bytes from ``offset`` up to (not including) a NUL found within ``limit`` bytes."""
        self.check(offset, 0)
        end = min(self._size, offset + max(0, limit))
        chunk = bytes(self._view[offset:end])
        stop = chunk.find(b"\x00")
        if stop < 0:
            raise ParseError(f"no NUL terminator within {limit} bytes", offset)
        return chunk[:stop]


#: array type codes by (width, signed), checked against the platform's item sizes before use.
_ARRAY_CODES = (((2, False), "H"), ((2, True), "h"), ((4, False), "I"), ((4, True), "i"), ((8, False), "Q"),
                ((8, True), "q"))


def int_array(data: Buffer, offset: int, count: int, width: int, big_endian: bool, signed: bool = False) -> List[int]:
    """``count`` integers of ``width`` bytes at ``offset`` (bounds-checked; one C-level conversion)."""
    if width not in (2, 4, 8) or count < 0:
        raise ValueError("width must be 2, 4 or 8 and count non-negative")
    reader = data if isinstance(data, ByteReader) else ByteReader(data, big_endian)
    reader.check(offset, width * count)
    raw = bytes(reader.view[offset:offset + width * count])
    code = next(c for key, c in _ARRAY_CODES if key == (width, signed))
    values = array.array(code)
    if values.itemsize == width:
        values.frombytes(raw)
        if big_endian != (sys.byteorder == "big"):
            values.byteswap()
        return values.tolist()
    order = "big" if big_endian else "little"  # pragma: no cover - platforms with other C type sizes
    return [int.from_bytes(raw[i:i + width], order, signed=signed)  # pragma: no cover
            for i in range(0, len(raw), width)]


def u32_array(data: Buffer, offset: int, count: int, big_endian: bool, signed: bool = False) -> List[int]:
    """``count`` 32-bit integers at ``offset`` (bounds-checked)."""
    return int_array(data, offset, count, 4, big_endian, signed)


def find_iter(data: Buffer, needle: bytes, start: int = 0, end: Optional[int] = None, *, window: int = DEFAULT_WINDOW,
              limit: Optional[int] = None, should_cancel: ShouldCancel = None) -> Iterator[int]:
    """Offsets of ``needle`` in ``data[start:end]``, ascending, found window by window.

    Windows of ``window`` bytes overlap by ``len(needle) - 1`` bytes, so a hit
    across a window boundary is found exactly once.  Cancellation is polled
    before each window; at most ``limit`` hits are yielded.
    """
    if not needle:
        raise ValueError("the needle must not be empty")
    if window <= 0:
        raise ValueError("window must be positive")
    if isinstance(data, memoryview):
        data = data.obj if isinstance(data.obj, (bytes, bytearray)) and len(data.obj) == len(data) else bytes(data)
    size = len(data)
    stop = size if end is None else max(0, min(end, size))
    position = max(0, start)
    found = 0
    overlap = len(needle) - 1
    while position < stop:
        poll(should_cancel)
        window_end = min(stop, position + window)
        search_end = min(stop, window_end + overlap)
        hit = data.find(needle, position, search_end)
        while hit != -1 and hit < window_end:
            yield hit
            found += 1
            if limit is not None and found >= limit:
                return
            hit = data.find(needle, hit + 1, search_end)
        position = window_end
