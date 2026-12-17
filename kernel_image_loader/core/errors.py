"""Exception types raised by the core.

The core raises only these (and ``TypeError``/``ValueError`` for API misuse):
malformed, truncated or hostile input never surfaces as ``IndexError``,
``struct.error``, ``zlib.error``, ``lzma.LZMAError``, ``RecursionError`` or
``MemoryError``.
"""

from __future__ import annotations

from typing import Optional

__all__ = ["AnalysisCancelled", "LimitError", "ParseError", "UnsupportedError"]


class ParseError(Exception):
    """Malformed, truncated or implausible input.

    ``offset`` is the position in the parsed buffer the problem was detected
    at, if known.
    """

    def __init__(self, message: str, offset: Optional[int] = None) -> None:
        self.message = message
        self.offset = offset
        super().__init__(message if offset is None else f"{message} (at {offset:#x})")


class LimitError(ParseError):
    """A hard cap on a count, a size or the decompressed output was exceeded."""


class UnsupportedError(ParseError):
    """Well-formed input this plugin cannot handle (an LZO payload, an unknown architecture, a missing decoder)."""


class AnalysisCancelled(Exception):
    """Raised by long-running analysis when the caller asked it to stop."""
