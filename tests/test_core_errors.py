from __future__ import annotations

import pytest

from kernel_image_loader.core.errors import AnalysisCancelled, LimitError, ParseError, UnsupportedError


def test_hierarchy():
    assert issubclass(LimitError, ParseError) and issubclass(UnsupportedError, ParseError)
    assert issubclass(ParseError, Exception) and not issubclass(AnalysisCancelled, ParseError)
    assert not issubclass(ParseError, (ValueError, IndexError, LookupError))


def test_messages_and_offsets():
    error = ParseError("bad table", 0x40)
    assert error.message == "bad table" and error.offset == 0x40 and str(error) == "bad table (at 0x40)"
    plain = LimitError("too big")
    assert plain.offset is None and str(plain) == "too big"
    with pytest.raises(ParseError):
        raise UnsupportedError("lzo", 3)
    assert str(AnalysisCancelled("stop")) == "stop"
