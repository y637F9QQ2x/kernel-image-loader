from __future__ import annotations

import pytest

from kernel_image_loader.core.errors import AnalysisCancelled, LimitError, ParseError
from kernel_image_loader.core.reader import (POLL_EVERY, ByteReader, Ticker, WorkBudget, align_down, align_up,
                                             find_iter, int_array, poll, u32_array)


def test_reads_both_byte_orders_and_signedness():
    data = bytes.fromhex("01020304050607 08 ff ff ff ff".replace(" ", ""))
    le, be = ByteReader(data), ByteReader(data, big_endian=True)
    assert le.u8(0) == 1 and le.u16(0) == 0x0201 and be.u16(0) == 0x0102
    assert le.u32(0) == 0x04030201 and be.u32(0) == 0x01020304
    assert le.u64(0) == 0x0807060504030201 and be.u64(0) == 0x0102030405060708
    assert le.s32(8) == -1 and le.u32(8) == 0xFFFFFFFF and le.sint(8, 2) == -1
    assert le.bytes_at(1, 3) == b"\x02\x03\x04" and le.size == len(data)
    assert le.with_endianness(True).u16(0) == 0x0102 and isinstance(le.view, memoryview)
    assert le.contains(0, len(data)) and not le.contains(1, len(data)) and not le.contains(-1, 1)


def test_every_out_of_bounds_read_is_a_parse_error():
    reader = ByteReader(b"\x00" * 8)
    for call in (lambda: reader.u8(8), lambda: reader.u16(7), lambda: reader.u32(5), lambda: reader.u64(1),
                 lambda: reader.s32(6), lambda: reader.bytes_at(4, 5), lambda: reader.u8(-1),
                 lambda: reader.bytes_at(0, -1), lambda: reader.cstring(9, 4)):
        with pytest.raises(ParseError):
            call()
    with pytest.raises(TypeError):
        reader.u8("1")  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        ByteReader("text")  # type: ignore[arg-type]


def test_cstring_needs_a_terminator_within_the_limit():
    reader = ByteReader(b"abc\x00def")
    assert reader.cstring(0, 16) == b"abc" and reader.cstring(3, 1) == b""
    with pytest.raises(ParseError):
        reader.cstring(4, 16)
    with pytest.raises(ParseError):
        reader.cstring(0, 2)


def test_multidimensional_views_are_flattened():
    data = memoryview(bytes(range(8))).cast("H")
    assert ByteReader(data).u8(1) == 1


def test_integer_arrays():
    data = bytes.fromhex("01000000ffffffff0000000000000080")
    assert u32_array(data, 0, 2, False) == [1, 0xFFFFFFFF]
    assert u32_array(data, 0, 2, False, signed=True) == [1, -1]
    assert int_array(data, 0, 2, 4, True) == [0x01000000, 0xFFFFFFFF]
    assert int_array(data, 8, 1, 8, False) == [0x8000000000000000]
    assert int_array(data, 8, 1, 8, False, signed=True) == [-(1 << 63)]
    assert int_array(data, 0, 2, 2, False) == [1, 0]
    assert int_array(ByteReader(data), 0, 1, 4, False) == [1]
    with pytest.raises(ParseError):
        int_array(data, 12, 2, 4, False)
    with pytest.raises(ValueError):
        int_array(data, 0, 1, 3, False)


def test_alignment_helpers():
    assert align_up(0, 8) == 0 and align_up(1, 8) == 8 and align_up(8, 8) == 8 and align_down(15, 8) == 8
    with pytest.raises(ValueError):
        align_up(1, 0)
    with pytest.raises(ValueError):
        align_down(1, -4)


def test_find_iter_finds_hits_across_window_boundaries_exactly_once():
    needle = b"NEEDLE"
    window = 64
    data = bytearray(1000)
    spots = [0, 61, 62, 63, 64, 120, 127, 128 - len(needle), 994]
    for spot in spots:
        data[spot:spot + len(needle)] = needle
    data = bytes(data)
    found = list(find_iter(data, needle, window=window))
    expected = sorted(i for i in range(len(data)) if data.startswith(needle, i))
    assert found == expected
    assert list(find_iter(data, needle, 100, 400, window=window)) == [i for i in expected if 100 <= i <= 400 - 6]
    assert list(find_iter(data, needle, window=window, limit=2)) == expected[:2]
    assert list(find_iter(memoryview(data), needle, window=window)) == expected
    assert list(find_iter(memoryview(data)[10:], needle)) == [i - 10 for i in expected if i >= 10]
    assert list(find_iter(data, needle, 5000)) == []
    with pytest.raises(ValueError):
        list(find_iter(data, b""))
    with pytest.raises(ValueError):
        list(find_iter(data, needle, window=0))


def test_find_iter_polls_cancellation_per_window():
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 2

    with pytest.raises(AnalysisCancelled):
        list(find_iter(bytes(1000), b"x", window=100, should_cancel=cancel))
    assert len(calls) == 3


def test_poll_and_ticker():
    poll(None)
    poll(lambda: False)
    with pytest.raises(AnalysisCancelled):
        poll(lambda: True)
    ticks = []
    ticker = Ticker(lambda: ticks.append(1) or len(ticks) > 1, every=3)
    for _ in range(5):
        ticker.tick()
    assert len(ticks) == 1
    with pytest.raises(AnalysisCancelled):
        for _ in range(3):
            ticker.tick()
    with pytest.raises(ValueError):
        Ticker(None, every=0)


def test_work_budget_runs_out_with_a_limit_error_and_polls():
    budget = WorkBudget(10, "the test search")
    budget.spend(4)
    budget.spend(6)
    assert budget.left == 0
    with pytest.raises(LimitError, match="the test search needs more work"):
        budget.spend()
    with pytest.raises(ValueError):
        WorkBudget(0, "nothing")
    calls = []

    def cancel():
        calls.append(1)
        return len(calls) > 2

    polled = WorkBudget(10 * POLL_EVERY, "polled", cancel)
    with pytest.raises(AnalysisCancelled):
        for _ in range(10 * POLL_EVERY):
            polled.spend()
    assert len(calls) == 3
