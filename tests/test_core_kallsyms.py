from __future__ import annotations

import itertools
import random
import struct
import weakref

import pytest

from kernel_image_loader.core import kallsyms as ks
from kernel_image_loader.core.errors import AnalysisCancelled, LimitError, ParseError
from kernel_image_loader.core.kallsyms import (DIGIT_ANCHOR, LETTER_ANCHOR, decode_names, find_kallsyms,
                                               find_token_tables, token_table_at)

from kernelfixtures import LAYOUTS, NAMES_FIRST_LAYOUTS, Spec, build_block, kernel_image, scrambled

MATRIX = [Spec(layout=layout, ptr=ptr, big=big, marker_width=width, num_syms_width=ptr if layout == "absolute" else 4)
          for layout, ptr, big, width in itertools.product(LAYOUTS, (8, 4), (False, True), (4, 8))
          if not (ptr == 4 and width == 8)]
MODES = {"absolute": "absolute", "relative": "relative", "percpu": "relative-percpu", "seqs": "relative",
         "names-first": "relative", "nf-percpu": "relative-percpu", "anchored": "offsets-anchored",
         "place-relative": "place-relative"}


def triples(kallsyms):
    return sorted((e.name, e.type, e.address) for e in kallsyms.symbols if e.valid)


def spec_id(spec):
    return f"{spec.layout}-{8 * spec.ptr}-{'be' if spec.big else 'le'}-m{spec.marker_width}"


@pytest.mark.parametrize("spec", MATRIX, ids=spec_id)
def test_layout_matrix_round_trips_every_symbol(spec):
    image = kernel_image(spec)
    result = find_kallsyms(image.data)
    layout = result.layout
    assert layout.count == len(image.symbols) and result.invalid_names == 0 and not result.warnings
    assert (layout.big_endian, layout.pointer_size, layout.marker_width) == (spec.big, spec.ptr, spec.marker_width)
    assert layout.address_mode == MODES[spec.layout]
    assert layout.order == ("names-first" if spec.layout in NAMES_FIRST_LAYOUTS else "addresses-first")
    tables = image.tables
    assert (layout.token_table, layout.token_index, layout.names, layout.markers) == (
        tables["kallsyms_token_table"], tables["kallsyms_token_index"], tables["kallsyms_names"],
        tables["kallsyms_markers"])
    assert layout.num_syms in (tables["kallsyms_num_syms"], tables["kallsyms_num_syms"] + 4)
    assert layout.addresses == tables.get("kallsyms_addresses", tables.get("kallsyms_offsets"))
    assert layout.relative_base_offset == tables.get("kallsyms_relative_base")
    assert layout.relative_base == image.relative_base
    assert layout.seqs == tables.get("kallsyms_seqs_of_names")
    assert layout.marker_count == -(-len(image.symbols) // 256)
    if spec.layout in ("anchored", "place-relative"):  # offsets from the lowest address, or payload offsets
        rebased = sorted((e.name, e.type, e.address + image.base) for e in result.symbols)
        assert rebased == sorted(image.symbols)
    else:
        assert triples(result) == sorted(image.symbols)


def test_symbols_are_in_table_order_with_indexes():
    result = find_kallsyms(kernel_image(Spec()).data)
    assert [e.index for e in result.symbols] == list(range(len(result.symbols)))
    addresses = [e.address for e in result.symbols]
    assert addresses == sorted(addresses)


def test_big_names_identity_tokens_and_hints():
    big = find_kallsyms(kernel_image(Spec(big_names=True)).data, pointer_size_hint=8, big_endian_hint=False)
    assert big.layout.big_names and any(len(e.name) > 127 for e in big.symbols)
    assert triples(big) == sorted(kernel_image(Spec(big_names=True)).symbols)
    identity = find_kallsyms(kernel_image(Spec(identity=True, ptr=4, big=True, layout="relative")).data,
                             big_endian_hint=True)
    assert identity.layout.identity_tokens and not identity.layout.big_names


def test_letter_anchor_is_the_fallback():
    image = kernel_image(Spec(drop_digit="7"))
    assert DIGIT_ANCHOR not in image.data and LETTER_ANCHOR in image.data
    assert triples(find_kallsyms(image.data)) == sorted(image.symbols)


def test_token_zero_absorbs_preceding_bytes_and_padding_is_skipped():
    image = kernel_image(Spec(big=True, marker_width=8))
    table = image.tables["kallsyms_token_table"]
    assert image.data[table - 1] != 0  # no NUL in front of token 0: its length is found from the token index
    found = token_table_at(image.data, image.data.index(DIGIT_ANCHOR, table), 0x30)
    assert found is not None and found.start == table and found.big_endian
    padded = kernel_image(Spec(marker_width=4))
    layout = find_kallsyms(padded.data).layout
    assert layout.markers + 4 * layout.marker_count != layout.token_table  # 4 bytes of padding in between


def test_token_table_at_rejects_what_is_not_a_table():
    image = kernel_image(Spec())
    anchor = image.data.index(DIGIT_ANCHOR)
    assert token_table_at(image.data[:anchor + 40], anchor, 0x30) is None  # no room for the rest
    broken = bytearray(image.data)
    index = image.tables["kallsyms_token_index"]
    broken[index + 20] ^= 0xFF
    assert token_table_at(bytes(broken), anchor, 0x30) is None
    assert token_table_at(DIGIT_ANCHOR + bytes(600), 0, 0x30) is None  # nothing in front of the anchor
    assert token_table_at(b"x" * 300 + DIGIT_ANCHOR + bytes(600), 300, 0x30) is None
    assert token_table_at(b"\x01" * 300 + DIGIT_ANCHOR, 300, 0x30) is None


def test_find_token_tables_lists_confirmed_tables_once():
    image = kernel_image(Spec())
    noise = (DIGIT_ANCHOR + b"\xff") * 30
    tables = find_token_tables(noise + image.data)
    assert [t.start for t in tables] == [image.tables["kallsyms_token_table"] + len(noise)]
    assert find_token_tables(b"\x00" * 4096) == []


def test_seqs_between_markers_and_token_table():
    for spec in (Spec(layout="seqs"), Spec(layout="seqs", ptr=4, big=True), Spec(layout="seqs", marker_width=8),
                 Spec(layout="seqs", filler=False, functions=40)):
        image = kernel_image(spec)
        layout = find_kallsyms(image.data).layout
        assert layout.seqs == image.tables["kallsyms_seqs_of_names"] and layout.order == "addresses-first"


def test_small_tables_with_a_single_marker():
    for layout_name in ("names-first", "relative", "absolute"):
        spec = Spec(layout=layout_name, filler=False, functions=40,
                    num_syms_width=8 if layout_name == "absolute" else 4)
        image = kernel_image(spec)
        result = find_kallsyms(image.data)
        assert result.layout.marker_count == 1 and triples(result) == sorted(image.symbols)


def test_without_table_symbols_the_reading_still_works():
    image = kernel_image(Spec(table_symbols=False, layout="percpu"))
    result = find_kallsyms(image.data)
    assert result.layout.address_mode == "relative-percpu" and triples(result) == sorted(image.symbols)


def test_pointer_size_hint_breaks_ties():
    image = kernel_image(Spec(layout="anchored", table_symbols=False))
    assert find_kallsyms(image.data, pointer_size_hint=4).layout.pointer_size == 4
    assert find_kallsyms(image.data, pointer_size_hint=8).layout.pointer_size == 8
    with pytest.raises(ValueError):
        find_kallsyms(image.data, pointer_size_hint=2)


def test_out_of_order_addresses_are_tolerated_with_a_warning():
    image = kernel_image(Spec(layout="absolute", num_syms_width=8, table_symbols=False))
    data = bytearray(image.data)
    start = image.tables["kallsyms_addresses"]
    first, second = data[start + 80:start + 88], data[start + 88:start + 96]
    data[start + 80:start + 88], data[start + 88:start + 96] = second, first
    result = find_kallsyms(bytes(data))
    assert result.out_of_order == 1 and "out of order" in result.warnings[0]


def test_invalid_names_are_counted_and_flagged():
    image = kernel_image(Spec(big_names=True, hostile=True))
    result = find_kallsyms(image.data)
    invalid = [e for e in result.symbols if not e.valid]
    assert result.invalid_names == len(invalid) == 4 and "not printable ASCII" in result.warnings[0]
    assert {e.name for e in result.symbols if e.valid} >= {"hostile`tick", "pipe|name", "k" * 1024}
    assert any(e.name.startswith("bad\\n") or "\\x" in e.name or e.name == "bad\nnewline" for e in invalid)


def test_the_largest_of_several_tables_is_used():
    small = kernel_image(Spec(filler=False, functions=40))
    large = kernel_image(Spec())
    result = find_kallsyms(small.data + bytes(64) + large.data)
    assert result.layout.count == len(large.symbols)
    assert any("other kallsyms tables" in w for w in result.warnings)


def test_reasons_when_nothing_decodes():
    with pytest.raises(ParseError, match="no kallsyms table$"):
        find_kallsyms(bytes(5000))
    image = kernel_image(Spec())
    no_markers = bytearray(image.data)
    markers = image.tables["kallsyms_markers"]
    no_markers[markers:markers + 20] = b"\xff" * 20
    with pytest.raises(ParseError, match="no kallsyms names and markers"):
        find_kallsyms(bytes(no_markers))
    no_addresses = bytearray(image.data)
    offsets = image.tables["kallsyms_offsets"]
    no_addresses[offsets:offsets + 4 * 600] = bytes(range(256)) * 9 + bytes(96)
    with pytest.raises(ParseError, match="no sorted address table"):
        find_kallsyms(bytes(no_addresses))
    with pytest.raises(ParseError):
        find_kallsyms(bytearray(b"plain"))


def test_progress_and_cancellation():
    image = kernel_image(Spec())
    steps = []
    find_kallsyms(image.data, progress=steps.append)
    assert steps[0] == "Searching for the kallsyms token table" and any("Decoding kallsyms" in s for s in steps)
    with pytest.raises(AnalysisCancelled):
        find_kallsyms(image.data, should_cancel=lambda: True)


def test_decode_names_bounds():
    tokens = tuple(bytes([n]) for n in range(256))
    assert decode_names(b"\x02Tf\x03tab", 0, 2, tokens)[0] == [("T", "f", True), ("t", "ab", True)]
    assert decode_names(b"\x01T", 0, 1, tokens) == ([("T", "", False)], 1)
    assert decode_names(b"\x02\x01x", 0, 1, tokens)[1] == 1
    with pytest.raises(ParseError):
        decode_names(b"\x05Tab", 0, 1, tokens)
    with pytest.raises(ParseError):
        decode_names(b"\x81", 0, 1, tokens)
    with pytest.raises(ParseError):
        decode_names(b"\x01T", 0, 2, tokens)
    with pytest.raises(ParseError):
        decode_names(b"\x01T", -1, 1, tokens)
    with pytest.raises(ValueError):
        decode_names(b"\x01T", 0, 1, tokens[:10])


def test_decode_names_caps_the_expanded_size(monkeypatch):
    monkeypatch.setattr(ks, "MAX_NAME_BYTES", 10)
    tokens = tuple(bytes([n]) * 4 for n in range(256))
    with pytest.raises(LimitError):
        decode_names(b"\x03TTT", 0, 1, tokens)


def test_block_builder_refuses_long_names_without_big_names():
    with pytest.raises(ValueError):
        build_block([(scrambled(400), "T", 0x1000)], Spec())


def test_markers_walk_rejects_implausible_groups():
    reader = ks.ByteReader(struct.pack("<4I", 0, 100, 5000, 9000) + b"T")
    assert ks._markers_before(reader, 16, 4) is None  # 100 bytes is too small for 256 names
    reader = ks.ByteReader(struct.pack("<3I", 0, 600, 1300))
    found = ks._markers_before(reader, 12, 4)
    assert found is not None and found.values == (0, 600, 1300) and found.start == 0
    assert ks._markers_before(ks.ByteReader(struct.pack("<2I", 7, 600)), 8, 4) is None


def test_token_index_after_zero_padding_and_a_long_token_zero():
    image = kernel_image(Spec())
    table, index = image.tables["kallsyms_token_table"], image.tables["kallsyms_token_index"]
    head = image.data[:table]
    tokens = image.data[table:index]
    padded = head + tokens.rstrip(b"\x00") + b"\x00" + bytes(1000) + image.data[index:index + 512]
    found = token_table_at(padded, padded.index(DIGIT_ANCHOR, table), 0x30)
    assert found is not None and found.index == table + len(tokens.rstrip(b"\x00")) + 1 + 1000
    tokens = [b"A" * 255] + [bytes([n]) for n in range(1, 256)]  # the longest possible token 0
    blob = b"\x00" + b"".join(token + b"\x00" for token in tokens)
    index, position = [], 1
    for token in tokens:
        index.append(position - 1)
        position += len(token) + 1
    for big_endian in (False, True):
        packed = b"".join(value.to_bytes(2, "big" if big_endian else "little") for value in index)
        data = blob + bytes(6) + packed + bytes(16)
        found = token_table_at(data, data.index(DIGIT_ANCHOR), 0x30)
        assert found is not None and found.tokens[0] == b"A" * 255 and found.big_endian == big_endian
        assert found.start == 1 and found.index == len(blob) + 6


def test_the_search_budget_stops_hostile_input(monkeypatch):
    image = kernel_image(Spec())
    monkeypatch.setattr(ks, "MAX_WORK", 100)
    with pytest.raises(ParseError, match="needs more work"):
        find_kallsyms(image.data)
    monkeypatch.setattr(ks, "MAX_WORK", 10 ** 7)
    assert find_kallsyms(image.data).layout.count == len(image.symbols)


def test_only_the_first_tables_are_decoded(monkeypatch):
    small = kernel_image(Spec(filler=False, functions=40))
    large = kernel_image(Spec())
    monkeypatch.setattr(ks, "MAX_TABLES", 1)
    result = find_kallsyms(small.data + bytes(64) + large.data)
    assert result.layout.count == len(small.symbols)
    assert "2 token tables were found; only the first 1 are decoded" in result.warnings  # the larger one is dropped
    with pytest.raises(ParseError, match="only the first 1 are decoded"):
        find_kallsyms(bytes(5000) + small.data[small.tables["kallsyms_token_table"]:] + bytes(64) + large.data)
    monkeypatch.setattr(ks, "MAX_TABLES", 64)
    assert not any("not decoded" in w or "only the first" in w
                   for w in find_kallsyms(small.data + bytes(64) + large.data).warnings)


def test_a_budget_stop_after_one_table_decodes_is_reported(monkeypatch):
    small = kernel_image(Spec(filler=False, functions=40))
    large = kernel_image(Spec())
    real = ks._from_table
    calls = []

    def limited(*args, **kwargs):
        calls.append(1)
        if len(calls) > 1:
            raise LimitError("the kallsyms search needs more work than allowed")
        return real(*args, **kwargs)

    monkeypatch.setattr(ks, "_from_table", limited)
    result = find_kallsyms(small.data + bytes(64) + large.data)
    assert result.layout.count == len(small.symbols)
    assert any(w.startswith("at least 1 token tables were not decoded") and "more work" in w for w in result.warnings)


def test_the_anchor_hit_cap_is_reported(monkeypatch):
    small = kernel_image(Spec(filler=False, functions=40))
    large = kernel_image(Spec())
    monkeypatch.setattr(ks, "MAX_ANCHOR_HITS", 1)
    data = small.data + bytes(64) + large.data
    result = find_kallsyms(data)
    assert result.layout.count == len(small.symbols)  # the larger table's anchor is past the cap
    second = len(small.data) + 64 + large.data.index(DIGIT_ANCHOR)
    assert (f"more than 1 digit anchors of a token table were found; only the first 1 are looked at (the next is "
            f"at {second:#x})") in result.warnings
    noise = (DIGIT_ANCHOR + b"\xff") * 3
    notes = []
    tables = find_token_tables(noise + large.data, notes=notes)  # the letter anchor finds the table instead
    assert [t.start for t in tables] == [large.tables["kallsyms_token_table"] + len(noise)]
    assert len(notes) == 1 and notes[0].startswith("more than 1 digit anchors")
    monkeypatch.setattr(ks, "MAX_ANCHOR_HITS", 4096)
    notes = []
    assert len(find_token_tables(data, notes=notes)) == 2 and notes == []
    assert not any("anchors" in w for w in find_kallsyms(large.data).warnings)


@pytest.mark.parametrize("big", [False, True])
def test_place_relative_offsets_of_7_0_are_payload_offsets(big):
    spec = Spec(layout="place-relative", big=big, prefix=0x40)
    image = kernel_image(spec)
    result = find_kallsyms(image.data)
    assert result.layout.address_mode == "place-relative" and result.layout.relative_base is None
    assert result.layout.relative_base_offset is None and result.layout.seqs is not None
    offsets = {e.name: e.address for e in result.symbols}
    assert offsets["kallsyms_token_table"] == image.tables["kallsyms_token_table"]  # a payload offset, exactly
    assert offsets["_text"] == 0x40 and offsets["linux_banner"] == image.banner_offset
    assert "relative base" not in result.layout.describe()


def test_names_first_absolute_percpu_of_6_4_to_6_14():
    image = kernel_image(Spec(layout="nf-percpu"))
    result = find_kallsyms(image.data)
    assert (result.layout.address_mode, result.layout.order) == ("relative-percpu", "names-first")
    percpu = [e for e in result.symbols if e.name.startswith("percpu_")]
    assert len(percpu) == 6 and {e.type for e in percpu} == {"A"} and percpu[0].address == 0


def test_only_the_largest_decoded_table_is_kept(monkeypatch):
    small = kernel_image(Spec(filler=False, functions=40))
    large = kernel_image(Spec())
    data = small.data + bytes(64) + large.data + bytes(64) + large.data + bytes(64) + small.data
    starts = [small.tables["kallsyms_token_table"]]
    starts.append(len(small.data) + 64 + large.tables["kallsyms_token_table"])
    starts.append(starts[1] + len(large.data) + 64)
    starts.append(len(small.data) + 2 * len(large.data) + 192 + small.tables["kallsyms_token_table"])

    class Tracked(ks.Kallsyms):  # without __slots__: can be referenced weakly
        pass

    refs = []
    alive = []
    real = ks._from_table

    def tracked(*args, **kwargs):
        alive.append(sum(ref() is not None for ref in refs))  # decoded tables still held when the next is decoded
        result = real(*args, **kwargs)
        copy = Tracked(result.layout, result.symbols, result.out_of_order, result.invalid_names, result.warnings)
        refs.append(weakref.ref(copy))
        return copy

    monkeypatch.setattr(ks, "_from_table", tracked)
    result = find_kallsyms(data)
    assert len(alive) == 4 and max(alive) <= 1  # at most one decoded table is held at a time
    assert result.layout.token_table == starts[1] and result.layout.count == len(large.symbols)
    assert result.warnings[-1] == (f"other kallsyms tables were found ({len(small.symbols)} at {starts[0]:#x}, "
                                   f"{len(large.symbols)} at {starts[2]:#x}, {len(small.symbols)} at "
                                   f"{starts[3]:#x}); the largest is used")


def test_name_decoding_and_address_reading_are_charged_before_they_run(monkeypatch):
    image = kernel_image(Spec())
    events = []
    spend = ks.WorkBudget.spend
    monkeypatch.setattr(ks.WorkBudget, "spend", lambda self, units=1: (events.append(units), spend(self, units))[1])
    for name in ("_validate_names", "decode_names", "_address_candidates"):
        real = getattr(ks, name)
        monkeypatch.setattr(ks, name, lambda *args, _real=real, _name=name, **kwargs: (
            events.append(_name), _real(*args, **kwargs))[1])
    result = find_kallsyms(image.data)
    count = result.layout.count
    for step in ("decode_names", "_address_candidates"):
        before = events[:events.index(step)]
        since = before[len(before) - before[::-1].index("_validate_names" if step == "decode_names"
                                                        else "decode_names"):]
        assert sum(units for units in since if isinstance(units, int)) >= count // 8, step


def test_7_0_place_relative_pointer_size_comes_from_hints_not_alignment():
    # A 64-bit kernel whose 7.0 tables are only 4-byte aligned: byte for byte the same as a 32-bit one.
    image = kernel_image(Spec(layout="place-relative", ptr=4, base=0xFFFFFFFF80000000, table_symbols=False))
    assert find_kallsyms(image.data, machine_hint="riscv").layout.pointer_size == 8
    assert find_kallsyms(image.data, machine_hint="riscv", pointer_size_hint=4).layout.pointer_size == 4
    assert find_kallsyms(image.data, machine_hint="mips").layout.pointer_size == 4  # relocatable 32-bit kernels
    assert find_kallsyms(image.data).layout.pointer_size == 4  # nothing known: the table alignment breaks the tie
    eight = kernel_image(Spec(layout="place-relative", table_symbols=False))
    assert find_kallsyms(eight.data, machine_hint="riscv").layout.pointer_size == 8
    assert find_kallsyms(eight.data, pointer_size_hint=4).layout.pointer_size == 4


@pytest.mark.parametrize("big", [False, True])
@pytest.mark.parametrize("table_symbols", [False, True])
@pytest.mark.parametrize("base", [0x40008000, 0xC0008000])
def test_7_0_absolute_offsets_of_32_bit_kernels(base, table_symbols, big):
    image = kernel_image(Spec(layout="abs-offsets", ptr=4, base=base, big=big, table_symbols=table_symbols))
    result = find_kallsyms(image.data)
    layout = result.layout
    assert (layout.address_mode, layout.pointer_size, layout.order) == ("offsets-absolute", 4, "names-first")
    assert layout.addresses == image.tables["kallsyms_offsets"] and layout.relative_base_offset is None
    assert layout.seqs == image.tables["kallsyms_seqs_of_names"] and not result.warnings
    assert triples(result) == sorted(image.symbols)  # the exact addresses, not offsets from an unknown base
    assert "offsets-absolute addresses" in layout.describe()


def test_offsets_from_the_first_symbol_stay_anchored():
    image = kernel_image(Spec(layout="anchored", ptr=4, table_symbols=False))
    result = find_kallsyms(image.data)
    assert result.layout.address_mode == "offsets-anchored" and result.symbols[0].address == 0


def test_words_in_range_matches_a_plain_scan():
    rng = random.Random(4)
    for big in (False, True):
        values = [rng.choice((0, 1, 255, 256, 257, 511, 512, 700, 0xFFFFFFFF, rng.randrange(1 << 32)))
                  for _ in range(3000)]
        raw = struct.pack((">" if big else "<") + f"{len(values)}I", *values) + b"\x01\x02"
        for low, high in ((1, 256), (257, 512), (300, 300), (0, 0)):
            assert ks._words_in_range(raw, low, high, big) == [i for i, v in enumerate(values) if low <= v <= high]
    assert ks._words_in_range(b"\x01\x00", 1, 1, False) == [] and ks._words_in_range(raw, 5, 4, False) == []
    assert ks._words_in_range(raw, 0, 1 << 32, False) == []


def test_marker_chains_read_to_the_end_of_the_data():
    chain = struct.pack("<6I", 0, 600, 1200, 1800, 2400, 3000)
    budget = ks.WorkBudget(1000, "test")
    chains = {}
    assert ks._chain_length(ks.ByteReader(chain), 0, 4, chains, budget) == 6 and not chains  # short: not kept
    size = ks.CACHED_CHAIN + 4
    long_chain = struct.pack(f"<{size}I", *(600 * k for k in range(size)))  # it runs to the end of the data
    assert ks._chain_length(ks.ByteReader(long_chain), 0, 4, chains, budget) == size
    assert chains == {(0, 4, False): size}
    assert ks._chain_length(ks.ByteReader(b""), 0, 4, chains, budget) == size  # remembered, not read again
    assert budget.left == 1000 - 6 - size  # every marker read was charged, the remembered one not again
