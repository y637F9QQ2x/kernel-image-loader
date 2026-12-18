from __future__ import annotations

import dataclasses

import pytest

from kernel_image_loader.core.model import (Analysis, ArchHint, Banner, KallsymsLayout, KernelPayload, Layer, LoadPlan,
                                            PlannedRegion)


def layout(**changes):
    base = dict(big_endian=False, count=3, token_table=0x100, token_table_end=0x180, token_index=0x180,
                num_syms=0x10, num_syms_width=4, names=0x18, names_end=0x40, markers=0x40, marker_width=4,
                marker_count=1, pointer_size=8, address_mode="relative", addresses=0x380, relative_base_offset=0x390,
                relative_base=0xFFFFFFFF81000000, order="names-first", big_names=False, seqs=None,
                identity_tokens=False)
    base.update(changes)
    return KallsymsLayout(**base)


def test_records_are_frozen_and_slotted():
    layer = Layer("gzip", 0x10, 0x20, "note")
    with pytest.raises(dataclasses.FrozenInstanceError):
        layer.kind = "xz"  # type: ignore[misc]
    assert not hasattr(layer, "__dict__")
    assert ArchHint().source == "none" and ArchHint().machine is None


def test_payload_description():
    payload = KernelPayload(b"", (Layer("input", 0, 10), Layer("gzip", 0x42CC, 9)), ArchHint())
    assert payload.description == "input@0x0 > gzip@0x42cc"
    assert KernelPayload(b"", (), ArchHint()).description == "input"


def test_layout_description_names_every_feature():
    text = layout(big_names=True, seqs=0x400, identity_tokens=True).describe()
    for part in ("3 symbols", "64-bit little-endian", "names-first", "relative addresses", "4-byte markers",
                 "relative base 0xffffffff81000000", "2-byte name lengths", "kallsyms_seqs_of_names",
                 "identity token table"):
        assert part in text
    assert "relative base" not in layout(relative_base=None, big_endian=True).describe()
    assert "big-endian" in layout(big_endian=True).describe()


def test_region_end_and_plan_lookups():
    region = PlannedRegion("text", 0x1000, 0, 0x100, 0x50, True, False, True, "code")
    assert region.end == 0x1150
    plan = LoadPlan(None, "none", None, None, 8, False, 0, "assumed", (region,), (), (), (("pfx", 2),),
                    (("functions", 7),), None, (), ())
    assert plan.count("functions") == 7 and plan.count("missing") == 0
    assert plan.skipped_count("pfx") == 2 and plan.skipped_count("other") == 0
    assert not Analysis(0, "", None, None, None).found


def test_new_fields_default_for_older_callers():
    assert Banner(0, 1, "Linux version 1", "1").size == 0  # no NUL known: the adapter falls back to the text
    assert Banner(0, 1, "Linux version 1", "1", 17).size == 17
    assert KernelPayload(b"", (), ArchHint()).container == ""
    assert KernelPayload(b"", (), ArchHint(), container="riscv-image").container == "riscv-image"
