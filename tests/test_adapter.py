from __future__ import annotations

import dataclasses

import binaryninja as bn
import pytest

from kernel_image_loader import bn_adapter as adapter
from kernel_image_loader.core.errors import AnalysisCancelled
from kernel_image_loader.core.model import PlannedSymbol
from kernel_image_loader.core.pipeline import AnalyzeOptions, analyze
from kernel_image_loader.core.report import COMMENT_PREFIX

from bnviews import elf_view, mapped_view, pe_view, raw_view
from kernelfixtures import BANNER, Spec, bzimage, compress, elf_kernel, kernel_image, zstd_decode


def analysis_for(view, override=None):
    data = adapter.read_source(view)
    return analyze(data, AnalyzeOptions(platform_override=override, view=adapter.view_facts(view)), adapter.decoders())


def func_name(image):
    return next(n for n, t, _a in image.symbols if t == "T" and n.startswith("alpha"))


def test_mapped_view_at_another_base_gets_the_kernel_at_its_link_address():
    image = kernel_image(Spec(header="arm64"))
    view = mapped_view(image.data, platform="linux-aarch64")
    analysis = analysis_for(view)
    assert adapter.check_view(view, analysis.plan) is None and adapter.conflict(view, analysis) is None
    summary = adapter.apply_analysis(view, analysis)
    assert summary.errors == 0 and not summary.already_mapped and summary.regions_added == 5
    regions = view.memory_map.regions
    assert {r.name for r in regions} == {"kernel-image-loader:" + n for n in ("text", "rodata", "init", "data", "bss")}
    text = view.memory_map.get_region("kernel-image-loader:text")
    assert text.start == image.base and text.data == image.data[:text.length]
    flags = bn.SegmentFlag
    assert text.flags & flags.SegmentExecutable and text.flags & flags.SegmentContainsCode
    assert not text.flags & flags.SegmentWritable
    bss = view.memory_map.get_region("kernel-image-loader:bss")
    assert bss.data is None and bss.length == 0x1000 and bss.flags & flags.SegmentWritable
    assert view.read(image.base + 0x5000, 13) == b"Linux version"
    assert view.get_section_by_name("kernel:text").semantics == bn.SectionSemantics.ReadOnlyCodeSectionSemantics
    assert view.get_section_by_name("kernel:data").semantics == bn.SectionSemantics.ReadWriteDataSectionSemantics
    func = func_name(image)
    address = image.address_of(func)
    assert view.get_function_at(address).platform.name == "linux-aarch64"
    assert view.get_symbol_at(address).name == func and view.get_symbol_at(address).type == bn.SymbolType.FunctionSymbol
    pfx = next(a for n, _t, a in image.symbols if n.startswith("__pfx_"))
    assert view.get_function_at(pfx) is None and view.get_symbol_at(pfx) is None
    assert view.get_function_at(image.address_of("_etext")) is None
    var = next(n for n, _t, _a in image.symbols if n.startswith("var_"))
    assert view.get_symbol_at(image.address_of(var)).type == bn.SymbolType.DataSymbol
    head = view.get_comment_at(image.base)
    assert f"{COMMENT_PREFIX} also named" in head and "_text" in head and "kernel loaded at" in head
    assert str(view.get_data_var_at(image.base + 0x5000).type).startswith("char[")
    index = view.get_data_var_at(image.address_of("kallsyms_token_index")).type
    assert index.count == 256 and index.element.width == 2
    offsets = view.get_data_var_at(image.address_of("kallsyms_offsets")).type
    assert offsets.element.signed and offsets.count == len(image.symbols)
    state = adapter.stored_state(view)
    assert state["format"] == "kernel-image-loader-state" and state["kallsyms"]["count"] == len(image.symbols)
    assert view.undo_groups == 1 and view.bulk_blocks == 1 and view.analysis_updates == 1
    assert view.platform.name == "linux-aarch64" and not summary.platform_set
    rows = dict(summary.rows())
    assert rows["Memory regions added"] == "5" and rows["Functions created"] == str(summary.functions_created)


def test_second_run_changes_nothing():
    image = kernel_image(Spec(header="arm64"))
    view = mapped_view(image.data, platform="linux-aarch64")
    adapter.apply_analysis(view, analysis_for(view))
    before = view.state()
    mutations = len(view.mutations)
    again = adapter.apply_analysis(view, analysis_for(view))
    assert again.already_mapped and again.regions_added == 0 and again.functions_created == 0
    assert again.symbols_defined == 0 and again.names_kept == 0 and again.comments == 0 and again.data_typed == 0
    assert again.functions_existing > 600
    after = view.state()
    assert after[:4] + after[5:] == before[:4] + before[5:] and len(view.mutations) == mutations
    assert adapter.stored_state(view)["applied"]["Symbols defined"] == "0"  # the summary of the last run


def test_elf_view_already_maps_the_kernel():
    elf, image = elf_kernel(Spec())
    view = elf_view(elf)
    analysis = analysis_for(view)
    assert adapter.already_mapped(view, analysis)
    summary = adapter.apply_analysis(view, analysis)
    assert summary.already_mapped and summary.regions_added == 0 and summary.sections_added == 0
    assert not view.memory_map.regions
    assert view.get_symbol_at(image.address_of(func_name(image))).name == func_name(image)


def test_pe_view_of_a_bzimage():
    elf, image = elf_kernel(Spec())
    view = pe_view(bzimage(compress("gzip", elf)))
    analysis = analysis_for(view)
    assert analysis.plan.platform == "linux-x86_64"
    assert adapter.check_view(view, analysis.plan) is None and adapter.conflict(view, analysis) is None
    summary = adapter.apply_analysis(view, analysis)
    assert summary.regions_added == 2 and view.platform.name == "efi-x86_64"
    assert view.get_function_at(image.address_of(func_name(image))).platform.name == "linux-x86_64"
    assert view.get_section_by_name("kernel:.text") is not None


def test_percpu_region_overlapping_the_view_is_skipped():
    elf, image = elf_kernel(Spec(layout="percpu"), "x86_64", True)
    view = pe_view(bzimage(compress("gzip", elf)), start=0)
    analysis = analysis_for(view)
    assert adapter.conflict(view, analysis) is None  # only the per-CPU data overlaps the PE image
    summary = adapter.apply_analysis(view, analysis)
    assert summary.regions_overlapping == 1 and summary.regions_added == 2
    assert any("overlaps the view's own mapping" in t for _l, t, _g in bn.LOG)


def test_conflicting_mapping_is_refused():
    image = kernel_image(Spec(header="arm64"))
    packed = compress("gzip", image.data)
    view = mapped_view(packed, platform="linux-aarch64", start=image.base)
    analysis = analysis_for(view)
    assert "already maps other bytes" in adapter.conflict(view, analysis)
    assert adapter.conflict(view, analysis.__class__(0, "", None, None, None)) is None


def test_refusals():
    image = kernel_image(Spec(header="arm64"))
    plan = analysis_for(mapped_view(image.data, platform="linux-aarch64")).plan
    assert "Raw view" in adapter.check_view(raw_view(image.data), plan)
    small = mapped_view(image.data, platform="linux-armv7")
    assert "32-bit addresses" in adapter.check_view(small, plan)
    big = mapped_view(image.data, address_size=8, big=True)
    assert "big-endian" in adapter.check_view(big, plan)
    headerless = kernel_image(Spec(ptr=4, layout="anchored", table_symbols=False))
    view = mapped_view(headerless.data, address_size=4)
    no_platform = analysis_for(view).plan
    assert no_platform.platform is None and "no platform" in adapter.check_view(view, no_platform)
    bn.STATE["platforms"].pop("linux-aarch64")
    assert "not available" in adapter.check_view(mapped_view(image.data, address_size=8), plan)


def test_platform_override_thumb_and_no_functions():
    image = kernel_image(Spec(ptr=4, thumb=True, layout="relative"))
    view = mapped_view(image.data, address_size=4)
    analysis = analysis_for(view, override="linux-armv7")
    assert analysis.plan.thumb_platform == "linux-thumb2"
    summary = adapter.apply_analysis(view, analysis)
    assert summary.platform_set and view.platform.name == "linux-armv7"
    func = func_name(image)
    assert view.get_function_at(image.address_of(func)).platform.name == "linux-thumb2"  # even, as nm prints it
    plain = mapped_view(image.data, address_size=4)
    summary = adapter.apply_analysis(plain, analysis_for(plain, override="linux-armv7"),
                                     adapter.ApplyOptions(create_functions=False))
    assert summary.functions_created == 0 and not plain.functions and summary.symbols_defined > 600
    assert "Functions created" not in dict(summary.rows(adapter.ApplyOptions(create_functions=False)))
    bn.STATE["platforms"].pop("linux-thumb2")
    assert "Thumb-2" in adapter.check_view(view, analysis.plan)


def test_existing_names_data_types_and_comments_are_kept():
    image = kernel_image(Spec(header="arm64"))
    view = mapped_view(image.data, platform="linux-aarch64")
    func = func_name(image)
    address = image.address_of(func)
    view.define_user_symbol(bn.Symbol(bn.SymbolType.FunctionSymbol, address, "my_name"))
    banner = image.base + 0x5000
    view.define_user_data_var(banner, bn.Type.int(4))
    view.set_comment_at(image.base, f"my note\n{COMMENT_PREFIX} stale line")
    summary = adapter.apply_analysis(view, analysis_for(view))
    assert view.get_symbol_at(address).name == "my_name" and summary.names_kept >= 1
    assert str(view.get_data_var_at(banner).type) == "int32_t" and summary.data_kept == 1
    comment = view.get_comment_at(image.base)
    assert comment.startswith("my note\n") and "stale line" not in comment and comment.count(COMMENT_PREFIX) == 2
    assert adapter.merge_comment("", "x") == "x" and adapter.merge_comment(None, ["x", "y"]) == "x\ny"


def test_cancelling_mid_apply_reverts_everything():
    image = kernel_image(Spec(header="arm64"))
    for transaction in (True, False):
        view = mapped_view(image.data, platform="linux-aarch64")
        if not transaction:
            view.undoable_transaction = None  # an API without transactions: begin/commit/revert
        before = view.state()
        calls = []

        def cancelled():
            calls.append(1)
            return len(calls) > 12

        summary = adapter.apply_analysis(view, analysis_for(view), cancelled=cancelled)
        assert summary.cancelled and summary.reverted and view.state() == before
        assert any("every change of this run was undone" in t for _l, t, _g in bn.LOG)


def test_cancelling_without_any_undo_api_keeps_the_changes():
    image = kernel_image(Spec(header="arm64"))
    view = mapped_view(image.data, platform="linux-aarch64")
    view.undoable_transaction = None
    view.revert_undo_actions = None
    summary = adapter.apply_analysis(view, analysis_for(view), cancelled=lambda: bool(view.memory_map.regions))
    assert summary.cancelled and not summary.reverted and view.memory_map.regions
    assert any("use Undo" in t for _l, t, _g in bn.LOG)


def test_failures_are_counted_not_raised(monkeypatch):
    image = kernel_image(Spec(header="arm64"))
    view = mapped_view(image.data, platform="linux-aarch64")
    view.reject_regions = True
    monkeypatch.setattr(view, "create_user_function", lambda addr, plat=None: 1 / 0)
    monkeypatch.setattr(view, "set_comment_at", lambda addr, comment: 1 / 0)
    monkeypatch.setattr(view, "store_metadata", lambda key, md: 1 / 0)
    monkeypatch.setattr(view, "update_analysis", lambda: 1 / 0)
    summary = adapter.apply_analysis(view, analysis_for(view))
    assert summary.errors > adapter.MAX_LOGGED_ERRORS and summary.regions_added == 0
    warnings = [t for level, t, _g in bn.LOG if level == "warn"]
    assert sum("could not" in t or "did not add" in t for t in warnings) == adapter.MAX_LOGGED_ERRORS
    assert any("only the first" in t for t in warnings)


def test_more_edit_failures(monkeypatch):
    image = kernel_image(Spec(header="arm64"))
    view = mapped_view(image.data, platform="linux-aarch64")
    monkeypatch.setattr(view, "add_user_section", lambda *a, **k: 1 / 0)
    monkeypatch.setattr(view, "define_user_data_var", lambda *a, **k: 1 / 0)
    monkeypatch.setattr(view, "define_user_symbol", lambda sym: 1 / 0)
    real_add = view.memory_map.add_memory_region
    monkeypatch.setattr(bn.MemoryMap, "add_memory_region", lambda self, *a, **k: 1 / 0)
    summary = adapter.apply_analysis(view, analysis_for(view))
    assert summary.errors > 0 and summary.sections_added == 0 and summary.symbols_defined == 0
    assert callable(real_add)
    no_function = mapped_view(image.data, platform="linux-aarch64")
    monkeypatch.setattr(no_function, "create_user_function", lambda addr, plat=None: None)
    assert adapter.apply_analysis(no_function, analysis_for(no_function)).functions_created == 0


def test_apply_needs_a_plan_with_a_platform():
    with pytest.raises(ValueError):
        adapter.apply_analysis(mapped_view(b"x"), analyze(b"nothing"))


def test_read_source_prefers_the_raw_view_then_parents_then_the_view():
    data = bytes(range(256)) * 64
    view = mapped_view(data, start=0x1000)
    assert adapter.source_view(view) is view.file.raw and adapter.read_source(view) == data
    child = bn.BinaryView(b"child", parent_view=bn.BinaryView(b"mid", parent_view=raw_view(data)))
    assert adapter.read_source(child) == data
    alone = bn.BinaryView(b"only bytes")
    assert adapter.read_source(alone) == b"only bytes"

    class BrokenFile:
        @property
        def raw(self):
            raise RuntimeError("closed")

    broken = bn.BinaryView(b"fallback")
    broken.file = BrokenFile()
    assert adapter.read_source(broken) == b"fallback"
    with pytest.raises(adapter.SourceTooLarge):
        adapter.read_source(view, max_bytes=100)
    with pytest.raises(AnalysisCancelled):
        adapter.read_source(view, cancelled=lambda: True)
    steps = []
    big = mapped_view(bytes(9 << 20))
    assert len(adapter.read_source(big, progress=steps.append)) == 9 << 20 and len(steps) == 3


def test_short_reads_are_reported(monkeypatch):
    view = mapped_view(bytes(1000))
    monkeypatch.setattr(view.file.raw, "read", lambda addr, length: b"\x00" * 10)
    assert adapter.read_source(view) == b"\x00" * 10
    assert any("could be read" in t for _l, t, _g in bn.LOG)


def test_view_facts():
    facts = adapter.view_facts(mapped_view(b"x", platform="linux-mips"))
    assert facts.platform == "linux-mips" and facts.address_size == 4 and facts.big_endian
    assert adapter.view_facts(mapped_view(b"x")).platform is None


def test_transform_decoders():
    assert adapter.decoders() == {}
    bn.register_transform("Zstd", zstd_decode)
    bn.register_transform("XZ", lambda data: None)
    decoders = adapter.decoders()
    assert set(decoders) == {"zstd", "xz"}
    image = kernel_image(Spec(header="arm64"))
    frame = compress("zstd", image.data)
    assert decoders["zstd"](frame, 1 << 20) == image.data
    with pytest.raises(ValueError):
        decoders["xz"](b"anything", 10)
    view = mapped_view(frame, platform="linux-aarch64")
    assert analysis_for(view).found and bn.STATE["decoded"][0] == ("Zstd", len(frame))


def test_transform_lookup_failures_are_tolerated(monkeypatch):
    def broken(cls, name):
        raise RuntimeError("core not ready")

    monkeypatch.setattr(type(bn.Transform), "__getitem__", broken)
    assert adapter.decoders() == {} and any("not usable" in t for _l, t, _g in bn.LOG)


def test_already_mapped_handles_unreadable_views(monkeypatch):
    image = kernel_image(Spec(header="arm64"))
    view = mapped_view(image.data, platform="linux-aarch64")
    analysis = analysis_for(view)
    monkeypatch.setattr(view, "read", lambda addr, length: 1 / 0)
    assert not adapter.already_mapped(view, analysis)
    assert not adapter.already_mapped(view, analysis.__class__(0, "", None, None, None))


def test_stored_state_tolerates_missing_and_corrupt_metadata():
    view = mapped_view(b"x")
    assert adapter.stored_state(view) is None
    for value in ("text", {"format": "other", "version": 1}, {"format": "kernel-image-loader-state", "version": 99},
                  {"format": "kernel-image-loader-state", "version": True}, [1, 2]):
        view.store_metadata(adapter.METADATA_KEY, value)
        assert adapter.stored_state(view) is None
    view.store_metadata(adapter.METADATA_KEY, {"format": "kernel-image-loader-state", "version": 1})
    assert adapter.stored_state(view) == {"format": "kernel-image-loader-state", "version": 1}

    class NoMetadata:
        pass

    assert adapter.stored_state(NoMetadata()) is None
    broken = mapped_view(b"x")
    broken.query_metadata = lambda key: 1 / 0
    assert adapter.stored_state(broken) is None


def test_ui_helpers(monkeypatch):
    adapter.log("debug", "d")
    adapter.log("error", "e")
    assert bn.LOG[-1] == ("error", "e", "Kernel Image Loader")
    assert adapter.ui_enabled() is False
    monkeypatch.setattr(bn, "core_ui_enabled", lambda: 1 / 0)
    assert adapter.ui_enabled() is False
    adapter.show_message("t", "x", error=True)
    adapter.show_message("t", "y", warning=True)
    adapter.show_message("t", "z")
    assert [m[3] for m in bn.MESSAGES] == [bn.MessageBoxIcon.ErrorIcon, bn.MessageBoxIcon.WarningIcon,
                                           bn.MessageBoxIcon.InformationIcon]
    adapter.show_report(None, "title", "md", "plain")
    view = mapped_view(b"x")
    adapter.show_report(view, "title", "md", "plain")
    assert bn.REPORTS[0][0] is None and bn.REPORTS[1][0] is view


def test_symbols_come_before_functions_and_the_summary_is_in_the_undo_step():
    image = kernel_image(Spec(header="arm64"))
    view = mapped_view(image.data, platform="linux-aarch64")
    seen = []
    real_store = view.store_metadata

    def store(key, md, flags=bn.MetadataStoreFlag.MetadataStorePersistent |
              bn.MetadataStoreFlag.MetadataStoreMarksAnalysisChanged, isAuto=None):
        seen.append((view.open_undo, flags))
        real_store(key, md, flags)

    view.store_metadata = store
    adapter.apply_analysis(view, analysis_for(view))
    kinds = [kind for kind, _value in view.mutations]
    assert kinds.index("symbol") < kinds.index("function")  # functions are created with their names in place
    assert seen[-1][0] == "transaction" and seen[-1][1] & bn.MetadataStoreFlag.MetadataStoreMarksAnalysisChanged
    again = adapter.apply_analysis(view, analysis_for(view))
    assert not again.changed() and seen[-1] == ("transaction", bn.MetadataStoreFlag.MetadataStorePersistent)


def test_table_labels_never_rename_what_this_run_named():
    image = kernel_image(Spec(header="arm64", table_symbols=False))
    view = mapped_view(image.data, platform="linux-aarch64")
    analysis = analysis_for(view)
    label = next(t for t in analysis.plan.table_labels if t.name == "kallsyms_token_table")
    plan = dataclasses.replace(analysis.plan, symbols=analysis.plan.symbols + (
        PlannedSymbol(label.address, "token_table_alias", "R", "data"),))
    summary = adapter.apply_analysis(view, dataclasses.replace(analysis, plan=plan))
    assert view.get_symbol_at(label.address).name == "token_table_alias"  # read live, not the stale bulk view
    assert summary.names_kept == 0
    other = next(t for t in analysis.plan.table_labels if t.name == "kallsyms_names")
    assert view.get_symbol_at(other.address).name == "kallsyms_names"


def test_a_view_without_an_architecture_gets_the_platforms():
    image = kernel_image(Spec(ptr=4, layout="anchored", table_symbols=False))
    view = bn.BinaryView(image.data, view_type="Mapped", no_arch=True, raw=raw_view(image.data))
    analysis = analysis_for(view, override="linux-mipsel")
    summary = adapter.apply_analysis(view, analysis)
    assert summary.platform_set and summary.arch_set and view.arch.name == "mipsel32"
    assert dict(summary.rows())["View architecture set"] == "yes"


def test_cancelling_removes_what_the_undo_step_left_behind():
    image = kernel_image(Spec(header="arm64"))
    view = bn.BinaryView(image.data, view_type="Mapped", no_arch=True, raw=raw_view(image.data))
    view.undo_skips_memory_map = True  # a build whose undo step does not take back regions or the platform
    analysis = analysis_for(view, override="linux-aarch64")
    summary = adapter.apply_analysis(view, analysis, cancelled=lambda: bool(view.memory_map.regions))
    assert summary.cancelled and summary.reverted
    assert not view.memory_map.regions and view.platform is None and view.arch is None
    assert any(kind == "remove-region" for kind, _name in view.mutations)


def test_an_unexpected_error_removes_what_the_undo_step_left_behind(monkeypatch):
    image = kernel_image(Spec(header="arm64"))
    for transaction in (True, False):
        view = bn.BinaryView(image.data, view_type="Mapped", no_arch=True, raw=raw_view(image.data))
        view.undo_skips_memory_map = True  # a build whose undo step does not take back regions or the platform
        if not transaction:
            view.undoable_transaction = None
        analysis = analysis_for(view, override="linux-aarch64")
        monkeypatch.setattr(adapter, "base_comment", lambda _analysis: 1 / 0)  # outside every per-edit guard
        with pytest.raises(ZeroDivisionError):
            adapter.apply_analysis(view, analysis)
        assert view.reverted == 1
        assert not view.memory_map.regions and view.platform is None and view.arch is None
        assert any(kind == "remove-region" for kind, _name in view.mutations)
        monkeypatch.undo()


def test_a_table_type_that_cannot_be_built_is_counted_as_an_error(monkeypatch):
    image = kernel_image(Spec(header="arm64"))
    view = mapped_view(image.data, platform="linux-aarch64")
    analysis = analysis_for(view)
    broken = analysis.plan.table_labels[0]
    real = adapter._table_type

    def table_type(label):
        if label is broken:
            raise ValueError("no such integer width")
        return real(label)

    monkeypatch.setattr(adapter, "_table_type", table_type)
    summary = adapter.apply_analysis(view, analysis)
    assert summary.errors == 1 and not summary.cancelled and view.reverted == 0
    assert view.get_data_var_at(broken.address) is None
    others = [t for t in analysis.plan.table_labels[1:]]
    assert others and all(view.get_data_var_at(t.address) is not None for t in others)
    assert any(f"could not type {broken.name}" in t and "no such integer width" in t for _l, t, _g in bn.LOG)


def test_regions_from_other_tools_are_seen_in_the_memory_map(monkeypatch):
    image = kernel_image(Spec(header="arm64"))
    monkeypatch.setattr(bn.BinaryView, "segments", property(lambda self: list(self._segments)))
    view = mapped_view(image.data, platform="linux-aarch64")
    analysis = analysis_for(view)
    assert adapter.conflict(view, analysis) is None
    view.memory_map.add_memory_region("other-tool", image.base + 0x100, source=b"\x00" * 64)
    assert "already maps other bytes" in adapter.conflict(view, analysis)
    view.memory_map.get_region("other-tool").enabled = False
    assert adapter.conflict(view, analysis) is None


def test_nothing_is_named_inside_a_region_the_view_maps_other_bytes_for():
    elf, image = elf_kernel(Spec(layout="percpu", percpu_type="D"), "x86_64", True)
    view = pe_view(bzimage(compress("gzip", elf)), start=0)
    stub = bytes(view.read(0, 0x40))
    summary = adapter.apply_analysis(view, analysis_for(view))
    assert summary.regions_overlapping == 1 and summary.unmapped_skipped == 6  # the six per-CPU 'D' symbols
    assert view.get_symbol_at(0) is None and view.get_comment_at(0) == "" and bytes(view.read(0, 0x40)) == stub
    head = view.get_comment_at(image.base)
    assert "kernel loaded at 0xffffffc008000000" in head  # at the text segment, not at the per-CPU region
    assert dict(summary.rows())["Symbols skipped (their region was not added)"] == "6"


def test_a_refused_region_where_nothing_is_mapped_still_gets_names():
    image = kernel_image(Spec(header="arm64"))
    view = mapped_view(image.data, platform="linux-aarch64")
    view.reject_regions = True
    summary = adapter.apply_analysis(view, analysis_for(view))
    assert summary.regions_added == 0 and summary.unmapped_skipped == 0 and summary.symbols_defined > 800


def test_the_fake_stores_metadata_integers_unsigned():
    view = mapped_view(b"x")
    view.store_metadata("k", {"a": -1, "b": [1, -2], "c": True})
    assert view.query_metadata("k") == {"a": (1 << 64) - 1, "b": [1, (1 << 64) - 2], "c": True}


def test_symbol_getters_are_stale_inside_bulk_mode():
    view = mapped_view(b"x" * 64)
    with view.bulk_modify_symbols():
        view.define_user_symbol(bn.Symbol(bn.SymbolType.DataSymbol, 8, "inside"))
        assert view.get_symbol_at(8) is None
    assert view.get_symbol_at(8).name == "inside"


def test_regions_outside_the_address_space_are_refused():
    image = kernel_image(Spec(header="arm64"))
    view = mapped_view(image.data, platform="linux-aarch64")
    analysis = analysis_for(view)
    first = analysis.plan.regions[0]
    plan = dataclasses.replace(analysis.plan, regions=(dataclasses.replace(first, start=-0x1000),) +
                               analysis.plan.regions[1:])
    summary = adapter.apply_analysis(view, dataclasses.replace(analysis, plan=plan))
    assert summary.errors >= 1 and summary.regions_added == len(plan.regions) - 1
    assert any("outside the address space" in t for _l, t, _g in bn.LOG)


def test_linux_banner_is_typed_with_its_newline_and_nul():
    image = kernel_image(Spec(header="arm64"))
    view = mapped_view(image.data, platform="linux-aarch64")
    analysis = analysis_for(view)
    adapter.apply_analysis(view, analysis)
    typed = view.get_data_var_at(image.base + 0x5000).type
    assert typed.count == len(BANNER) + 1 and typed.count == analysis.plan.banner.size  # the NUL is inside
    unended = dataclasses.replace(analysis, plan=dataclasses.replace(
        analysis.plan, banner=dataclasses.replace(analysis.plan.banner, size=0)))
    other = mapped_view(image.data, platform="linux-aarch64")
    adapter.apply_analysis(other, unended)
    assert other.get_data_var_at(image.base + 0x5000).type.count == len(analysis.plan.banner.text) + 1


def test_short_reads_are_noted_for_the_report(monkeypatch):
    view = mapped_view(bytes(1000))
    monkeypatch.setattr(view.file.raw, "read", lambda addr, length: b"\x00" * 10)
    notes = []
    assert adapter.read_source(view, notes=notes) == b"\x00" * 10
    assert notes == [adapter.short_read_note(10, 1000)] and "only 10 of the file's 1000 bytes" in notes[0]
    full = []
    adapter.read_source(mapped_view(bytes(1000)), notes=full)
    assert full == []


def test_post_to_main_thread():
    shown = []
    adapter.post_to_main_thread(lambda: shown.append("headless"))
    assert shown == ["headless"] and not bn.MAIN_THREAD  # headless: run right here
    bn.STATE["ui"] = True
    adapter.post_to_main_thread(lambda: shown.append("ui"))
    assert shown == ["headless", "ui"] and len(bn.MAIN_THREAD) == 1
    adapter.post_to_main_thread(lambda: 1 / 0)  # a failing dialog is logged, never raised
    assert any("showing a message failed" in t for level, t, _g in bn.LOG if level == "error")


def test_post_to_main_thread_falls_back_when_the_api_fails(monkeypatch):
    bn.STATE["ui"] = True
    shown = []

    def broken(func):
        raise RuntimeError("no main thread")

    monkeypatch.setattr(bn, "execute_on_main_thread", broken)
    adapter.post_to_main_thread(lambda: shown.append(1))
    assert shown == [1] and any("not usable" in t for level, t, _g in bn.LOG if level == "debug")
    monkeypatch.delattr(bn, "execute_on_main_thread")
    adapter.post_to_main_thread(lambda: shown.append(2))
    assert shown == [1, 2]
