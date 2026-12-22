from __future__ import annotations

import binaryninja as bn
import pytest

from kernel_image_loader import bn_adapter as adapter
from kernel_image_loader import plugin

from bnviews import mapped_view, raw_view
from kernelfixtures import Spec, compress, kernel_image


@pytest.fixture(autouse=True)
def _settings():
    plugin._register_settings()
    plugin._RUNNING.clear()
    yield
    plugin._RUNNING.clear()


def set_bool(name, value):
    bn.Settings().set_bool(plugin._key(name), value)


def arm64_view(**kwargs):
    image = kernel_image(Spec(header="arm64"))
    return image, mapped_view(image.data, platform="linux-aarch64", **kwargs)


def test_settings_and_options(monkeypatch):
    assert plugin.Options.from_settings() == plugin.Options()
    keys = bn.Settings().keys()
    assert keys == ["kernel_image_loader.createFunctions", "kernel_image_loader.platform",
                    "kernel_image_loader.showReport"]
    bn.Settings().set_string("kernel_image_loader.platform", "  linux-mips ")
    set_bool("createFunctions", False)
    options = plugin.Options.from_settings()
    assert options.platform == "linux-mips" and not options.create_functions and options.show_report
    bn.Settings.reset()
    assert plugin.Options.from_settings() == plugin.Options()
    plugin._register_settings()
    monkeypatch.setattr(bn.Settings, "get_bool", lambda self, key, resource=None: 1 / 0)
    monkeypatch.setattr(bn.Settings, "get_string", lambda self, key, resource=None: 1 / 0)
    assert plugin.Options.from_settings() == plugin.Options()


def test_settings_registration_is_idempotent_and_failures_are_logged(monkeypatch):
    plugin._register_settings()
    plugin._register_settings()
    assert len(bn.Settings().keys()) == len(plugin.SETTINGS)
    bn.Settings.reset()
    monkeypatch.setattr(bn.Settings, "register_setting", lambda self, key, properties: False)
    plugin._register_settings()
    assert sum("could not be registered" in t for _l, t, _g in bn.LOG) == len(plugin.SETTINGS)


def test_load_kernel_image_applies_and_reports():
    image, view = arm64_view()
    task = plugin.load_kernel_image(view)
    assert task.completed and task.summary.symbols_defined > 800 and task.refusal is None
    _view, title, markdown, plaintext = bn.REPORTS[-1]
    assert title == "Kernel Image Loader: Image" and "## Applied" in markdown and "Applied:" in plaintext
    assert "Linux version 6.6.0-synthetic" in markdown
    assert view.get_symbol_at(image.address_of("linux_banner")).name == "linux_banner"
    assert any("kernel at 0xffffffc008000000" in t for level, t, _g in bn.LOG if level == "info")
    assert not plugin._RUNNING and task.progress_history[-1].startswith("Kernel Image Loader:")


def test_load_without_report_and_without_functions():
    _image, view = arm64_view()
    set_bool("showReport", False)
    set_bool("createFunctions", False)
    task = plugin.load_kernel_image(view)
    assert task.completed and not bn.REPORTS and not view.functions and task.summary.symbols_defined > 800


def test_platform_override_setting_is_used():
    image = kernel_image(Spec(ptr=4, layout="anchored", table_symbols=False))
    view = mapped_view(image.data, address_size=4)
    bn.Settings().set_string("kernel_image_loader.platform", "linux-mipsel")
    task = plugin.load_kernel_image(view)
    assert task.completed and task.analysis.plan.platform == "linux-mipsel" and view.platform.name == "linux-mipsel"


def test_show_report_changes_nothing():
    _image, view = arm64_view()
    before = view.state()
    set_bool("showReport", False)
    task = plugin.show_report_command(view)
    assert task.completed and view.state() == before and not view.mutations
    assert "## Regions" in bn.REPORTS[-1][2] and "## Applied" not in bn.REPORTS[-1][2]


def test_nothing_found():
    view = mapped_view(bytes(4096) + b"\x89LZO\x00\r\n\x1a\n" + bytes(64), filename="C:\\samples\\blob.bin")
    bn.STATE["ui"] = True
    task = plugin.load_kernel_image(view)
    assert task.completed and task.summary is None
    assert "No kallsyms table was found in blob.bin; nothing was changed." in bn.MESSAGES[-1][1]
    assert "No kallsyms table was found" in bn.REPORTS[-1][2]
    set_bool("showReport", False)
    plugin.load_kernel_image(view)
    assert len(bn.REPORTS) == 1
    plugin.show_report_command(view)
    assert len(bn.REPORTS) == 2  # the report command always reports
    assert not view.mutations


def test_refusals_change_nothing():
    image = kernel_image(Spec(header="arm64"))
    view = raw_view(image.data, "/samples/Image")
    before = view.state()
    task = plugin.load_kernel_image(view)
    assert task.completed and "Raw view" in task.refusal and view.state() == before
    assert any("Raw view" in t for level, t, _g in bn.LOG if level == "warn") and bn.REPORTS
    packed = mapped_view(compress("gzip", image.data), platform="linux-aarch64", start=image.base)
    conflict = plugin.load_kernel_image(packed)
    assert "already maps other bytes" in conflict.refusal and not packed.memory_map.regions


def test_too_large_files_are_refused(monkeypatch):
    _image, view = arm64_view()
    real = adapter.read_source
    monkeypatch.setattr(adapter, "read_source", lambda bv, **kwargs: real(bv, max_bytes=100, **kwargs))
    task = plugin.load_kernel_image(view)
    assert not task.completed and task.analysis is None
    assert any("Nothing was changed" in t for level, t, _g in bn.LOG if level == "warn")


def test_only_one_task_per_view():
    _image, view = arm64_view()
    plugin._RUNNING.add(plugin._view_key(view))
    assert plugin.load_kernel_image(view) is None
    assert any("already running" in t for _l, t, _g in bn.LOG)
    plugin._RUNNING.clear()
    assert plugin.load_kernel_image(view).completed and not plugin._RUNNING


def test_task_failures_are_logged(monkeypatch):
    _image, view = arm64_view()
    bn.STATE["ui"] = True
    monkeypatch.setattr(plugin, "analyze", lambda *a, **k: 1 / 0)
    task = plugin.load_kernel_image(view)
    assert not task.completed and not plugin._RUNNING
    assert any("LoadTask failed" in t for level, t, _g in bn.LOG if level == "error")
    assert "The command failed" in bn.MESSAGES[-1][1]


def test_cancelled_tasks(monkeypatch):
    _image, view = arm64_view()
    task = plugin.LoadTask(view)
    task.cancel()
    plugin._launch(view, task)
    assert not task.completed and any(t == "cancelled" for _l, t, _g in bn.LOG)
    applying = plugin.LoadTask(view)
    monkeypatch.setattr(plugin.LoadTask, "_cancelled", lambda self: self.progress.endswith("Mapping the kernel"))
    applying.start()
    assert applying.summary is not None and applying.summary.cancelled and not applying.completed
    assert not view.memory_map.regions
    before_apply = plugin.LoadTask(view)
    monkeypatch.setattr(plugin.LoadTask, "_cancelled",
                        lambda self: self.analysis is not None and self.summary is None)
    before_apply.start()
    assert before_apply.summary is None and not before_apply.completed


def test_launch_failure_releases_the_guard(monkeypatch):
    _image, view = arm64_view()
    task = plugin.LoadTask(view)
    monkeypatch.setattr(task, "start", lambda: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        plugin._launch(view, task)
    assert not plugin._RUNNING


def test_wrappers_contain_failures():
    bn.STATE["ui"] = True

    def broken(bv):
        raise RuntimeError("bad")

    assert plugin._safe(broken)(None) is None and bn.MESSAGES[-1][1] == "bad"
    assert plugin._safe_check(lambda bv: 1 / 0)(None) is False
    assert plugin._safe_check(lambda bv: 1)(None) is True
    assert plugin._safe(plugin.load_kernel_image)(None) is None
    assert plugin._safe(plugin.show_report_command)(None) is None
    assert any("load_kernel_image failed" in t for level, t, _g in bn.LOG if level == "error")


def test_file_names_and_titles():
    assert plugin._file_name(bn.BinaryView(b"", filename="C:\\a\\b.img")) == "b.img"
    assert plugin._file_name(bn.BinaryView(b"", filename="/x/zImage")) == "zImage"
    assert plugin._file_name(bn.BinaryView(b"", filename="")) == "view"
    assert plugin._title(bn.BinaryView(b"", filename="/x/Image")) == "Kernel Image Loader: Image"

    class NoFile:
        pass

    assert plugin._file_name(NoFile()) == "view" and plugin._view_key(NoFile())[0] == "object"


def test_register_is_idempotent_and_survives_settings_failures(monkeypatch):
    plugin._REGISTERED = False
    try:
        plugin.register()
        count = len(bn.PluginCommand.registered)
        plugin.register()
        assert len(bn.PluginCommand.registered) == count == len(plugin.COMMANDS)
    finally:
        plugin._REGISTERED = False
    names = {c["name"] for c in bn.PluginCommand.registered}
    assert names == {"Kernel Image Loader\\Load Kernel Image", "Kernel Image Loader\\Show Report (No Changes)"}
    bn.PluginCommand.reset()
    monkeypatch.setattr(bn.Settings, "register_group", lambda self, group, title: 1 / 0)
    try:
        plugin.register()
        assert len(bn.PluginCommand.registered) == len(plugin.COMMANDS)
        assert any("settings could not be registered" in t for level, t, _g in bn.LOG if level == "warn")
    finally:
        plugin._REGISTERED = False


def test_the_busy_path_leaves_no_task_in_the_status_bar():
    _image, view = arm64_view()
    plugin._RUNNING.add(plugin._view_key(view))
    assert plugin.load_kernel_image(view) is None and plugin.show_report_command(view) is None
    assert not bn.STATE["tasks"]  # no task was even made: Binary Ninja lists one as soon as it exists
    made = plugin.LoadTask(view)
    assert plugin._launch(view, made) is None and made.finished and not made.started
    assert all(task.finished for task in bn.STATE["tasks"])
    plugin._RUNNING.clear()
    assert plugin.load_kernel_image(view).completed
    assert all(task.finished for task in bn.STATE["tasks"]) and len(bn.STATE["tasks"]) == 2


def test_a_task_that_fails_to_start_is_finished(monkeypatch):
    _image, view = arm64_view()
    monkeypatch.setattr(plugin.LoadTask, "start", lambda self: 1 / 0)
    with pytest.raises(ZeroDivisionError):
        plugin._launch(view, lambda: plugin.LoadTask(view))
    assert not plugin._RUNNING and bn.STATE["tasks"] and all(task.finished for task in bn.STATE["tasks"])


def test_dialogs_are_posted_after_the_guard_is_released(monkeypatch):
    _image, view = arm64_view()
    bn.STATE["ui"] = True
    running_when_shown = []
    real_report, real_message = adapter.show_report, adapter.show_message
    monkeypatch.setattr(adapter, "show_report",
                        lambda *a, **k: (running_when_shown.append(set(plugin._RUNNING)), real_report(*a, **k)))
    monkeypatch.setattr(adapter, "show_message",
                        lambda *a, **k: (running_when_shown.append(set(plugin._RUNNING)), real_message(*a, **k)))
    task = plugin.load_kernel_image(view)
    assert task.completed and bn.REPORTS and len(bn.MAIN_THREAD) == 1 and not task.dialogs
    assert running_when_shown == [set()]
    empty = mapped_view(bytes(4096), filename="/samples/empty.bin")
    plugin.load_kernel_image(empty)
    assert running_when_shown[1:] == [set(), set()] and len(bn.MAIN_THREAD) == 3  # message box, then report
    assert "No kallsyms table" in bn.MESSAGES[-1][1]


def test_failure_message_is_posted_after_the_guard_is_released(monkeypatch):
    _image, view = arm64_view()
    bn.STATE["ui"] = True
    monkeypatch.setattr(plugin, "analyze", lambda *a, **k: 1 / 0)
    states = []
    monkeypatch.setattr(adapter, "show_message", lambda *a, **k: states.append(set(plugin._RUNNING)))
    task = plugin.load_kernel_image(view)
    assert not task.completed and states == [set()] and len(bn.MAIN_THREAD) == 1


def test_headless_report_is_shown_without_the_main_thread():
    _image, view = arm64_view()
    plugin.show_report_command(view)
    assert bn.REPORTS and not bn.MAIN_THREAD and not bn.MESSAGES


def test_short_read_is_in_the_report(monkeypatch):
    image, view = arm64_view()
    keep = len(image.data) - 100
    real = view.file.raw.read
    monkeypatch.setattr(view.file.raw, "read", lambda addr, length: real(addr, length)[:max(0, keep - addr)])
    task = plugin.show_report_command(view)
    note = adapter.short_read_note(keep, len(image.data))
    assert task.analysis.warnings[0] == note and note in bn.REPORTS[-1][2]
    assert sum("could be read" in t for level, t, _g in bn.LOG if level == "warn") == 1  # logged once
