"""Plugin registration (commands, settings) and the command implementations.

Both commands run as a cancellable background task; only one task runs per
view at a time.  Load Kernel Image reads the file behind the view, finds the
kernel and its kallsyms tables, and applies the plan to the view in one undo
step.  Show Report (No Changes) does the same analysis and only reports.  A task
collects its message boxes and report while it runs and posts them to the UI
thread once it has finished, so a dialog never holds the task (or the
per-view guard) open.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import threading
import traceback
from dataclasses import dataclass
from typing import Callable, List, Optional, Set, Tuple, Union

import binaryninja as bn

from . import bn_adapter as adapter
from .core.errors import AnalysisCancelled
from .core.model import Analysis
from .core.pipeline import AnalyzeOptions, analyze
from .core.report import markdown_report, plaintext_report

__all__ = ["MENU", "SETTINGS", "SETTINGS_GROUP", "LoadTask", "Options", "ReportTask", "load_kernel_image",
           "register", "show_report_command"]

MENU = "Kernel Image Loader"
SETTINGS_GROUP = "kernel_image_loader"

_REGISTERED = False
_RUNNING: Set[object] = set()
_RUNNING_LOCK = threading.Lock()

SETTINGS: Tuple[Tuple[str, dict], ...] = (
    ("platform", {
        "title": "Platform override",
        "type": "string",
        "default": "",
        "description": ("A Binary Ninja platform name (for example linux-aarch64 or linux-mips) used for the kernel "
                        "instead of the detected one. Leave empty to detect it."),
    }),
    ("createFunctions", {
        "title": "Create functions",
        "type": "boolean",
        "default": True,
        "description": ("Create a function at every kallsyms text symbol (padding labels and section boundaries "
                        "excepted). Off: only names are applied."),
    }),
    ("showReport", {
        "title": "Show report",
        "type": "boolean",
        "default": True,
        "description": "Show a Markdown report after Load Kernel Image.",
        "ignore": ["SettingsProjectScope", "SettingsResourceScope"],
    }),
)
_DEFAULTS = {name: props["default"] for name, props in SETTINGS}


def _key(name: str) -> str:
    return f"{SETTINGS_GROUP}.{name}"


def _register_settings() -> None:
    settings = bn.Settings()
    settings.register_group(SETTINGS_GROUP, MENU)
    for name, props in SETTINGS:
        if settings.register_setting(_key(name), json.dumps(props)) is False and not settings.contains(_key(name)):
            adapter.log("warn", f"setting {_key(name)} could not be registered; its default is used")


@dataclass(frozen=True)
class Options:
    platform: str = ""
    create_functions: bool = True
    show_report: bool = True

    @classmethod
    def from_settings(cls, bv=None) -> "Options":
        settings = bn.Settings()

        def read_bool(name: str) -> bool:
            try:
                if not settings.contains(_key(name)):
                    return bool(_DEFAULTS[name])
                return bool(settings.get_bool(_key(name), bv))
            except Exception:  # API differences: fall back to the default
                return bool(_DEFAULTS[name])

        def read_string(name: str) -> str:
            try:
                if not settings.contains(_key(name)):
                    return str(_DEFAULTS[name])
                return str(settings.get_string(_key(name), bv) or "").strip()
            except Exception:
                return str(_DEFAULTS[name])

        return cls(platform=read_string("platform"), create_functions=read_bool("createFunctions"),
                   show_report=read_bool("showReport"))


def _file_name(bv) -> str:
    raw = str(getattr(getattr(bv, "file", None), "filename", "") or "view")
    return raw.replace("\\", "/").rsplit("/", 1)[-1] or "view"


def _title(bv) -> str:
    return f"{MENU}: {_file_name(bv)}"


def _notify(text: str, *, level: str = "info") -> None:
    adapter.log(level, text)
    if adapter.ui_enabled():
        adapter.show_message(MENU, text, error=level == "error", warning=level == "warn")


def _view_key(bv) -> object:
    session = getattr(getattr(bv, "file", None), "session_id", None)
    return ("session", session) if isinstance(session, int) else ("object", id(bv))


def _launch(bv, task: Union["_Task", Callable[[], "_Task"]]) -> Optional["_Task"]:
    """Start ``task`` (or the task ``task()`` makes) unless another task of this plugin is running on ``bv``.

    Pass a factory: Binary Ninja registers a background task in the status
    bar as soon as it is constructed, so the task is made only once the
    per-view guard is taken.  A task that is not started is finished, so no
    dead entry stays in the status bar.
    """
    key = _view_key(bv)
    with _RUNNING_LOCK:
        busy = key in _RUNNING
        if not busy:
            _RUNNING.add(key)
    if busy:
        if isinstance(task, _Task):
            task.finish()
        _notify(f"{MENU} is already running on {_file_name(bv)}. Wait for it to finish (or cancel it in the status "
                "bar) and try again.", level="warn")
        return None
    made: Optional[_Task] = None
    try:
        made = task if isinstance(task, _Task) else task()
        made.guard = key
        made.start()
    except Exception:
        with _RUNNING_LOCK:
            _RUNNING.discard(key)
        if made is not None:
            made.finish()
        raise
    return made


class _Task(bn.BackgroundTaskThread):
    """A cancellable background task that reports failures and releases the per-view guard."""

    def __init__(self, bv, label: str, options: Optional[Options] = None) -> None:
        super().__init__(f"{MENU}: {label}", True)
        self.bv = bv
        self.options = options or Options.from_settings(bv)
        self.guard: Optional[object] = None
        self.completed = False
        self.analysis: Optional[Analysis] = None
        #: Dialogs to show once the task has finished (message boxes and the report).
        self.dialogs: List[Callable[[], None]] = []

    def _tell(self, text: str, *, level: str = "info") -> None:
        """Log ``text`` now; in the UI also show it in a message box once the task has finished."""
        adapter.log(level, text)
        if adapter.ui_enabled():
            self.dialogs.append(functools.partial(adapter.show_message, MENU, text, error=level == "error",
                                                  warning=level == "warn"))

    def _progress(self, text: str) -> None:
        self.progress = f"{MENU}: {text}"

    def _cancelled(self) -> bool:
        return bool(self.cancelled)

    def run(self) -> None:
        try:
            self._run()
        except AnalysisCancelled:
            adapter.log("warn", "cancelled")
        except Exception:
            adapter.log("error", f"{type(self).__name__} failed:\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                self.dialogs.append(functools.partial(adapter.show_message, MENU,
                                                      "The command failed; the details are in the log.", error=True))
        finally:
            if self.guard is not None:
                with _RUNNING_LOCK:
                    _RUNNING.discard(self.guard)
            dialogs, self.dialogs = self.dialogs, []
            for dialog in dialogs:
                adapter.post_to_main_thread(dialog)

    def _run(self) -> None:  # pragma: no cover - overridden
        raise NotImplementedError

    def _analyze(self) -> Optional[Analysis]:
        self._progress("Reading the file")
        read_notes: List[str] = []
        try:
            data = adapter.read_source(self.bv, progress=self._progress, cancelled=self._cancelled, notes=read_notes)
        except adapter.SourceTooLarge as exc:
            self._tell(f"{_file_name(self.bv)}: {exc}. Nothing was changed.", level="warn")
            return None
        options = AnalyzeOptions(platform_override=self.options.platform or None, view=adapter.view_facts(self.bv))
        analysis = analyze(data, options, adapter.decoders(), progress=self._progress,
                           should_cancel=self._cancelled)
        for warning in analysis.warnings:
            adapter.log("warn", warning)
        for error in analysis.errors:
            adapter.log("debug", error)
        if read_notes:  # already logged by read_source; the report says it too
            analysis = dataclasses.replace(analysis, warnings=tuple(read_notes) + analysis.warnings)
        self.analysis = analysis
        return analysis

    def _report(self, analysis: Analysis, applied=(), *, force: bool = False) -> None:
        if not (self.options.show_report or force):
            return
        title = _title(self.bv)
        name = _file_name(self.bv)
        self.dialogs.append(functools.partial(adapter.show_report, self.bv, title,
                                              markdown_report(analysis, title, name, applied),
                                              plaintext_report(analysis, title, name, applied)))

    def _nothing_found(self, analysis: Analysis, force: bool) -> bool:
        if analysis.found:
            return False
        detail = f" ({analysis.errors[-1]})" if analysis.errors else ""
        self._tell(f"No kallsyms table was found in {_file_name(self.bv)}; nothing was changed.{detail}", level="warn")
        self._report(analysis, force=force)
        self.completed = True
        return True


class LoadTask(_Task):
    """Analyze the file behind the view and apply the result."""

    def __init__(self, bv, options: Optional[Options] = None) -> None:
        super().__init__(bv, "loading the kernel", options)
        self.summary: Optional[adapter.ApplySummary] = None
        self.refusal: Optional[str] = None

    def _run(self) -> None:
        analysis = self._analyze()
        if analysis is None or self._nothing_found(analysis, False):
            return
        assert analysis.plan is not None
        self.refusal = adapter.check_view(self.bv, analysis.plan) or adapter.conflict(self.bv, analysis)
        if self.refusal is not None:
            self._tell(f"{_file_name(self.bv)}: {self.refusal} Nothing was changed.", level="warn")
            self._report(analysis)
            self.completed = True
            return
        if self._cancelled():
            raise AnalysisCancelled("cancelled before applying")
        apply = adapter.ApplyOptions(create_functions=self.options.create_functions)
        self.summary = adapter.apply_analysis(self.bv, analysis, apply, progress=self._progress,
                                              cancelled=self._cancelled)
        if self.summary.cancelled:
            return
        plan = analysis.plan
        adapter.log("info", f"{_file_name(self.bv)}: {plan.count('symbols')} kallsyms names planned, "
                            f"{self.summary.symbols_defined} defined, {self.summary.functions_created} functions "
                            f"created, kernel at {plan.image_base:#x}")
        self._report(analysis, self.summary.rows(apply))
        self.completed = True


class ReportTask(_Task):
    """Analyze the file behind the view and report, without changing the view."""

    def __init__(self, bv, options: Optional[Options] = None) -> None:
        super().__init__(bv, "analyzing", options)

    def _run(self) -> None:
        analysis = self._analyze()
        if analysis is None or self._nothing_found(analysis, True):
            return
        self._report(analysis, force=True)
        self.completed = True


# --------------------------------------------------------------------------- commands


def _safe(action: Callable) -> Callable:
    @functools.wraps(action)
    def wrapper(*args):
        try:
            return action(*args)
        except Exception as exc:
            adapter.log("error", f"{action.__name__} failed: {exc}\n{traceback.format_exc()}")
            if adapter.ui_enabled():
                adapter.show_message(MENU, str(exc), error=True)
            return None
    return wrapper


def _safe_check(check: Callable) -> Callable:
    @functools.wraps(check)
    def wrapper(*args) -> bool:
        try:
            return bool(check(*args))
        except Exception:
            return False
    return wrapper


def load_kernel_image(bv) -> Optional[LoadTask]:
    """Command: find the kernel and its kallsyms in the file behind the view, then map and name it."""
    if bv is None:
        raise ValueError("Load Kernel Image needs a view")
    return _launch(bv, functools.partial(LoadTask, bv))  # type: ignore[return-value]


def show_report_command(bv) -> Optional[ReportTask]:
    """Command: the same analysis, reported without changing the view."""
    if bv is None:
        raise ValueError("Show Report needs a view")
    return _launch(bv, functools.partial(ReportTask, bv))  # type: ignore[return-value]


def _has_view(bv) -> bool:
    return bv is not None


COMMANDS = (
    ("register", "Load Kernel Image", "Unpack a raw Linux kernel image, map it and name it from its kallsyms tables",
     load_kernel_image, _has_view),
    ("register", "Show Report (No Changes)", "Report what Load Kernel Image would find, without changing the view",
     show_report_command, _has_view),
)


def register() -> None:
    """Register settings and commands once; later calls do nothing."""
    global _REGISTERED
    if _REGISTERED:
        return
    _REGISTERED = True
    try:
        _register_settings()
    except Exception as exc:  # the commands work with the defaults; do not lose them over a settings problem
        adapter.log("warn", f"the settings could not be registered ({exc}); their defaults are used")
    for method, name, description, action, check in COMMANDS:
        getattr(bn.PluginCommand, method)(f"{MENU}\\{name}", description, _safe(action), _safe_check(check))
