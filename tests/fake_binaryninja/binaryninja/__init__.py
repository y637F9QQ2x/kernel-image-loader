"""Offline stand-in for the parts of the Binary Ninja Python API used by this plugin (tests only).

Signatures follow the real API (checked against Binary Ninja 6.0's Python
sources by ``tests/test_api_conformance.py`` when an installation is present)
so that wrong argument lists fail here as they would in the product.
Module-level lists record what the plugin did; ``reset()`` clears every piece
of shared state between tests.

``BinaryView`` keeps the bytes the loader mapped (``pieces``) and the memory
regions added through ``memory_map``: a read sees the most recently added
region first, as Binary Ninja's memory map does, and stops at the first
unmapped byte.  Undo groups snapshot every piece of view state, so a reverted
group restores regions, sections, functions, symbols, types, comments,
metadata, the platform and the architecture (``undo_skips_memory_map`` models
a build whose undo step does not take back regions, platform and
architecture).

As in Binary Ninja: a ``BackgroundTask`` is registered (``STATE["tasks"]``)
as soon as it is constructed; metadata integers are stored unsigned (a
negative value comes back as ``value & (2**64 - 1)``); and symbol getters
inside ``bulk_modify_symbols`` return the state from before the block.
"""

from __future__ import annotations

import enum
import json
from contextlib import contextmanager
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

FAKE = True

# --------------------------------------------------------------------------- enums (names and values of the public API)


class Endianness(enum.IntEnum):
    LittleEndian = 0
    BigEndian = 1


class SegmentFlag(enum.IntFlag):
    SegmentExecutable = 1
    SegmentWritable = 2
    SegmentReadable = 4
    SegmentContainsData = 8
    SegmentContainsCode = 16
    SegmentDenyWrite = 32
    SegmentDenyExecute = 64


class SectionSemantics(enum.IntEnum):
    DefaultSectionSemantics = 0
    ReadOnlyCodeSectionSemantics = 1
    ReadOnlyDataSectionSemantics = 2
    ReadWriteDataSectionSemantics = 3
    ExternalSectionSemantics = 4


class SettingsScope(enum.IntFlag):
    SettingsInvalidScope = 0
    SettingsAutoScope = 1
    SettingsDefaultScope = 2
    SettingsUserScope = 4
    SettingsProjectScope = 8
    SettingsResourceScope = 16


class SymbolType(enum.IntEnum):
    FunctionSymbol = 0
    ImportAddressSymbol = 1
    ImportedFunctionSymbol = 2
    DataSymbol = 3
    ImportedDataSymbol = 4
    ExternalSymbol = 5
    LibraryFunctionSymbol = 6
    SymbolicFunctionSymbol = 7
    LocalLabelSymbol = 8


class SymbolBinding(enum.IntEnum):
    NoBinding = 0
    LocalBinding = 1
    GlobalBinding = 2
    WeakBinding = 3


class MessageBoxButtonSet(enum.IntEnum):
    OKButtonSet = 0
    YesNoButtonSet = 1
    YesNoCancelButtonSet = 2


class MessageBoxIcon(enum.IntEnum):
    InformationIcon = 0
    QuestionIcon = 1
    WarningIcon = 2
    ErrorIcon = 3


class MessageBoxButtonResult(enum.IntEnum):
    NoButton = 0
    YesButton = 1
    OKButton = 2
    CancelButton = 3


class MetadataStoreFlag(enum.IntFlag):
    MetadataStoreEphemeral = 0
    MetadataStorePersistent = 1
    MetadataStoreMarksAnalysisChanged = 2


# --------------------------------------------------------------------------- shared recorder state

LOG: List[tuple] = []  # (level, text, logger)
MESSAGES: List[tuple] = []  # (title, text, buttons, icon)
REPORTS: List[tuple] = []  # (view or None, title, contents, plaintext)
PROMPTS: List[tuple] = []  # (function name, args)
MAIN_THREAD: List[Any] = []  # the callables posted with execute_on_main_thread, in order
RESPONSES: Dict[str, List[Any]] = {}
STATE: Dict[str, Any] = {"ui": False}

#: Platforms of a Binary Ninja 6.0 install with its Linux platform plugin: name -> (arch, address size, endianness).
DEFAULT_PLATFORMS = {
    "linux-x86": ("x86", 4, Endianness.LittleEndian), "linux-x86_64": ("x86_64", 8, Endianness.LittleEndian),
    "linux-armv7": ("armv7", 4, Endianness.LittleEndian), "linux-armv7eb": ("armv7eb", 4, Endianness.BigEndian),
    "linux-thumb2": ("thumb2", 4, Endianness.LittleEndian), "linux-thumb2eb": ("thumb2eb", 4, Endianness.BigEndian),
    "linux-aarch64": ("aarch64", 8, Endianness.LittleEndian), "linux-mips": ("mips32", 4, Endianness.BigEndian),
    "linux-mipsel": ("mipsel32", 4, Endianness.LittleEndian), "linux-mips64": ("mips64", 8, Endianness.BigEndian),
    "linux-ppc32": ("ppc", 4, Endianness.BigEndian), "linux-ppc32_le": ("ppc_le", 4, Endianness.LittleEndian),
    "linux-ppc64": ("ppc64", 8, Endianness.BigEndian), "linux-ppc64_le": ("ppc64_le", 8, Endianness.LittleEndian),
    "linux-rv32gc": ("rv32gc", 4, Endianness.LittleEndian), "linux-rv64gc": ("rv64gc", 8, Endianness.LittleEndian),
    "windows-x86_64": ("x86_64", 8, Endianness.LittleEndian), "efi-x86_64": ("x86_64", 8, Endianness.LittleEndian),
}


def queue_response(function: str, value: Any) -> None:
    """Script the next answer of an interaction function (FIFO per function)."""
    RESPONSES.setdefault(function, []).append(value)


def _answer(function: str, args: tuple, default: Any = None) -> Any:
    PROMPTS.append((function, args))
    queue = RESPONSES.get(function)
    return queue.pop(0) if queue else default


def register_transform(name: str, decode: Callable[[bytes], Optional[bytes]]) -> None:
    """Test helper (not part of the real API): make ``Transform[name]`` available."""
    STATE["transforms"][name] = decode


def reset() -> None:
    LOG.clear()
    MESSAGES.clear()
    REPORTS.clear()
    PROMPTS.clear()
    MAIN_THREAD.clear()
    RESPONSES.clear()
    STATE.clear()
    STATE.update({"ui": False, "transforms": {}, "platforms": dict(DEFAULT_PLATFORMS), "tasks": []})
    PluginCommand.reset()
    Settings.reset()


# --------------------------------------------------------------------------- logging


def _logger(level: str) -> Callable[..., None]:
    def write(text: Any, logger: str = "") -> None:
        LOG.append((level, str(text), logger))
    write.__name__ = f"log_{level}"
    return write


log_debug = _logger("debug")
log_info = _logger("info")
log_warn = _logger("warn")
log_error = _logger("error")
log_alert = _logger("alert")


# --------------------------------------------------------------------------- plugin commands


class PluginCommand:
    registered: List[Dict[str, Any]] = []

    @classmethod
    def reset(cls) -> None:
        cls.registered = []

    @classmethod
    def _add(cls, kind: str, name: str, description: str, action: Callable, is_valid: Optional[Callable]) -> None:
        if not isinstance(name, str) or not isinstance(description, str) or not callable(action):
            raise TypeError("PluginCommand registration needs (str, str, callable[, callable])")
        if is_valid is not None and not callable(is_valid):
            raise TypeError("is_valid must be callable")
        cls.registered.append({"kind": kind, "name": name, "description": description, "action": action,
                               "is_valid": is_valid})

    @classmethod
    def register(cls, name: str, description: str, action: Callable, is_valid: Optional[Callable] = None) -> None:
        cls._add("view", name, description, action, is_valid)

    @classmethod
    def register_for_address(cls, name: str, description: str, action: Callable,
                             is_valid: Optional[Callable] = None) -> None:
        cls._add("address", name, description, action, is_valid)

    @classmethod
    def register_for_range(cls, name: str, description: str, action: Callable,
                           is_valid: Optional[Callable] = None) -> None:
        cls._add("range", name, description, action, is_valid)

    @classmethod
    def register_for_function(cls, name: str, description: str, action: Callable,
                              is_valid: Optional[Callable] = None) -> None:
        cls._add("function", name, description, action, is_valid)

    @classmethod
    def find(cls, name: str) -> Dict[str, Any]:
        matches = [c for c in cls.registered if c["name"] == name]
        if len(matches) != 1:
            raise KeyError(f"{len(matches)} commands named {name!r}")
        return matches[0]


# --------------------------------------------------------------------------- settings


class Settings:
    """Dict-backed settings; values are stored per (key, resource id)."""

    _groups: Dict[str, str] = {}
    _schema: Dict[str, Dict[str, Any]] = {}
    _values: Dict[tuple, Any] = {}

    def __init__(self, instance_id: str = "default", handle: Any = None) -> None:
        self.instance_id = instance_id

    @classmethod
    def reset(cls) -> None:
        cls._groups = {}
        cls._schema = {}
        cls._values = {}

    def register_group(self, group: str, title: str) -> bool:
        self._groups[group] = title
        return True

    def register_setting(self, key: str, properties: str) -> bool:
        props = json.loads(properties)
        group = key.split(".", 1)[0]
        if group not in self._groups or "." not in key:
            return False
        for required in ("title", "type", "description"):
            if required not in props:
                raise ValueError(f"setting {key} lacks {required!r}")
        if props["type"] not in ("array", "boolean", "number", "string", "object"):
            raise ValueError(f"setting {key} has an invalid type")
        default = props.get("default")
        expected = {"boolean": bool, "string": str, "number": (int, float), "array": list, "object": dict}
        if default is not None and not isinstance(default, expected[props["type"]]):
            raise ValueError(f"setting {key} has a default of the wrong type")
        self._schema[key] = props
        return True

    def contains(self, key: str) -> bool:
        return key in self._schema

    def keys(self) -> List[str]:
        return sorted(self._schema)

    @staticmethod
    def _resource_id(resource: Any) -> Any:
        return None if resource is None else id(resource)

    def _get(self, key: str, resource: Any, expected: str) -> Any:
        props = self._schema[key]
        if props["type"] != expected:
            raise TypeError(f"{key} is a {props['type']} setting, not {expected}")
        for scope in (self._resource_id(resource), None):
            if (key, scope) in self._values:
                return self._values[(key, scope)]
        return props.get("default")

    def _set(self, key: str, value: Any, resource: Any, expected: str) -> bool:
        if self._schema.get(key, {}).get("type") != expected:
            raise TypeError(f"{key} is not a {expected} setting")
        self._values[(key, self._resource_id(resource))] = value
        return True

    def get_bool(self, key: str, resource: Any = None) -> bool:
        return bool(self._get(key, resource, "boolean"))

    def get_string(self, key: str, resource: Any = None) -> str:
        return str(self._get(key, resource, "string"))

    def set_bool(self, key: str, value: bool, resource: Any = None,
                 scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, bool(value), resource, "boolean")

    def set_string(self, key: str, value: str, resource: Any = None,
                   scope: SettingsScope = SettingsScope.SettingsAutoScope) -> bool:
        return self._set(key, str(value), resource, "string")


# --------------------------------------------------------------------------- background tasks


class BackgroundTask:
    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False, handle: Any = None) -> None:
        self.progress = initial_progress_text
        self.can_cancel = can_cancel
        self.cancelled = False
        self.finished = False
        self.progress_history: List[str] = [initial_progress_text]
        STATE["tasks"].append(self)  # BNBeginBackgroundTask: listed in the status bar until finished

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "progress" and "progress_history" in self.__dict__:
            self.__dict__["progress_history"].append(value)
        object.__setattr__(self, name, value)

    def finish(self) -> None:
        self.finished = True

    def cancel(self) -> None:
        self.cancelled = True


class BackgroundTaskThread(BackgroundTask):
    """``start()`` runs ``run()`` synchronously so tests can inspect the outcome right away."""

    def __init__(self, initial_progress_text: str = "", can_cancel: bool = False) -> None:
        super().__init__(initial_progress_text, can_cancel)
        self.started = False

    def run(self) -> None:
        pass

    def start(self) -> None:
        if self.started:
            raise RuntimeError("Can not call run more than once per thread")
        self.started = True
        try:
            self.run()
        finally:
            self.finish()

    def join(self, timeout: Optional[float] = None) -> None:
        return None


# --------------------------------------------------------------------------- interaction


def core_ui_enabled() -> bool:
    return bool(STATE["ui"])


def execute_on_main_thread(func: Callable[[], Any]) -> None:
    """Records ``func`` and runs it at once (the real one queues it on the UI thread and returns)."""
    MAIN_THREAD.append(func)
    func()


def show_message_box(title: str, text: str, buttons: MessageBoxButtonSet = MessageBoxButtonSet.OKButtonSet,
                     icon: MessageBoxIcon = MessageBoxIcon.InformationIcon) -> MessageBoxButtonResult:
    MESSAGES.append((title, text, buttons, icon))
    ok = buttons == MessageBoxButtonSet.OKButtonSet
    default = MessageBoxButtonResult.OKButton if ok else MessageBoxButtonResult.YesButton
    return _answer("show_message_box", (title, text), default)


def show_markdown_report(title: str, contents: str, plaintext: str = "") -> None:
    REPORTS.append((None, title, contents, plaintext))


# --------------------------------------------------------------------------- transforms and platforms


class _TransformMetaClass(type):
    def __getitem__(cls, name):
        decode = STATE["transforms"].get(name)
        if decode is None:
            raise KeyError(f"fake: no transform named {name!r}")
        return Transform(name, decode)

    def __contains__(cls, name: object) -> bool:
        return isinstance(name, str) and name in STATE["transforms"]


class Transform(metaclass=_TransformMetaClass):
    def __init__(self, name: str, decoder: Callable[[bytes], Optional[bytes]]) -> None:
        self.name = name
        self._decoder = decoder

    def decode(self, input_buf, params={}):  # noqa: B006 - the real signature
        if isinstance(input_buf, int):
            raise TypeError("fake: decode takes bytes")
        STATE.setdefault("decoded", []).append((self.name, len(input_buf)))
        result = self._decoder(bytes(input_buf))
        return None if result is None else bytes(result)


class Architecture:
    def __init__(self, name: str = "x86_64", address_size: int = 8,
                 endianness: Endianness = Endianness.LittleEndian) -> None:
        self.name = name
        self.address_size = address_size
        self.endianness = endianness

    def __repr__(self) -> str:
        return f"<arch: {self.name}>"


class _PlatformMetaClass(type):
    def __getitem__(cls, value):
        facts = STATE["platforms"].get(str(value))
        if facts is None:
            raise KeyError(f"fake: no platform named {value!r}")
        return Platform(str(value), Architecture(*facts))

    def __contains__(cls, name: object) -> bool:
        return isinstance(name, str) and name in STATE["platforms"]


class Platform(metaclass=_PlatformMetaClass):
    def __init__(self, name: str, arch: Optional[Architecture] = None) -> None:
        self.name = name
        self.arch = arch

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Platform) and other.name == self.name

    def __hash__(self) -> int:
        return hash(self.name)

    def __repr__(self) -> str:
        return f"<platform: {self.name}>"


# --------------------------------------------------------------------------- types and symbols


class Type:
    """A type: ``kind`` is ``array`` or ``primitive``; ``width`` its size in bytes."""

    def __init__(self, kind: str, width: int, text: str = "", count: int = 0, element: Optional["Type"] = None,
                 signed: bool = False) -> None:
        self.kind = kind
        self.width = width
        self.text = text
        self.count = count
        self.element = element
        self.signed = signed

    @staticmethod
    def array(type: "Type", count: int) -> "Type":
        if not isinstance(type, Type) or not isinstance(count, int) or count < 0:
            raise TypeError("Type.array needs a Type and a count")
        return Type("array", type.width * count, f"{type.text}[{count:#x}]", count, type)

    @staticmethod
    def char(alternate_name: str = "") -> "Type":
        return Type("primitive", 1, alternate_name or "char", signed=True)

    @staticmethod
    def int(width: int, sign: bool = True, alternate_name: str = "") -> "Type":
        if width not in (1, 2, 4, 8, 16):
            raise ValueError("unsupported integer width")
        return Type("primitive", width, alternate_name or f"{'' if sign else 'u'}int{8 * width}_t", signed=sign)

    def __str__(self) -> str:
        return self.text

    def __repr__(self) -> str:
        return f"<type: {self.text}>"


class CoreSymbol:
    def __init__(self, sym_type: SymbolType, addr: int, short_name: str, full_name: Optional[str] = None,
                 raw_name: Optional[str] = None, binding: Optional[SymbolBinding] = None, namespace: Any = None,
                 ordinal: int = 0, auto: bool = False) -> None:
        if isinstance(sym_type, str):
            sym_type = SymbolType[sym_type]
        self.type = SymbolType(sym_type)
        self.address = addr
        self.short_name = short_name
        self.full_name = full_name if full_name is not None else short_name
        self.raw_name = raw_name if raw_name is not None else self.full_name
        self.binding = binding if binding is not None else SymbolBinding.NoBinding
        self.namespace = namespace
        self.ordinal = ordinal
        self.auto = auto

    @property
    def name(self) -> str:
        return self.raw_name

    def __repr__(self) -> str:
        return f"<{self.type.name}: {self.name!r} @ {self.address:#x}{' (auto)' if self.auto else ''}>"


class Symbol(CoreSymbol):
    def __init__(self, sym_type, addr, short_name, full_name=None, raw_name=None, binding=None, namespace=None,
                 ordinal=0):
        if not isinstance(short_name, str):
            raise TypeError("symbol names are strings")
        if not isinstance(addr, int) or addr < 0 or addr >> 64:
            raise ValueError("symbol addresses are 64-bit unsigned integers")
        super().__init__(sym_type, addr, short_name, full_name, raw_name, binding, namespace, ordinal, auto=False)


def auto_symbol(sym_type: SymbolType, addr: int, name: str) -> CoreSymbol:
    """Test helper: a symbol as analysis or a loader would create it."""
    return CoreSymbol(sym_type, addr, name, auto=True)


# --------------------------------------------------------------------------- segments, sections, memory map


class Segment:
    def __init__(self, start: int, length: int,
                 flags: int = SegmentFlag.SegmentReadable | SegmentFlag.SegmentExecutable,
                 data_length: Optional[int] = None) -> None:
        self._start = start
        self._length = length
        self._data_length = length if data_length is None else data_length
        self.flags = int(flags)

    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def length(self) -> int:
        return self._length

    @property
    def data_length(self) -> int:
        return self._data_length

    @property
    def executable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentExecutable)

    @property
    def readable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentReadable)

    @property
    def writable(self) -> bool:
        return bool(self.flags & SegmentFlag.SegmentWritable)

    def __repr__(self) -> str:
        return f"<segment: {self.start:#x}-{self.end:#x}>"


class Section:
    def __init__(self, name: str, start: int, length: int,
                 semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics) -> None:
        self._name = name
        self._start = start
        self._length = length
        self._semantics = semantics

    @property
    def name(self) -> str:
        return self._name

    @property
    def start(self) -> int:
        return self._start

    @property
    def length(self) -> int:
        return self._length

    @property
    def end(self) -> int:
        return self._start + self._length

    @property
    def semantics(self) -> SectionSemantics:
        return self._semantics


class MemoryRegionInfo:
    """A configured region: ``data`` is ``None`` for an unbacked region (``fill`` bytes)."""

    def __init__(self, name: str, start: int, length: int, flags: int, data: Optional[bytes], fill: int,
                 enabled: bool = True) -> None:
        self.name = name
        self.start = start
        self.length = length
        self.flags = int(flags)
        self.data = data
        self.fill = fill
        self.enabled = enabled

    @property
    def end(self) -> int:
        return self.start + self.length


class MemoryMap:
    """Live proxy to a view's memory regions (by name), as ``BinaryView.memory_map`` returns it."""

    def __init__(self, handle: "BinaryView") -> None:
        self.handle = handle

    @property
    def is_activated(self) -> bool:
        return self.handle.view_type != "Raw"

    def get_region(self, name: str) -> Optional[MemoryRegionInfo]:
        return self.handle._regions.get(name) if isinstance(name, str) else None

    def __contains__(self, name: str) -> bool:
        return isinstance(name, str) and name in self.handle._regions

    @property
    def regions(self) -> List[MemoryRegionInfo]:
        return list(self.handle._regions.values())

    def add_memory_region(self, name: str, start: int, source: Any = None, flags: SegmentFlag = 0, fill: int = 0,
                          length: Optional[int] = None) -> bool:
        if source is None:
            if length is None:
                raise ValueError("fake: an unbacked region needs a length")
            data, size = None, int(length)
        elif isinstance(source, (bytes, bytearray)):
            data, size = bytes(source), len(source)
        else:  # a str would be a file path for the real API: the plugin must never pass one
            raise NotImplementedError(f"fake: regions take bytes here, not {type(source).__name__}")
        view = self.handle
        if view.reject_regions or name in view._regions or size <= 0 or start < 0 or start + size > 1 << 64:
            return False
        view._regions[name] = MemoryRegionInfo(name, start, size, int(flags), data, fill)
        view.mutations.append(("region", name))
        return True

    def remove_memory_region(self, name: str) -> bool:
        removed = self.handle._regions.pop(name, None) is not None
        if removed:
            self.handle.mutations.append(("remove-region", name))
        return removed


class FileMetadata:
    _next_session = [1]

    def __init__(self, filename: str = "", raw: Optional["BinaryView"] = None) -> None:
        self.filename = filename
        self._raw = raw
        self._session_id = FileMetadata._next_session[0]
        FileMetadata._next_session[0] += 1

    @property
    def session_id(self) -> int:
        return self._session_id

    @property
    def raw(self) -> Optional["BinaryView"]:
        return self._raw


class DataVariable:
    def __init__(self, address: int, type_obj: Type, auto_discovered: bool = False) -> None:
        self.address = address
        self.type = type_obj
        self.auto_discovered = auto_discovered


class Function:
    def __init__(self, view: "BinaryView", start: int, platform: Optional[Platform] = None) -> None:
        self._view = view
        self._start = start
        self._platform = platform

    @property
    def start(self) -> int:
        return self._start

    @property
    def platform(self) -> Optional[Platform]:
        return self._platform

    def __repr__(self) -> str:
        return f"<func: {self._start:#x}>"


_METADATA_TYPES = (str, bytes, int, float, bool, list, tuple, dict)


def _unsigned(value: Any) -> Any:
    """What Binary Ninja keeps of a metadata value: ``Metadata(int)`` stores integers unsigned (ctypes wraps them)."""
    if isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value & ((1 << 64) - 1)
    if isinstance(value, (list, tuple)):
        return [_unsigned(item) for item in value]
    if isinstance(value, dict):
        return {key: _unsigned(item) for key, item in value.items()}
    return value


def _check_metadata(value: Any, depth: int = 0) -> None:
    if depth > 64:
        raise ValueError("metadata nests too deeply")
    if value is None or not isinstance(value, _METADATA_TYPES):
        raise ValueError(f"{type(value).__name__} cannot be stored as metadata")
    if isinstance(value, int) and not isinstance(value, bool) and not -(1 << 63) <= value < (1 << 64):
        raise ValueError("integer metadata must fit in 64 bits")
    if isinstance(value, (list, tuple)):
        for item in value:
            _check_metadata(item, depth + 1)
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError("metadata dictionary keys must be strings")
            _check_metadata(item, depth + 1)


class BinaryView:
    """A view with the subset of ``BinaryView`` used by the plugin.

    ``data`` mapped at ``start`` (plus ``pieces``, more ``(start, bytes)``
    the loader mapped) is what the view's loader put in memory; regions added
    through ``memory_map`` are layered on top.
    """

    def __init__(self, data: bytes = b"", *, start: int = 0, arch: Optional[Architecture] = None,
                 platform: Optional[Platform] = None, segments: Optional[Sequence[Segment]] = None,
                 sections: Optional[Sequence[Section]] = None, view_type: str = "Mapped",
                 filename: str = "sample.bin", parent_view: Optional["BinaryView"] = None,
                 raw: Optional["BinaryView"] = None, pieces: Sequence[Tuple[int, bytes]] = (),
                 no_arch: bool = False) -> None:
        self._pieces: List[Tuple[int, bytes]] = ([(start, bytes(data))] if data else []) + \
            [(s, bytes(d)) for s, d in pieces]
        self._start = min([s for s, _d in self._pieces] or [start])
        self._arch = None if no_arch else arch if arch is not None else Architecture()
        self._platform = platform
        self.view_type = view_type
        self.file = FileMetadata(filename, raw)
        self.parent_view = parent_view
        self._segments = list(segments) if segments is not None else [Segment(s, len(d)) for s, d in self._pieces]
        self._sections: Dict[str, Section] = {s.name: s for s in (sections or [])}
        self._regions: Dict[str, MemoryRegionInfo] = {}
        self.comments: Dict[int, str] = {}
        self._functions: Dict[int, Function] = {}
        self._user_symbols: Dict[int, CoreSymbol] = {}
        self._auto_symbols: Dict[int, CoreSymbol] = {}
        self._metadata: Dict[str, Any] = {}
        self.data_vars: Dict[int, DataVariable] = {}
        self.undo_groups = 0
        self.open_undo: Optional[str] = None
        self.mutations: List[tuple] = []
        self.reads: List[tuple] = []
        self.reverted = 0
        self.bulk_depth = 0
        self.bulk_blocks = 0
        self.analysis_updates = 0
        self.reject_regions = False  # test switch: add_memory_region returns False
        self.undo_skips_memory_map = False  # test switch: undo leaves regions, platform and architecture alone
        self._snapshots: List[tuple] = []
        self._bulk_symbols: Optional[tuple] = None

    # -- state snapshots for revert
    def _snapshot(self) -> tuple:
        return (dict(self._user_symbols), dict(self.comments), dict(self._functions), dict(self.data_vars),
                dict(self._metadata), dict(self._regions), dict(self._sections), self._platform, self._arch)

    def _restore(self, snap: tuple) -> None:
        kept = (self._regions, self._platform, self._arch)
        (self._user_symbols, self.comments, self._functions, self.data_vars, self._metadata, self._regions,
         self._sections, self._platform, self._arch) = snap
        if self.undo_skips_memory_map:
            self._regions, self._platform, self._arch = kept
        self.reverted += 1

    def state(self) -> tuple:
        """Test helper: everything a command may change, for before/after comparisons."""
        return (sorted((a, s.name, int(s.type)) for a, s in self._user_symbols.items()), sorted(self.comments.items()),
                sorted((a, getattr(f.platform, "name", None)) for a, f in self._functions.items()),
                sorted((a, str(v.type)) for a, v in self.data_vars.items()), json.dumps(self._metadata, sort_keys=True),
                sorted((n, r.start, r.length, r.flags) for n, r in self._regions.items()),
                sorted((n, s.start, s.length) for n, s in self._sections.items()),
                getattr(self._platform, "name", None), [bytes(d) for _s, d in self._pieces],
                getattr(self._arch, "name", None))

    # -- geometry / bytes
    @property
    def start(self) -> int:
        return self._start

    @property
    def end(self) -> int:
        return max([s + len(d) for s, d in self._pieces] or [self._start])

    @property
    def length(self) -> int:
        return self.end - self.start

    def __len__(self) -> int:
        return self.length

    @property
    def arch(self) -> Optional[Architecture]:
        return self._arch

    @arch.setter
    def arch(self, value: Optional[Architecture]) -> None:
        self._arch = value
        self.mutations.append(("arch", getattr(value, "name", None)))

    @property
    def address_size(self) -> int:
        return self.arch.address_size if self.arch is not None else 8

    @property
    def endianness(self) -> Endianness:
        return self.arch.endianness if self.arch is not None else Endianness.LittleEndian

    @property
    def platform(self) -> Optional[Platform]:
        return self._platform

    @platform.setter
    def platform(self, value: Optional[Platform]) -> None:
        self._platform = value
        self.mutations.append(("platform", getattr(value, "name", None)))

    @property
    def memory_map(self) -> MemoryMap:
        return MemoryMap(self)

    def _chunk_at(self, addr: int, wanted: int) -> Optional[bytes]:
        regions = list(self._regions.values())
        for number in range(len(regions) - 1, -1, -1):
            region = regions[number]
            if region.start <= addr < region.end:
                limit = region.end
                for later in regions[number + 1:]:
                    if addr < later.start < limit:
                        limit = later.start
                size = min(wanted, limit - addr)
                if region.data is None:
                    return bytes([region.fill & 0xFF]) * size
                offset = addr - region.start
                return region.data[offset:offset + size]
        for start, data in self._pieces:
            if start <= addr < start + len(data):
                limit = start + len(data)
                for region in regions:
                    if addr < region.start < limit:
                        limit = region.start
                offset = addr - start
                return data[offset:offset + min(wanted, limit - addr)]
        return None

    def read(self, addr: int, length: int) -> bytes:
        self.reads.append((addr, length))
        out = bytearray()
        while len(out) < length:
            chunk = self._chunk_at(addr + len(out), length - len(out))
            if not chunk:
                break
            out += chunk
        return bytes(out)

    def _mapped(self, addr: int) -> bool:
        return self._chunk_at(addr, 1) is not None

    @property
    def segments(self) -> List[Segment]:
        return list(self._segments) + [Segment(r.start, r.length, r.flags, 0 if r.data is None else r.length)
                                       for r in self._regions.values()]

    @property
    def sections(self) -> Dict[str, Section]:
        return dict(self._sections)

    def get_section_by_name(self, name: str) -> Optional[Section]:
        return self._sections.get(name)

    def add_user_section(self, name: str, start: int, length: int,
                         semantics: SectionSemantics = SectionSemantics.DefaultSectionSemantics, type: str = "",
                         align: int = 1, entry_size: int = 1, linked_section: str = "", info_section: str = "",
                         info_data: int = 0) -> None:
        if not isinstance(semantics, SectionSemantics):
            raise TypeError("semantics must be a SectionSemantics")
        self._sections[name] = Section(name, start, length, semantics)
        self.mutations.append(("section", name))

    # -- functions
    @property
    def functions(self) -> List[Function]:
        return [self._functions[a] for a in sorted(self._functions)]

    def get_function_at(self, addr: int, plat: Optional[Platform] = None) -> Optional[Function]:
        found = self._functions.get(addr)
        if found is None or (plat is not None and found.platform != plat):
            return None
        return found

    def create_user_function(self, addr: int, plat: Optional[Platform] = None) -> Optional[Function]:
        if plat is None and self._platform is None:
            raise ValueError("a function needs a platform")
        if not self._mapped(addr):
            return None
        function = Function(self, addr, plat if plat is not None else self._platform)
        self._functions[addr] = function
        self.mutations.append(("function", addr))
        return function

    def add_fake_function(self, start: int, platform: Optional[Platform] = None) -> Function:
        """Test helper (not part of the real API): a function found by analysis."""
        function = Function(self, start, platform or self._platform)
        self._functions[start] = function
        return function

    # -- symbols
    @contextmanager
    def bulk_modify_symbols(self):
        if not self.bulk_depth:
            self._bulk_symbols = (dict(self._user_symbols), dict(self._auto_symbols))
        self.bulk_depth += 1
        self.bulk_blocks += 1
        try:
            yield
        finally:
            self.bulk_depth -= 1
            if not self.bulk_depth:
                self._bulk_symbols = None

    def define_user_symbol(self, sym: CoreSymbol) -> None:
        if not isinstance(sym, CoreSymbol):
            raise TypeError("define_user_symbol needs a Symbol")
        self._user_symbols[sym.address] = sym
        self.mutations.append(("symbol", sym.address))

    def define_auto_symbol(self, sym: CoreSymbol) -> None:
        sym.auto = True
        self._auto_symbols[sym.address] = sym

    def get_symbol_at(self, addr: int, namespace: Any = None) -> Optional[CoreSymbol]:
        user, auto = self._bulk_symbols if self._bulk_symbols is not None else (self._user_symbols,
                                                                                self._auto_symbols)
        return user.get(addr) or auto.get(addr)  # stale inside bulk_modify_symbols, as documented

    def get_symbols(self, start: Optional[int] = None, length: Optional[int] = None,
                    namespace: Any = None) -> List[CoreSymbol]:
        addresses = sorted(set(self._user_symbols) | set(self._auto_symbols))
        return [self.get_symbol_at(a) for a in addresses]

    # -- metadata
    def store_metadata(self, key: str, md: Any,
                       flags: Any = MetadataStoreFlag.MetadataStorePersistent
                       | MetadataStoreFlag.MetadataStoreMarksAnalysisChanged,
                       isAuto: Optional[bool] = None) -> None:
        _check_metadata(md)
        self._metadata[key] = json.loads(json.dumps(_unsigned(md)))
        self.metadata_flags = flags

    def query_metadata(self, key: str) -> Any:
        if key not in self._metadata:
            raise KeyError(key)
        return self._metadata[key]

    # -- comments
    def get_comment_at(self, addr: int) -> str:
        return self.comments.get(addr, "")

    def set_comment_at(self, addr: int, comment: str) -> None:
        self.mutations.append(("comment", addr))
        self.comments[addr] = comment

    # -- undo (an exception inside a transaction reverts it, as in Binary Ninja)
    @contextmanager
    def undoable_transaction(self):
        self.undo_groups += 1
        self.open_undo = "transaction"
        snap = self._snapshot()
        try:
            yield
        except Exception:
            self._restore(snap)
            raise
        finally:
            self.open_undo = None

    def begin_undo_actions(self, anonymous_allowed: bool = True) -> str:
        self.open_undo = f"undo-{self.undo_groups}"
        self._snapshots.append(self._snapshot())
        return self.open_undo

    def commit_undo_actions(self, id: Optional[str] = None) -> None:
        self.undo_groups += 1
        self.open_undo = None
        if self._snapshots:
            self._snapshots.pop()

    def revert_undo_actions(self, id: Optional[str] = None) -> None:
        self.open_undo = None
        if self._snapshots:
            self._restore(self._snapshots.pop())

    # -- types
    def define_user_data_var(self, addr: int, var_type: Any, name: Any = None) -> Optional[DataVariable]:
        if not isinstance(var_type, Type):
            raise TypeError("define_user_data_var needs a Type here")
        self.data_vars[addr] = DataVariable(addr, var_type, False)
        self.mutations.append(("data_var", addr))
        return self.data_vars[addr]

    def get_data_var_at(self, addr: int) -> Optional[DataVariable]:
        return self.data_vars.get(addr)

    # -- analysis and reports
    def update_analysis(self) -> None:
        self.analysis_updates += 1

    def show_markdown_report(self, title: str, contents: str, plaintext: str = "") -> None:
        REPORTS.append((self, title, contents, plaintext))


FakeBinaryView = BinaryView

reset()
