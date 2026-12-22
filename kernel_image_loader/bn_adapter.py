"""Binary Ninja glue: read the file behind a view, and apply a load plan (regions, names, types) to the view."""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import binaryninja as bn

from .core.errors import AnalysisCancelled
from .core.model import Analysis, LoadPlan, PlannedRegion, TableLabel, ViewFacts
from .core.report import (METADATA_FORMAT, METADATA_VERSION, alias_comment, banner_comment, base_comment,
                          metadata_summary, plain, strip_comment)

__all__ = ["LOGGER_NAME", "MAX_SOURCE_BYTES", "METADATA_KEY", "REGION_PREFIX", "SECTION_PREFIX", "ApplyOptions",
           "ApplySummary", "SourceTooLarge", "already_mapped", "apply_analysis", "check_view", "conflict", "decoders",
           "log", "merge_comment", "post_to_main_thread", "read_source", "short_read_note", "show_message",
           "show_report", "source_view", "stored_state", "ui_enabled", "view_facts"]

LOGGER_NAME = "Kernel Image Loader"
#: Where the versioned summary of the last load is stored (``bv.query_metadata``).
METADATA_KEY = "kernel_image_loader.state"
#: The largest file read into memory (a vmlinux with DWARF is larger and already has its symbols).
MAX_SOURCE_BYTES = 512 << 20
READ_CHUNK = 4 << 20
REGION_PREFIX = "kernel-image-loader:"
SECTION_PREFIX = "kernel:"
MAX_LOGGED_ERRORS = 20
#: Edits made between two cancellation polls.
_POLL = 1024
#: Binary Ninja transforms the core may use: core codec name -> transform name.
TRANSFORMS = (("zstd", "Zstd"), ("xz", "XZ"))

Progress = Optional[Callable[[str], None]]
Cancelled = Optional[Callable[[], bool]]


# --------------------------------------------------------------------------- logging / UI


def log(level: str, message: str) -> None:
    writer = {"debug": bn.log_debug, "info": bn.log_info, "warn": bn.log_warn, "error": bn.log_error}[level]
    writer(message, LOGGER_NAME)


def ui_enabled() -> bool:
    check = getattr(bn, "core_ui_enabled", None)
    try:
        return bool(check()) if callable(check) else False
    except Exception:  # a UI probe must never break a command
        return False


def show_message(title: str, text: str, *, error: bool = False, warning: bool = False) -> None:
    if error:
        icon = bn.MessageBoxIcon.ErrorIcon
    elif warning:
        icon = bn.MessageBoxIcon.WarningIcon
    else:
        icon = bn.MessageBoxIcon.InformationIcon
    bn.show_message_box(title, text, bn.MessageBoxButtonSet.OKButtonSet, icon)


def post_to_main_thread(action: Callable[[], None]) -> None:
    """Run ``action`` on the UI thread without waiting for it (a dialog then never holds a worker thread).

    Headless, or when the UI cannot take it, ``action`` runs right here.
    Whatever ``action`` raises is logged, never propagated.
    """
    def guarded() -> None:
        try:
            action()
        except Exception as exc:  # a dialog that fails must not break the caller or the UI thread
            log("error", f"showing a message failed: {exc}")

    poster = getattr(bn, "execute_on_main_thread", None)
    if ui_enabled() and callable(poster):
        try:
            poster(guarded)
            return
        except Exception as exc:  # an API difference: show it from this thread instead
            log("debug", f"execute_on_main_thread is not usable: {exc}")
    guarded()


def show_report(bv, title: str, markdown: str, plaintext: str) -> None:
    shower = getattr(bv, "show_markdown_report", None) if bv is not None else None
    if callable(shower):
        shower(title, markdown, plaintext)
    else:
        bn.show_markdown_report(title, markdown, plaintext)


# --------------------------------------------------------------------------- reading the file


class SourceTooLarge(ValueError):
    """The file behind the view is larger than :data:`MAX_SOURCE_BYTES`."""


def source_view(bv):
    """The view holding the file's bytes: the Raw view (``bv.file.raw``), else the top of the parent chain.

    ``bv`` itself when it has neither.
    """
    try:
        raw = bv.file.raw
    except Exception:  # an API difference or a closed file: fall back to the parents
        raw = None
    if raw is not None:
        return raw
    view = bv
    for _depth in range(16):
        parent = getattr(view, "parent_view", None)
        if parent is None:
            break
        view = parent
    return view


def short_read_note(read: int, length: int) -> str:
    """The warning for a file that could not be read in full."""
    return (f"only {read} of the file's {length} bytes could be read; the analysis covers those bytes only (the "
            "Input size is the part that was read)")


def read_source(bv, *, max_bytes: int = MAX_SOURCE_BYTES, progress: Progress = None,
                cancelled: Cancelled = None, notes: Optional[List[str]] = None) -> bytes:
    """Every byte of the file behind ``bv``, read in 4 MiB chunks (cancellable).

    When the view returns fewer bytes than its length, the bytes read so far
    are returned and :func:`short_read_note` is appended to ``notes``.
    """
    view = source_view(bv)
    start = int(view.start)
    length = int(view.end) - start
    if length > max_bytes:
        raise SourceTooLarge(f"the file is {length} bytes; files larger than {max_bytes} bytes are not read (a "
                             "vmlinux with debug information already has its symbols)")
    chunks: List[bytes] = []
    for offset in range(0, max(0, length), READ_CHUNK):
        if cancelled is not None and cancelled():
            raise AnalysisCancelled("cancelled while reading the file")
        if progress is not None:
            progress(f"Reading the file ({offset >> 20} of {length >> 20} MiB)")
        wanted = min(READ_CHUNK, length - offset)
        chunk = bytes(view.read(start + offset, wanted) or b"")
        chunks.append(chunk)
        if len(chunk) < wanted:
            log("warn", f"only {offset + len(chunk)} of the file's {length} bytes could be read")
            if notes is not None:
                notes.append(short_read_note(offset + len(chunk), length))
            break
    return b"".join(chunks)


def view_facts(bv) -> ViewFacts:
    platform = getattr(bv, "platform", None)
    size = getattr(bv, "address_size", None)
    return ViewFacts(str(getattr(platform, "name", "")) or None if platform is not None else None,
                     int(size) if size in (4, 8) else None,
                     getattr(bv, "endianness", None) == bn.Endianness.BigEndian)


def decoders() -> Dict[str, Callable[[bytes, int], bytes]]:
    """The Binary Ninja transforms available as decoders for the core (zstd, and xz filters Python lacks)."""
    found: Dict[str, Callable[[bytes, int], bytes]] = {}
    for codec, name in TRANSFORMS:
        try:
            transform = bn.Transform[name]
        except KeyError:
            continue
        except Exception as exc:  # an API difference: the codec is reported as unavailable
            log("debug", f"the {name} transform is not usable: {exc}")
            continue
        found[codec] = _decoder(transform, name)
    return found


def _decoder(transform, name: str) -> Callable[[bytes, int], bytes]:
    """A core decoder backed by a Binary Ninja transform.

    The transform cannot be capped, so it ignores ``max_out``: the core calls
    it only for a stream whose output it has already bounded from the
    headers (zstd block sizes, the LZMA2 chunk sizes of an xz stream) to at
    most ``max_out``, and checks the length of what comes back.
    """
    def decode(stream: bytes, max_out: int) -> bytes:
        result = transform.decode(stream)
        if result is None:
            raise ValueError(f"Binary Ninja's {name} transform could not decode the stream")
        return bytes(result)
    return decode


# --------------------------------------------------------------------------- checks


def _platform(name: str):
    try:
        return bn.Platform[name]
    except KeyError:
        return None


def check_view(bv, plan: LoadPlan) -> Optional[str]:
    """Why the plan cannot be applied to ``bv`` (with what to do instead), or ``None`` when it can."""
    base = plan.anchor_address()
    guidance = (f"Open the file with File > Open with Options and choose the Mapped view with platform "
                f"{plan.platform or '<the kernel platform>'} (or keep the view Binary Ninja offers for the format), "
                f"then run Load Kernel Image again; the kernel is added at its link address {base:#x}.")
    memory_map = getattr(bv, "memory_map", None)
    if getattr(bv, "view_type", "") == "Raw" or (memory_map is not None and not memory_map.is_activated):
        return f"This is the Raw view, which cannot map the kernel. {guidance}"
    if plan.platform is None:
        machine = plan.machine or "unknown"
        return (f"Binary Ninja has no platform for this {8 * plan.pointer_size}-bit "
                f"{'big' if plan.big_endian else 'little'}-endian kernel (architecture: {machine}). Set Settings > "
                "Kernel Image Loader > Platform override (kernel_image_loader.platform) to a platform name, or "
                "open the file with a platform chosen in Open with Options. The report lists the symbols.")
    if _platform(plan.platform) is None:
        return (f"The platform {plan.platform} is not available in this Binary Ninja. Set Settings > Kernel Image "
                "Loader > Platform override (kernel_image_loader.platform) to one that is.")
    if plan.thumb_platform is not None and _platform(plan.thumb_platform) is None:
        return f"The platform {plan.thumb_platform} for the kernel's Thumb-2 functions is not available."
    size = getattr(bv, "address_size", 8)
    if size < plan.pointer_size:
        return f"This view has {8 * size}-bit addresses; the kernel is {8 * plan.pointer_size}-bit. {guidance}"
    if (getattr(bv, "endianness", None) == bn.Endianness.BigEndian) != plan.big_endian:
        return (f"This view is {'big' if not plan.big_endian else 'little'}-endian; the kernel is "
                f"{'big' if plan.big_endian else 'little'}-endian. {guidance}")
    return None


def _overlaps(bv, start: int, end: int) -> bool:
    """Whether the view's segments or enabled memory regions (other than this plugin's) cover any of [start, end)."""
    for segment in list(getattr(bv, "segments", None) or []):
        if segment.start < end and start < segment.end:
            return True
    memory_map = getattr(bv, "memory_map", None)
    for region in list(getattr(memory_map, "regions", None) or []):
        if str(getattr(region, "name", "")).startswith(REGION_PREFIX) or not getattr(region, "enabled", True):
            continue
        if region.start < end and start < region.start + region.length:
            return True
    return False


def conflict(bv, analysis: Analysis) -> Optional[str]:
    """Why the kernel cannot be added to ``bv``: the view maps other bytes where its code or tables belong."""
    plan = analysis.plan
    if plan is None or already_mapped(bv, analysis):
        return None
    memory_map = getattr(bv, "memory_map", None)
    probes = [probe.address for probe in plan.probes]
    for region in plan.regions:
        if memory_map is not None and memory_map.get_region(REGION_PREFIX + region.name) is not None:
            continue
        essential = region.x or any(region.start <= address < region.end for address in probes)
        if essential and _overlaps(bv, region.start, region.end):
            return (f"This view already maps other bytes at the kernel's address {region.start:#x} ({region.name}). "
                    "Open the file with File > Open with Options at another image base (the kernel is added at its "
                    "link address), then run Load Kernel Image again.")
    return None


def already_mapped(bv, analysis: Analysis) -> bool:
    """Whether every probe address of the plan already shows the kernel's bytes in ``bv``."""
    plan, payload = analysis.plan, analysis.payload
    if plan is None or payload is None or not plan.probes:
        return False
    for probe in plan.probes:
        expected = payload.data[probe.offset:probe.offset + 256]
        try:
            actual = bytes(bv.read(probe.address, len(expected)) or b"")
        except Exception:  # an unmapped address
            return False
        if actual != expected:
            return False
    return True


# --------------------------------------------------------------------------- applying


@dataclass(frozen=True)
class ApplyOptions:
    create_functions: bool = True


@dataclass
class ApplySummary:
    already_mapped: bool = False
    regions_added: int = 0
    regions_existing: int = 0
    regions_overlapping: int = 0
    sections_added: int = 0
    sections_existing: int = 0
    functions_created: int = 0
    functions_existing: int = 0
    symbols_defined: int = 0
    names_kept: int = 0
    data_typed: int = 0
    data_kept: int = 0
    comments: int = 0
    platform_set: bool = False
    arch_set: bool = False
    unmapped_skipped: int = 0
    errors: int = 0
    cancelled: bool = False
    reverted: bool = False

    def changed(self) -> bool:
        """Whether this run changed the view (beyond the stored summary)."""
        return bool(self.regions_added or self.sections_added or self.functions_created or self.symbols_defined or
                    self.data_typed or self.comments or self.platform_set or self.arch_set)

    def rows(self, options: Optional[ApplyOptions] = None) -> List[Tuple[str, str]]:
        on = options or ApplyOptions()
        rows = [("Kernel already mapped in this view", "yes" if self.already_mapped else "no"),
                ("Memory regions added", str(self.regions_added)),
                ("Memory regions already present", str(self.regions_existing)),
                ("Regions skipped (they overlap the view's own mapping)", str(self.regions_overlapping)),
                ("Sections added", str(self.sections_added))]
        if on.create_functions:
            rows += [("Functions created", str(self.functions_created)),
                     ("Functions already present", str(self.functions_existing))]
        rows += [("Symbols defined", str(self.symbols_defined)),
                 ("Existing names kept", str(self.names_kept)),
                 ("Symbols skipped (their region was not added)", str(self.unmapped_skipped)),
                 ("Data variables typed", str(self.data_typed)),
                 ("Data variables typed by the user, kept", str(self.data_kept)),
                 ("Comments added or updated", str(self.comments)),
                 ("View platform set", "yes" if self.platform_set else "no"),
                 ("View architecture set", "yes" if self.arch_set else "no"),
                 (f"Errors (see the log; the first {MAX_LOGGED_ERRORS} are listed)", str(self.errors))]
        return rows


class _UndoState:
    reverted = False


#: A name lookup that failed: nothing is defined at that address.
_UNREADABLE = object()


@contextmanager
def _undo_group(bv) -> Iterator[_UndoState]:
    """One undo step; an exception inside reverts every change made in it (where the API allows)."""
    state = _UndoState()
    transaction = getattr(bv, "undoable_transaction", None)
    if callable(transaction):
        try:
            with transaction():
                yield state
        except Exception:
            state.reverted = True
            raise
        return
    begin = getattr(bv, "begin_undo_actions", None)
    token = begin() if callable(begin) else None
    try:
        yield state
    except Exception:
        revert = getattr(bv, "revert_undo_actions", None)
        if callable(revert):
            revert(token)
            state.reverted = True
        else:
            _commit(bv, token)
        raise
    _commit(bv, token)


def _commit(bv, token) -> None:
    commit = getattr(bv, "commit_undo_actions", None)
    if callable(commit):
        commit(token)


def merge_comment(existing: Optional[str], lines: Union[str, List[str]]) -> str:
    """Replace earlier ``[kernel-image-loader]`` lines of ``existing`` with ``lines``; keep everything else."""
    kept = strip_comment(existing)
    new = [lines] if isinstance(lines, str) else list(lines)
    return "\n".join(([kept] if kept else []) + new)


def _flags(region: PlannedRegion) -> int:
    flags = bn.SegmentFlag.SegmentReadable
    if region.w:
        flags |= bn.SegmentFlag.SegmentWritable
    if region.x:
        flags |= bn.SegmentFlag.SegmentExecutable | bn.SegmentFlag.SegmentContainsCode
    if region.semantics != "code" or region.w:
        flags |= bn.SegmentFlag.SegmentContainsData
    return int(flags)


def _semantics(kind: str):
    if kind == "code":
        return bn.SectionSemantics.ReadOnlyCodeSectionSemantics
    if kind == "rodata":
        return bn.SectionSemantics.ReadOnlyDataSectionSemantics
    return bn.SectionSemantics.ReadWriteDataSectionSemantics


def _table_type(label: TableLabel):
    element = bn.Type.int(label.width, label.element == "sint")
    return bn.Type.array(element, label.count) if label.count else element


class _Writer:
    """Applies one plan and counts what happened; one failing edit never stops the others."""

    def __init__(self, bv, analysis: Analysis, summary: ApplySummary, cancelled: Cancelled) -> None:
        self.bv = bv
        self.analysis = analysis
        self.plan: LoadPlan = analysis.plan  # type: ignore[assignment]
        self.summary = summary
        self.cancelled = cancelled
        self.edits = 0
        #: Names of the regions this run added, and planned regions that were not added where the view shows
        #: other bytes (its own mapping): nothing of the kernel is named there.
        self.added: List[str] = []
        self.unmapped: List[Tuple[int, int]] = []

    def mapped(self, address: int) -> bool:
        """Whether names may go to ``address``: it is not inside a planned region the view maps other bytes for."""
        return not any(start <= address < end for start, end in self.unmapped)

    def _not_added(self, region: PlannedRegion) -> None:
        try:
            other = bool(self.bv.read(region.start, 1))
        except Exception:  # an unmapped address
            other = False
        if other:
            self.unmapped.append((region.start, region.end))

    def tick(self) -> None:
        self.edits += 1
        if self.edits % _POLL == 0 and self.cancelled is not None and self.cancelled():
            raise AnalysisCancelled("cancelled while applying")

    def check(self) -> None:
        if self.cancelled is not None and self.cancelled():
            raise AnalysisCancelled("cancelled while applying")

    def error(self, text: str) -> None:
        self.summary.errors += 1
        if self.summary.errors <= MAX_LOGGED_ERRORS:
            log("warn", text)
        elif self.summary.errors == MAX_LOGGED_ERRORS + 1:
            log("warn", f"more errors follow; only the first {MAX_LOGGED_ERRORS} are logged")

    def regions(self) -> None:
        payload = self.analysis.payload
        assert payload is not None
        memory_map = self.bv.memory_map
        for region in self.plan.regions:
            self.check()
            name = REGION_PREFIX + region.name
            if not 0 <= region.start < region.end <= 1 << 64:  # the core never plans one; ctypes would wrap it
                self.error(f"the region {name} ({region.start:#x}-{region.end:#x}) is outside the address space")
                continue
            try:
                if memory_map.get_region(name) is not None:
                    self.summary.regions_existing += 1
                    continue
                if _overlaps(self.bv, region.start, region.end):
                    self.summary.regions_overlapping += 1
                    self.unmapped.append((region.start, region.end))
                    log("warn", f"region {region.name} ({region.start:#x}-{region.end:#x}) overlaps the view's own "
                                "mapping and is not added; the kernel's names there are not applied")
                    continue
                flags = _flags(region)
                added = False
                if region.backed:
                    source = bytes(payload.data[region.offset:region.offset + region.backed])
                    if memory_map.add_memory_region(name, region.start, source=source, flags=flags):
                        self.added.append(name)
                        added = True
                if region.unbacked:
                    fill_name = name if not region.backed else name + ".bss"
                    if memory_map.add_memory_region(fill_name, region.start + region.backed, source=None, flags=flags,
                                                    length=region.unbacked):
                        self.added.append(fill_name)
                        added = True
                if added:
                    self.summary.regions_added += 1
                else:
                    self._not_added(region)
                    self.error(f"Binary Ninja did not add the region {name} at {region.start:#x}")
            except AnalysisCancelled:
                raise
            except Exception as exc:
                self._not_added(region)
                self.error(f"could not add the region {name} at {region.start:#x}: {exc}")

    def sections(self) -> None:
        for section in self.plan.sections:
            self.check()
            name = SECTION_PREFIX + section.name
            try:
                if self.bv.get_section_by_name(name) is not None:
                    self.summary.sections_existing += 1
                    continue
                self.bv.add_user_section(name, section.start, section.length, _semantics(section.semantics))
                self.summary.sections_added += 1
            except Exception as exc:
                self.error(f"could not add the section {name}: {exc}")

    def functions(self, platform, thumb) -> None:
        for symbol in self.plan.symbols:
            if symbol.kind != "function" or not self.mapped(symbol.address):
                continue
            self.tick()
            plat = thumb if symbol.thumb and thumb is not None else platform
            try:
                if self.bv.get_function_at(symbol.address, plat) is not None:
                    self.summary.functions_existing += 1
                    continue
                if self.bv.create_user_function(symbol.address, plat) is not None:
                    self.summary.functions_created += 1
                else:
                    self.error(f"Binary Ninja did not create a function at {symbol.address:#x}")
            except Exception as exc:
                self.error(f"could not create a function at {symbol.address:#x}: {exc}")

    def symbols(self) -> None:
        """Name the kallsyms symbols, then the tables the kernel does not name.

        Symbol getters return stale results inside ``bulk_modify_symbols``, so
        the existing names are read first and this run's own names are
        tracked: a table label at an address this run named keeps that name.
        """
        wanted: List[Tuple[int, str, Any, str]] = []
        for symbol in self.plan.symbols:
            if not self.mapped(symbol.address):
                self.summary.unmapped_skipped += 1
                continue
            kind = bn.SymbolType.FunctionSymbol if symbol.kind == "function" else bn.SymbolType.DataSymbol
            wanted.append((symbol.address, symbol.name, kind, f"{symbol.address:#x}"))
        for label in self.plan.table_labels:
            if not label.has_symbol and self.mapped(label.address):
                wanted.append((label.address, label.name, bn.SymbolType.DataSymbol, label.name))
        existing: Dict[int, Any] = {}
        for address, _name, _kind, what in wanted:
            self.tick()
            if address in existing:
                continue
            try:
                existing[address] = self.bv.get_symbol_at(address)
            except Exception as exc:
                existing[address] = _UNREADABLE
                self.error(f"could not read the name at {what}: {exc}")
        defined = set()
        with self.bv.bulk_modify_symbols():
            for address, name, kind, what in wanted:
                self.tick()
                current = existing[address]
                if address in defined or current is _UNREADABLE:
                    continue
                if current is not None:
                    if current.name != plain(name):
                        self.summary.names_kept += 1
                    continue
                try:
                    self.bv.define_user_symbol(bn.Symbol(kind, address, plain(name)))
                    defined.add(address)
                    self.summary.symbols_defined += 1
                except Exception as exc:
                    self.error(f"could not name {what}: {exc}")

    def data_var(self, address: int, make_type: Callable[[], Any], what: str) -> None:
        """Type ``address`` with ``make_type()``; building the type is inside the guard, like the edit itself."""
        try:
            type_obj = make_type()
            existing = self.bv.get_data_var_at(address)
            if existing is not None and str(existing.type) == str(type_obj):
                return  # typed like this already (an earlier run)
            if existing is not None and not getattr(existing, "auto_discovered", True):
                self.summary.data_kept += 1
                return
            self.bv.define_user_data_var(address, type_obj)
            self.summary.data_typed += 1
        except Exception as exc:
            self.error(f"could not type {what} at {address:#x}: {exc}")

    def types(self) -> None:
        banner = self.plan.banner
        if banner is not None and banner.address is not None and self.mapped(banner.address):
            # The whole C string: text, newline and NUL (the text alone when no NUL ended it within reach).
            size = banner.size or len(banner.text) + 1
            self.data_var(banner.address, lambda: bn.Type.array(bn.Type.char(), size), "linux_banner")
        for label in self.plan.table_labels:
            self.check()
            if self.mapped(label.address):
                self.data_var(label.address, lambda: _table_type(label), label.name)

    def comment(self, address: int, lines: List[str]) -> None:
        """Write this run's ``lines`` at ``address`` (one write; earlier runs' lines are replaced)."""
        try:
            existing = self.bv.get_comment_at(address) or ""
            merged = merge_comment(existing, [plain(line, 2048) for line in lines])
            if merged != existing:
                self.bv.set_comment_at(address, merged)
                self.summary.comments += 1
        except Exception as exc:
            self.error(f"could not comment {address:#x}: {exc}")

    def comments(self) -> None:
        collected: Dict[int, List[str]] = {}
        for symbol in self.plan.symbols:
            if symbol.aliases:
                collected.setdefault(symbol.address, []).append(alias_comment(symbol.aliases))
        banner = self.plan.banner
        if banner is not None and banner.address is not None:
            collected.setdefault(banner.address, []).append(banner_comment(banner))
        if self.plan.regions:
            collected.setdefault(self.plan.anchor_address(), []).append(base_comment(self.analysis))
        for address, lines in collected.items():
            self.tick()
            if self.mapped(address):
                self.comment(address, lines)

    def metadata(self, options: ApplyOptions) -> None:
        """Store the summary in the view (inside the undo step); a run that changed nothing does not dirty it."""
        try:
            value = metadata_summary(self.analysis, self.summary.rows(options))
            flags = getattr(bn, "MetadataStoreFlag", None)
            if flags is not None and not self.summary.changed():
                self.bv.store_metadata(METADATA_KEY, value, flags=flags.MetadataStorePersistent)
            else:
                self.bv.store_metadata(METADATA_KEY, value)
        except Exception as exc:
            log("debug", f"could not store metadata: {exc}")

    def undo_leftovers(self) -> None:
        """After a reverted run, remove what the undo step did not take back (regions, the platform and arch)."""
        try:
            memory_map = self.bv.memory_map
            for name in self.added:
                if memory_map.get_region(name) is not None:
                    memory_map.remove_memory_region(name)
            if self.summary.platform_set and getattr(self.bv, "platform", None) is not None:
                self.bv.platform = None
            if self.summary.arch_set and getattr(self.bv, "arch", None) is not None:
                self.bv.arch = None
        except Exception as exc:
            log("debug", f"could not remove what the cancelled run added: {exc}")


def apply_analysis(bv, analysis: Analysis, options: ApplyOptions = ApplyOptions(), *, progress: Progress = None,
                   cancelled: Cancelled = None) -> ApplySummary:
    """Map, name, type and comment the kernel of ``analysis`` in ``bv`` as one undo step.

    The caller checks the view first (:func:`check_view`).  Existing regions,
    sections, functions and names are kept, data the user typed differently
    is left alone and only ``[kernel-image-loader]`` comment lines are
    replaced.  Names, types and comments go only where the kernel's bytes
    are (a planned region that overlaps the view's own mapping is not added,
    and nothing is named inside it).  Symbols are defined before functions
    are created, so analysis starts with the names.  Cancelling reverts every
    change of the run where the API allows; regions, the platform and the
    architecture an undo step did not take back are removed afterwards.
    """
    plan = analysis.plan
    if plan is None or plan.platform is None or analysis.payload is None:
        raise ValueError("apply_analysis needs an analysis with a load plan and a platform")
    summary = ApplySummary()
    writer = _Writer(bv, analysis, summary, cancelled)
    platform = bn.Platform[plan.platform]
    thumb = bn.Platform[plan.thumb_platform] if plan.thumb_platform else None
    state = _UndoState()

    def step(text: str) -> None:
        if progress is not None:
            progress(text)

    try:
        with _undo_group(bv) as state:
            try:
                if getattr(bv, "platform", None) is None:
                    bv.platform = platform
                    summary.platform_set = True
                    if getattr(bv, "arch", None) is None:  # the platform setter does not set the architecture
                        bv.arch = platform.arch
                        summary.arch_set = True
                summary.already_mapped = already_mapped(bv, analysis)
                if not summary.already_mapped:
                    step("Mapping the kernel")
                    writer.regions()
                    step("Adding sections")
                    writer.sections()
                step(f"Naming {len(plan.symbols)} symbols")
                writer.symbols()
                step("Typing the banner and the kallsyms tables")
                writer.types()
                if options.create_functions:
                    step(f"Creating {plan.count('functions')} functions")
                    writer.functions(platform, thumb)
                step("Adding comments")
                writer.comments()
                writer.check()
                writer.metadata(options)
            except AnalysisCancelled:
                summary.cancelled = True
                raise
    except AnalysisCancelled:
        summary.reverted = state.reverted
        if summary.reverted:
            writer.undo_leftovers()
        log("warn", "cancelled while applying; every change of this run was undone" if summary.reverted else
            "cancelled while applying; the changes made so far are kept (use Undo to revert them)")
        return summary
    except Exception:
        # An unexpected failure reverts the undo step too: take back what it leaves behind, as for a cancel.
        summary.reverted = state.reverted
        if summary.reverted:
            writer.undo_leftovers()
        raise
    try:
        bv.update_analysis()
    except Exception as exc:
        log("debug", f"could not start the analysis: {exc}")
    return summary


# --------------------------------------------------------------------------- stored summary


def stored_state(bv) -> Optional[Dict[str, Any]]:
    """The summary the last load stored, or ``None`` (nothing stored, unreadable, or another or newer format)."""
    getter = getattr(bv, "query_metadata", None)
    if not callable(getter):
        return None
    try:
        value = getter(METADATA_KEY)
    except Exception:  # KeyError when absent; any other failure counts as absent too
        return None
    if not isinstance(value, dict) or value.get("format") != METADATA_FORMAT:
        return None
    version = value.get("version")
    if not isinstance(version, int) or isinstance(version, bool) or not 1 <= version <= METADATA_VERSION:
        return None
    return value
