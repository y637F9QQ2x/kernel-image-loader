"""The whole analysis: hash the input, unwrap candidates, find kallsyms, plan the load."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, List, Mapping, Optional, Tuple

from .decompress import MAX_OUTPUT, Decoder
from .errors import ParseError
from .kallsyms import RELATIVE_MODES, find_kallsyms
from .mapping import PLATFORM_FACTS, plan_load
from .model import Analysis, ArchHint, ViewFacts
from .reader import poll
from .unwrap import candidates

__all__ = ["HASH_CHUNK", "AnalyzeOptions", "analyze"]

HASH_CHUNK = 4 << 20

Progress = Optional[Callable[[str], None]]
ShouldCancel = Optional[Callable[[], bool]]


@dataclass(frozen=True, slots=True)
class AnalyzeOptions:
    platform_override: Optional[str] = None
    max_output: int = MAX_OUTPUT
    view: Optional[ViewFacts] = None


def _sha256(data: bytes, should_cancel: ShouldCancel) -> str:
    digest = hashlib.sha256()
    view = memoryview(data)
    for start in range(0, len(view), HASH_CHUNK):
        poll(should_cancel)
        digest.update(view[start:start + HASH_CHUNK])
    return digest.hexdigest()


def _family(machine: Optional[str]) -> Optional[str]:
    return {"x86_64": "x86", "ppc64": "ppc"}.get(machine or "", machine)


def _hints(arch: ArchHint, view: Optional[ViewFacts]) -> Tuple[Optional[int], Optional[bool]]:
    """The pointer size and byte order to prefer when searching ``arch``'s payload for kallsyms.

    What the payload's headers say comes first.  The open view fills what
    they leave unknown when they name no architecture at all, or when the
    view's platform is one for the architecture they name (a RISC-V Image
    header has no pointer size; a view opened as linux-rv64gc has one).
    """
    pointer = arch.bits // 8 if arch.bits in (32, 64) else None
    big = arch.big_endian
    if view is None:
        return pointer, big
    facts = dict(PLATFORM_FACTS).get(view.platform) if view.platform else None
    if facts is not None and arch.machine is not None and _family(facts[0]) == _family(arch.machine):
        return (pointer if pointer is not None else facts[1] // 8), (big if big is not None else facts[2])
    if arch.source == "none":
        if pointer is None and view.address_size in (4, 8):
            pointer = view.address_size
        if big is None:
            big = view.big_endian
    return pointer, big


def _error(errors: List[str], text: str) -> None:
    """Record a candidate's problem once: the two cut-outs of an understated uImage share one description."""
    if text not in errors:
        errors.append(text)


def analyze(data: bytes, options: AnalyzeOptions = AnalyzeOptions(), decoders: Optional[Mapping[str, Decoder]] = None,
            progress: Progress = None, should_cancel: ShouldCancel = None) -> Analysis:
    """Find the kernel in ``data`` and plan how to load it.

    Every unwrapped candidate is searched for kallsyms in order (the input,
    the declared payload, then streams found by magic) until one has them.
    Problems with a candidate are collected in ``errors``; an unwrapping cap
    that left streams untried is also listed in ``warnings``; only
    :class:`~.errors.AnalysisCancelled` propagates.
    """
    if not isinstance(data, bytes):
        data = bytes(data)
    if progress is not None:
        progress("Hashing the input")
    sha256 = _sha256(data, should_cancel)
    errors: List[str] = []
    limits: List[str] = []
    seen: List[str] = []
    view = options.view
    for payload in candidates(data, decoders, max_out=options.max_output, errors=errors,
                              should_cancel=should_cancel, progress=progress, limits=limits):
        description = payload.description
        seen.append(f"{description} ({len(payload.data)} bytes)")
        pointer_hint, endian_hint = _hints(payload.arch, view)
        if progress is not None:
            progress(f"Searching {description} for kallsyms")
        try:
            kallsyms = find_kallsyms(payload.data, pointer_size_hint=pointer_hint, big_endian_hint=endian_hint,
                                     machine_hint=payload.arch.machine, should_cancel=should_cancel,
                                     progress=progress)
        except ParseError as exc:
            _error(errors, f"{description}: {exc}")
            continue
        try:
            plan = plan_load(payload, kallsyms, platform_override=options.platform_override, view=view,
                             should_cancel=should_cancel)
        except ParseError as exc:
            _error(errors, f"{description}: {exc}")
            continue
        inferred: Tuple[str, ...] = ()
        if pointer_hint is None and kallsyms.layout.address_mode in RELATIVE_MODES:
            inferred = (f"the {kallsyms.layout.address_mode} kallsyms tables do not record the pointer size and "
                        f"nothing in the image names it; a {8 * kallsyms.layout.pointer_size}-bit kernel was "
                        "inferred (open the file with the kernel's platform in Open with Options to decide it)",)
        warnings = tuple(payload.warnings) + tuple(kallsyms.warnings) + tuple(plan.warnings) + inferred
        return Analysis(len(data), sha256, payload, kallsyms, plan, tuple(seen), warnings + tuple(limits),
                        tuple(errors))
    return Analysis(len(data), sha256, None, None, None, tuple(seen), tuple(limits), tuple(errors))
