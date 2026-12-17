"""The whole analysis: hash the input, unwrap candidates, find kallsyms, plan the load."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, List, Mapping, Optional

from .decompress import MAX_OUTPUT, Decoder
from .errors import ParseError
from .kallsyms import find_kallsyms
from .mapping import plan_load
from .model import Analysis, ViewFacts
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


def analyze(data: bytes, options: AnalyzeOptions = AnalyzeOptions(), decoders: Optional[Mapping[str, Decoder]] = None,
            progress: Progress = None, should_cancel: ShouldCancel = None) -> Analysis:
    """Find the kernel in ``data`` and plan how to load it.

    Every unwrapped candidate is searched for kallsyms in order (the input,
    the declared payload, then streams found by magic) until one has them.
    Problems with a candidate are collected in ``errors``; only
    :class:`~.errors.AnalysisCancelled` propagates.
    """
    if not isinstance(data, bytes):
        data = bytes(data)
    if progress is not None:
        progress("Hashing the input")
    sha256 = _sha256(data, should_cancel)
    errors: List[str] = []
    seen: List[str] = []
    view = options.view
    for payload in candidates(data, decoders, max_out=options.max_output, errors=errors,
                              should_cancel=should_cancel, progress=progress):
        description = payload.description
        seen.append(f"{description} ({len(payload.data)} bytes)")
        pointer_hint = payload.arch.bits // 8 if payload.arch.bits in (32, 64) else None
        endian_hint = payload.arch.big_endian
        if pointer_hint is None and view is not None and view.address_size in (4, 8) and \
                payload.arch.source == "none":
            pointer_hint = view.address_size
        if endian_hint is None and view is not None and payload.arch.source == "none":
            endian_hint = view.big_endian
        if progress is not None:
            progress(f"Searching {description} for kallsyms")
        try:
            kallsyms = find_kallsyms(payload.data, pointer_size_hint=pointer_hint, big_endian_hint=endian_hint,
                                     should_cancel=should_cancel, progress=progress)
        except ParseError as exc:
            errors.append(f"{description}: {exc}")
            continue
        try:
            plan = plan_load(payload, kallsyms, platform_override=options.platform_override, view=view,
                             should_cancel=should_cancel)
        except ParseError as exc:
            errors.append(f"{description}: {exc}")
            continue
        warnings = tuple(payload.warnings) + tuple(kallsyms.warnings) + tuple(plan.warnings)
        return Analysis(len(data), sha256, payload, kallsyms, plan, tuple(seen), warnings, tuple(errors))
    return Analysis(len(data), sha256, None, None, None, tuple(seen), (), tuple(errors))
