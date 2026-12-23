"""Reports (Markdown and plain text), comment lines and the summary stored in the view's metadata."""

from __future__ import annotations

import unicodedata
from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .model import Analysis, Banner, LoadPlan

__all__ = ["COMMENT_PREFIX", "MAX_LISTED", "METADATA_FORMAT", "METADATA_VERSION", "alias_comment", "banner_comment",
           "base_comment", "markdown_report", "md_escape", "metadata_summary", "plain", "plaintext_report",
           "strip_comment", "type_counts"]

COMMENT_PREFIX = "[kernel-image-loader]"
METADATA_FORMAT = "kernel-image-loader-state"
METADATA_VERSION = 1
#: Symbols listed in a report.
MAX_LISTED = 50
#: Names listed in one alias comment.
MAX_ALIASES_SHOWN = 8
MAX_SHOWN = 256
_MD_SPECIAL = "\\`*_[]<>|#!~&"
_TYPE_NAMES = (("T", "global text"), ("t", "local text"), ("W", "weak"), ("w", "weak"), ("D", "global data"),
               ("d", "local data"), ("R", "global read-only data"), ("r", "local read-only data"),
               ("B", "global bss"), ("b", "local bss"), ("V", "weak object"), ("v", "weak object"),
               ("A", "absolute"), ("a", "absolute"))


def _clean(text: object) -> str:
    """``text`` with control characters escaped and format (bidi, zero-width) characters removed."""
    out = []
    for char in str(text):
        code = ord(char)
        if code < 0x20 or code == 0x7F or 0x80 <= code < 0xA0:
            out.append(f"\\x{code:02x}")
        elif unicodedata.category(char) in ("Cf", "Zl", "Zp"):
            continue
        else:
            out.append(char)
    return "".join(out)


def plain(text: object, limit: int = 1024) -> str:
    """``text`` on one line: control characters escaped, bidi characters dropped, cut to ``limit`` characters."""
    cleaned = _clean(str(text)[:limit + 1])
    return cleaned if len(cleaned) <= limit else cleaned[:limit] + "..."


def md_escape(text: object, limit: int = MAX_SHOWN) -> str:
    """``text`` (from the image) as inert Markdown on one line."""
    return "".join("\\" + char if char in _MD_SPECIAL else char for char in plain(text, limit))


def strip_comment(text: Optional[str]) -> str:
    """``text`` without its ``[kernel-image-loader]`` lines."""
    if not text:
        return ""
    return "\n".join(line for line in text.split("\n") if not line.startswith(COMMENT_PREFIX))


def alias_comment(aliases: Sequence[str], total: Optional[int] = None) -> str:
    total = len(aliases) if total is None else total
    shown = ", ".join(plain(name, MAX_SHOWN) for name in aliases[:MAX_ALIASES_SHOWN])
    more = total - min(len(aliases), MAX_ALIASES_SHOWN)
    return f"{COMMENT_PREFIX} also named {shown}" + (f" and {more} more" if more > 0 else "")


def banner_comment(banner: Banner) -> str:
    return plain(f"{COMMENT_PREFIX} {banner.text}", 600)


def base_comment(analysis: Analysis) -> str:
    plan = analysis.plan
    kallsyms = analysis.kallsyms
    if plan is None or kallsyms is None:
        return f"{COMMENT_PREFIX} no kernel was loaded"
    version = f"Linux {plan.banner.version}, " if plan.banner is not None else ""
    return plain(f"{COMMENT_PREFIX} {version}kernel loaded at {plan.image_base:#x} ({_base_text(plan)}); "
                 f"{kallsyms.layout.count} kallsyms entries ({kallsyms.layout.address_mode})", 600)


def type_counts(analysis: Analysis) -> List[Tuple[str, int]]:
    if analysis.kallsyms is None:
        return []
    counts = Counter(entry.type for entry in analysis.kallsyms.symbols if entry.valid)
    return sorted(counts.items(), key=lambda item: (-item[1], item[0]))


def _base_text(plan: LoadPlan) -> str:
    return {"elf": "from the ELF program headers", "table-symbol": "from a kallsyms table symbol, exact",
            "_text": "from _text at the start of the image", "_start": "from _start at the start of the image",
            "linux_banner": "from linux_banner and the banner's place in the image, exact",
            "derived": "derived from where the functions start in the image",
            "assumed": "assumed"}.get(plan.base_source, plan.base_source)


def _layers(analysis: Analysis) -> List[str]:
    payload = analysis.payload
    if payload is None:
        return []
    rows = []
    for number, layer in enumerate(payload.layers):
        if number == 0:
            rows.append(f"input: {layer.note or 'raw'} ({analysis.source_size} bytes)")
        else:
            note = f"; {layer.note}" if layer.note else ""
            what = "uImage data" if layer.kind == "uimage" else f"{layer.kind} stream"
            rows.append(f"{what} at {layer.offset:#x} ({layer.size} bytes{note})")
    kind = "ELF" if payload.elf is not None else "raw"
    rows.append(f"kernel: {kind}, {len(payload.data)} bytes")
    return rows


def _summary(analysis: Analysis, file_name: str) -> List[Tuple[str, str]]:
    rows = [("Input", f"{file_name}, {analysis.source_size} bytes, SHA-256 {analysis.sha256}")]
    rows += [("Unwrapped", row) for row in _layers(analysis)]
    plan, kallsyms = analysis.plan, analysis.kallsyms
    if plan is None or kallsyms is None:
        return rows
    if plan.banner is not None:
        rows.append(("Kernel", plan.banner.text))
    arch = analysis.payload.arch if analysis.payload is not None else None
    machine = plan.machine or "unknown architecture"
    rows.append(("Architecture", f"{machine}, {8 * plan.pointer_size}-bit, "
                                 f"{'big' if plan.big_endian else 'little'}-endian (hint: "
                                 f"{arch.source if arch is not None else 'none'})"))
    platform = plan.platform or "none"
    if plan.thumb_platform:
        platform += f" (Thumb-2 functions: {plan.thumb_platform})"
    rows.append(("Platform", f"{platform}, {plan.platform_source}"))
    rows.append(("Load address", f"{plan.image_base:#x}, {_base_text(plan)}"))
    rows.append(("kallsyms", f"{kallsyms.layout.describe()}; token table at offset {kallsyms.layout.token_table:#x}"))
    rows.append(("Symbol types", ", ".join(f"{t} {n}" for t, n in type_counts(analysis))))
    counts = dict(plan.counts)
    rows.append(("Planned", f"{counts.get('functions', 0)} functions, {counts.get('data', 0)} data symbols, "
                            f"{counts.get('aliases', 0)} aliases in comments"))
    skipped = [f"{n} {label}" for label, n in plan.skipped if n]
    if skipped:
        rows.append(("Skipped", ", ".join(skipped)))
    return rows


def _regions(plan: LoadPlan) -> List[Tuple[str, str, str, str, str]]:
    rows = []
    for region in plan.regions:
        flags = ("r" if region.r else "-") + ("w" if region.w else "-") + ("x" if region.x else "-")
        rows.append((region.name, f"{region.start:#x}", f"{region.end:#x}",
                     f"{region.backed} + {region.unbacked} unbacked" if region.unbacked else str(region.backed), flags))
    return rows


def _listed(analysis: Analysis) -> List[Tuple[str, str, str, str]]:
    plan = analysis.plan
    if plan is None:
        return []
    return [(f"{s.address:#x}", s.type, s.kind, s.name) for s in plan.symbols[:MAX_LISTED]]


def _not_found(analysis: Analysis, file_name: str) -> str:
    return (f"No kallsyms table was found in {file_name}; nothing was changed. The kernel may be built without "
            "CONFIG_KALLSYMS, or the file is not a Linux kernel image." if analysis.payload is None and
            analysis.kallsyms is None else "")


def markdown_report(analysis: Analysis, title: str, file_name: str,
                    applied: Sequence[Tuple[str, str]] = ()) -> str:
    lines = [f"# {md_escape(title, 512)}", ""]
    if not analysis.found:
        lines += [md_escape(_not_found(analysis, file_name), 1024), ""]
    lines += ["| Item | Value |", "|---|---|"]
    lines += [f"| {md_escape(k)} | {md_escape(v, 1024)} |" for k, v in _summary(analysis, file_name)]
    lines.append("")
    if analysis.plan is not None:
        lines += ["## Regions", "", "| Region | Start | End | Bytes | Flags |", "|---|---|---|---|---|"]
        lines += [f"| {' | '.join(md_escape(cell) for cell in row)} |" for row in _regions(analysis.plan)]
        lines.append("")
    if applied:
        lines += ["## Applied", "", "| Change | Count |", "|---|---|"]
        lines += [f"| {md_escape(label)} | {md_escape(value)} |" for label, value in applied]
        lines.append("")
    if analysis.candidates:
        lines += ["## Candidates searched", ""] + [f"- {md_escape(c, 512)}" for c in analysis.candidates] + [""]
    if analysis.warnings:
        lines += ["## Warnings", ""] + [f"- {md_escape(w, 1024)}" for w in analysis.warnings] + [""]
    if analysis.errors:
        lines += ["## Errors", ""] + [f"- {md_escape(e, 1024)}" for e in analysis.errors] + [""]
    listed = _listed(analysis)
    if listed:
        lines += [f"## First {len(listed)} symbols", "", "| Address | Type | Kind | Name |", "|---|---|---|---|"]
        lines += [f"| {' | '.join(md_escape(cell) for cell in row)} |" for row in listed]
        lines.append("")
    return "\n".join(lines)


def plaintext_report(analysis: Analysis, title: str, file_name: str,
                     applied: Sequence[Tuple[str, str]] = ()) -> str:
    head = plain(title, 512)
    lines = [head, "=" * min(len(head), 80), ""]
    if not analysis.found:
        lines += [plain(_not_found(analysis, file_name)), ""]
    lines += [f"{k}: {plain(v)}" for k, v in _summary(analysis, file_name)]
    if analysis.plan is not None:
        lines += ["", "Regions:"] + [f"  {plain(name)} {start}-{end} {size} {flags}"
                                     for name, start, end, size, flags in _regions(analysis.plan)]
    if applied:
        lines += ["", "Applied:"] + [f"  {plain(label)}: {plain(value)}" for label, value in applied]
    if analysis.candidates:
        lines += ["", "Candidates searched:"] + [f"  {plain(c)}" for c in analysis.candidates]
    if analysis.warnings:
        lines += ["", "Warnings:"] + [f"  {plain(w)}" for w in analysis.warnings]
    if analysis.errors:
        lines += ["", "Errors:"] + [f"  {plain(e)}" for e in analysis.errors]
    listed = _listed(analysis)
    if listed:
        lines += ["", f"First {len(listed)} symbols:"] + [f"  {a} {t} {k} {plain(n, MAX_SHOWN)}"
                                                          for a, t, k, n in listed]
    return "\n".join(lines) + "\n"


def metadata_summary(analysis: Analysis, applied: Sequence[Tuple[str, str]] = ()) -> Dict[str, Any]:
    """A compact, JSON-compatible summary for ``bv.store_metadata`` (strings, non-negative integers, lists, dicts).

    ``format`` and ``version`` say what it is; a reader treats a missing,
    other or newer value as absent.
    """
    summary: Dict[str, Any] = {"format": METADATA_FORMAT, "version": METADATA_VERSION,
                               "source_size": analysis.source_size, "sha256": analysis.sha256,
                               "found": analysis.found, "applied": {plain(k, 128): plain(v, 128) for k, v in applied}}
    if analysis.payload is not None:
        summary["layers"] = [{"kind": layer.kind, "offset": layer.offset, "size": layer.size}
                             for layer in analysis.payload.layers]
    plan, kallsyms = analysis.plan, analysis.kallsyms
    if plan is not None and kallsyms is not None:
        layout = kallsyms.layout
        tables: Dict[str, Any] = {"count": layout.count, "mode": layout.address_mode, "order": layout.order,
                                  "token_table": layout.token_table}
        if layout.relative_base is not None:  # absent rather than negative: Binary Ninja stores integers unsigned
            tables["relative_base"] = layout.relative_base
        summary.update({
            "platform": plan.platform or "", "pointer_size": plan.pointer_size, "big_endian": plan.big_endian,
            "image_base": plan.image_base, "base_source": plan.base_source, "kallsyms": tables,
            "regions": [{"name": r.name, "start": r.start, "size": r.backed + r.unbacked} for r in plan.regions],
            "counts": dict(plan.counts),
        })
        if plan.banner is not None:
            summary["banner"] = plain(plan.banner.text, 512)
            summary["kernel_version"] = plain(plan.banner.version, 64)
    return summary
