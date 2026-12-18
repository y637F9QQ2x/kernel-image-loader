from __future__ import annotations

import dataclasses
import json

from kernel_image_loader.core.model import Analysis, Banner
from kernel_image_loader.core.pipeline import AnalyzeOptions, analyze
from kernel_image_loader.core.report import (COMMENT_PREFIX, MAX_LISTED, METADATA_FORMAT, alias_comment,
                                             banner_comment, base_comment, markdown_report, md_escape,
                                             metadata_summary, plain, plaintext_report, strip_comment, type_counts)

from kernelfixtures import Spec, arm_zimage, compress, kernel_image

APPLIED = (("Symbols defined", "12"), ("Functions created", "3"))


def found_analysis():
    image = kernel_image(Spec(ptr=4, big_names=True, hostile=True, layout="relative"))
    return analyze(arm_zimage(compress("gzip", image.data)), AnalyzeOptions(platform_override="linux-armv7"))


def test_markdown_report_sections():
    analysis = found_analysis()
    text = markdown_report(analysis, "Kernel Image Loader: zImage", "zImage", APPLIED)
    assert text.startswith("# Kernel Image Loader: zImage\n")
    for row in ("| Input | zImage,", "| Unwrapped | input: arm-zimage", "| Unwrapped | gzip stream at",
                "| Unwrapped | kernel: raw,", "| Kernel | Linux version 6.6.0-synthetic",
                "| Architecture | arm, 32-bit,", "| Platform | linux-armv7, setting |",
                "| Load address | 0xc0008000, from a kallsyms table symbol, exact |",
                "| kallsyms |", "| Symbol types |", "| Planned |", "| Skipped |", "## Regions", "| text | 0xc0008000 |",
                "## Applied", "| Symbols defined | 12 |", "## Candidates searched", "## Warnings",
                "## First 50 symbols", "| Address | Type | Kind | Name |"):
        assert row in text, row
    assert "not printable ASCII" in text
    listed = text.split("## First 50 symbols", 1)[1]
    assert listed.count("\n| 0x") == MAX_LISTED


def test_hostile_names_are_inert():
    analysis = found_analysis()
    names = [s.name for s in analysis.plan.symbols]
    assert "pipe|name" in names and "hostile`tick" in names
    escaped = md_escape("pipe|name `x` <b>*_#~!&")
    assert escaped == "pipe\\|name \\`x\\` \\<b\\>\\*\\_\\#\\~\\!\\&"
    assert md_escape("line\nbreak\x01\u202e\u200bok") == "line\\\\x0abreak\\\\x01ok"  # renders as line\x0a...
    assert plain("a\tb\x7f\x85\u2028c", 100) == "a\\x09b\\x7f\\x85c"
    assert plain("x" * 50, 10) == "x" * 10 + "..." and plain("short") == "short"
    for line in markdown_report(analysis, "t", "f").split("\n"):
        assert "\x00" not in line and "\u202e" not in line
        if line.startswith("| ") and not line.startswith("|---"):
            assert line.replace("\\|", "").count("|") in (3, 5, 6), line


def test_plaintext_report():
    analysis = found_analysis()
    text = plaintext_report(analysis, "Kernel Image Loader: zImage", "zImage", APPLIED)
    lines = text.split("\n")
    assert lines[0] == "Kernel Image Loader: zImage" and set(lines[1]) == {"="}
    for part in ("Input: zImage,", "Platform: linux-armv7, setting", "Regions:", "Applied:", "  Symbols defined: 12",
                 "Candidates searched:", "Warnings:", "First 50 symbols:"):
        assert part in text, part
    assert text.endswith("\n")


def test_reports_when_nothing_is_found():
    analysis = analyze(b"\x00" * 1024)
    markdown = markdown_report(analysis, "Kernel Image Loader: blob", "blob")
    assert "No kallsyms table was found in blob; nothing was changed." in markdown
    assert "## Regions" not in markdown and "## Errors" in markdown
    plaintext = plaintext_report(analysis, "Kernel Image Loader: blob", "blob")
    assert "No kallsyms table was found in blob" in plaintext and "Errors:" in plaintext
    assert type_counts(analysis) == []
    assert base_comment(analysis) == f"{COMMENT_PREFIX} no kernel was loaded"


def test_metadata_summary_is_versioned_and_json_safe():
    analysis = found_analysis()
    summary = metadata_summary(analysis, APPLIED)
    assert summary["format"] == METADATA_FORMAT and summary["version"] == 1 and summary["found"] is True
    assert summary["platform"] == "linux-armv7" and summary["image_base"] == 0xC0008000
    assert summary["kallsyms"]["count"] == analysis.kallsyms.layout.count
    assert summary["applied"]["Symbols defined"] == "12"
    assert summary["kernel_version"] == "6.6.0-synthetic" and summary["layers"][1]["kind"] == "gzip"
    assert json.loads(json.dumps(summary)) == summary
    empty = metadata_summary(analyze(b"plain"))
    assert empty["found"] is False and "platform" not in empty and "layers" not in empty
    bare = metadata_summary(Analysis(5, "00", None, None, None))
    assert set(bare) == {"format", "version", "source_size", "sha256", "found", "applied"}


def test_comment_lines():
    assert alias_comment(["a", "b"]) == f"{COMMENT_PREFIX} also named a, b"
    many = alias_comment([f"n{i}" for i in range(12)])
    assert many.endswith("n7 and 4 more") and "n8" not in many
    assert alias_comment(["a"], total=30).endswith("a and 29 more")
    assert banner_comment(Banner(0, 1, "Linux version 1\nnext", "1")) == f"{COMMENT_PREFIX} Linux version 1\\x0anext"
    analysis = found_analysis()
    line = base_comment(analysis)
    assert line.startswith(f"{COMMENT_PREFIX} Linux 6.6.0-synthetic, kernel loaded at 0xc0008000")
    assert "kallsyms entries (relative)" in line
    assert strip_comment(None) == "" and strip_comment("") == ""
    assert strip_comment(f"mine\n{COMMENT_PREFIX} old\nkeep") == "mine\nkeep"


def test_type_counts_are_sorted():
    counts = type_counts(found_analysis())
    assert counts == sorted(counts, key=lambda item: (-item[1], item[0])) and dict(counts)["t"] > 0


def _integers(value):
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        yield value
    elif isinstance(value, dict):
        for item in value.values():
            yield from _integers(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _integers(item)


def test_metadata_has_no_negative_integers_and_survives_unsigned_storage():
    import binaryninja as bn

    for layout in ("absolute", "anchored", "place-relative", "relative"):
        analysis = analyze(kernel_image(Spec(layout=layout, header="arm64")).data)
        summary = metadata_summary(analysis, APPLIED)
        assert analysis.found and all(value >= 0 for value in _integers(summary)), layout
        assert ("relative_base" in summary["kallsyms"]) == (layout == "relative")
        view = bn.BinaryView(b"x")
        view.store_metadata("kernel_image_loader.state", summary)  # Binary Ninja stores integers unsigned
        assert view.query_metadata("kernel_image_loader.state") == json.loads(json.dumps(summary))


def test_how_the_load_address_was_found_is_reported():
    analysis = found_analysis()
    for source, text in (("_start", "from _start at the start of the image"),
                         ("linux_banner", "from linux_banner and the banner's place in the image, exact"),
                         ("derived", "derived from where the functions start in the image"), ("assumed", "assumed")):
        moved = dataclasses.replace(analysis, plan=dataclasses.replace(analysis.plan, base_source=source))
        assert f"kernel loaded at 0xc0008000 ({text})" in base_comment(moved)
        assert f"| Load address | 0xc0008000, {md_escape(text, 1024)} |" in markdown_report(moved, "t", "f")
