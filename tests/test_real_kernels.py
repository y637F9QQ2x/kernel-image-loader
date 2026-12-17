"""Opt-in tests on real kernels (skipped unless an environment variable turns them on).

* ``KERNEL_IMAGE_LOADER_REAL_BINARIES=1``: the WSL2 kernel at ``%ProgramFiles%/WSL/tools/kernel``.
* ``KERNEL_IMAGE_LOADER_SAMPLES=<dir>``: every file below the directory is analyzed.
* ``KERNEL_IMAGE_LOADER_REFERENCE=<dir>``: ``<sample name>.kallsyms`` there (``/proc/kallsyms`` of the
  same kernel) is compared with the decoded symbols; the per-sample delta is printed.
* ``KERNEL_IMAGE_LOADER_PERF=1``: a wall-clock bound on the WSL2 kernel analysis.
"""

from __future__ import annotations

import os
import time
from collections import Counter
from pathlib import Path

import pytest

from kernel_image_loader.core.pipeline import analyze

REAL = os.environ.get("KERNEL_IMAGE_LOADER_REAL_BINARIES") == "1"
SAMPLES = os.environ.get("KERNEL_IMAGE_LOADER_SAMPLES", "")
REFERENCE = os.environ.get("KERNEL_IMAGE_LOADER_REFERENCE", "")
PERF = os.environ.get("KERNEL_IMAGE_LOADER_PERF") == "1"


def wsl_kernel() -> Path:
    return Path(os.environ.get("ProgramFiles", "")) / "WSL" / "tools" / "kernel"


def reference_symbols(path: Path):
    """``(name, type, address)`` of the kernel image's own lines of a ``/proc/kallsyms`` copy (modules left out)."""
    rows = []
    for line in path.read_text(encoding="ascii", errors="replace").splitlines():
        parts = line.split()
        if len(parts) == 3:
            rows.append((parts[2], parts[1], int(parts[0], 16)))
    return rows


def compare(analysis, reference):
    """Matches and differences after removing the KASLR offset (taken from ``_text``)."""
    decoded = [(e.name, e.type, e.address) for e in analysis.kallsyms.symbols if e.valid]
    ours = dict((n, a) for n, _t, a in decoded)
    theirs = dict((n, a) for n, _t, a in reference)
    slide = theirs.get("_text", 0) - ours.get("_text", 0)
    expected = Counter((n, t, (a - slide) % (1 << 64)) for n, t, a in reference)
    got = Counter(decoded)
    return sum((expected & got).values()), sum((expected - got).values()), sum((got - expected).values())


@pytest.mark.skipif(not REAL, reason="set KERNEL_IMAGE_LOADER_REAL_BINARIES=1 to analyze the WSL2 kernel")
def test_wsl2_kernel():
    path = wsl_kernel()
    if not path.is_file():
        pytest.skip(f"no WSL2 kernel at {path}")
    analysis = analyze(path.read_bytes())
    assert analysis.found, analysis.errors
    kallsyms, plan = analysis.kallsyms, analysis.plan
    assert kallsyms.layout.count >= 200000 and kallsyms.invalid_names == 0 and not kallsyms.warnings
    assert plan.platform == "linux-x86_64" and plan.base_source == "elf"
    text = next(e.address for e in kallsyms.symbols if e.name == "_text")
    assert text == 0xFFFFFFFF81000000 == kallsyms.layout.relative_base
    table = next(e.address for e in kallsyms.symbols if e.name == "kallsyms_token_table")
    assert next(label.offset for label in plan.table_labels if label.name == "kallsyms_token_table") == \
        kallsyms.layout.token_table
    assert next(label.address for label in plan.table_labels if label.name == "kallsyms_token_table") == table
    assert plan.banner is not None and plan.banner.text.startswith("Linux version 6.")


@pytest.mark.skipif(not PERF, reason="set KERNEL_IMAGE_LOADER_PERF=1 to time the WSL2 kernel analysis")
def test_wsl2_kernel_wall_clock():
    path = wsl_kernel()
    if not path.is_file():
        pytest.skip(f"no WSL2 kernel at {path}")
    data = path.read_bytes()
    started = time.perf_counter()
    assert analyze(data).found
    assert time.perf_counter() - started < 15.0


def sample_files():
    if not SAMPLES:
        return []
    return sorted(p for p in Path(SAMPLES).rglob("*") if p.is_file() and p.suffix != ".kallsyms")


@pytest.mark.skipif(not SAMPLES, reason="set KERNEL_IMAGE_LOADER_SAMPLES to a directory of kernel images")
@pytest.mark.parametrize("path", sample_files(), ids=lambda p: p.name)
def test_samples(path):
    analysis = analyze(path.read_bytes())
    summary = (f"{path.name}: found={analysis.found} "
               f"symbols={analysis.kallsyms.layout.count if analysis.kallsyms else 0} "
               f"platform={analysis.plan.platform if analysis.plan else None}")
    print(summary)
    if REFERENCE:
        reference = Path(REFERENCE) / f"{path.name}.kallsyms"
        if reference.is_file() and analysis.found:
            matched, missing, extra = compare(analysis, reference_symbols(reference))
            print(f"{path.name}: {matched} match the reference, {missing} missing, {extra} extra")
            assert matched > 0
