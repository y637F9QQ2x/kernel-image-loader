"""plugin.json and the repository files must satisfy the Binary Ninja extension-repository rules."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
REQUIRED = {
    "pluginmetadataversion": int,
    "name": str,
    "type": list,
    "api": list,
    "description": str,
    "longdescription": str,
    "license": dict,
    "platforms": list,
    "installinstructions": dict,
    "dependencies": dict,
    "version": str,
    "author": str,
    "minimumbinaryninjaversion": int,
}
VALID_TYPES = {"core", "ui", "architecture", "binaryview", "helper", "sync"}
FORBIDDEN_NAME_WORDS = ("binary ninja", "binaryninja", "binja", "plugin", "extension")
VERSION_RE = re.compile(r"^(0|[1-9]\d*)\.(0|[1-9]\d*)(\.(0|[1-9]\d*))?$")
MIT_TEXT = """MIT License

Copyright (c) 2026 Kazuma Matsumoto

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""


def _no_duplicates(pairs):
    keys = [k for k, _v in pairs]
    assert len(keys) == len(set(keys)), f"duplicate keys: {keys}"
    return dict(pairs)


@pytest.fixture(scope="module")
def manifest():
    return json.loads((ROOT / "plugin.json").read_text(encoding="utf-8"), object_pairs_hook=_no_duplicates)


def test_required_keys_and_types(manifest):
    for key, kind in REQUIRED.items():
        assert key in manifest, key
        assert isinstance(manifest[key], kind) and not isinstance(manifest[key], bool), key


def test_metadata_values(manifest):
    assert manifest["pluginmetadataversion"] == 2
    assert manifest["api"] == ["python3"]
    assert manifest["type"] == ["helper"] and set(manifest["type"]) <= VALID_TYPES
    assert manifest["platforms"] == ["Darwin", "Linux", "Windows"]
    assert set(manifest["installinstructions"]) == set(manifest["platforms"])
    assert all(v == "Install via the Extension Manager (Plugins > Manage Extensions)."
               for v in manifest["installinstructions"].values())
    assert manifest["dependencies"] == {}
    long = manifest["longdescription"]
    assert "## Features" in long and "## Usage" in long and "Plugins > Kernel Image Loader" in long
    assert "Settings > Kernel Image Loader" in long and len(long) < 4000
    assert manifest["minimumbinaryninjaversion"] == 10601
    assert manifest["author"] == "Kazuma Matsumoto"


def test_name_and_description(manifest):
    name = manifest["name"]
    assert name == "Kernel Image Loader" and 1 <= len(name) <= 64
    assert not [word for word in FORBIDDEN_NAME_WORDS if word in name.lower()]
    assert manifest["description"] == "Load raw Linux kernel images with kallsyms names"
    assert 0 < len(manifest["description"]) <= 50 and "\n" not in manifest["description"]


def test_version(manifest):
    version = manifest["version"]
    assert VERSION_RE.match(version) and version == "1.0.3"
    from kernel_image_loader import __version__

    assert __version__ == version


def test_license(manifest):
    license_file = (ROOT / "LICENSE").read_bytes()
    assert b"\r" not in license_file and license_file.decode("utf-8") == MIT_TEXT
    assert manifest["license"] == {"name": "MIT", "text": MIT_TEXT}


def test_manifest_formatting(manifest):
    """UTF-8 without BOM, 2-space indent, non-ASCII kept, one trailing newline: exactly what the writer produces."""
    expected = (json.dumps(manifest, indent=2, ensure_ascii=False) + "\n").encode("utf-8")
    assert (ROOT / "plugin.json").read_bytes() == expected


def test_longdescription_names_the_codecs_and_commands(manifest):
    long = manifest["longdescription"]
    for word in ("bzImage", "zImage", "EFI zboot", "gzip", "xz", "LZMA", "bzip2", "LZ4", "zstd", "Load Kernel Image",
                 "Show Report (No Changes)"):
        assert word in long, word
    from kernel_image_loader import plugin

    for _method, name, *_rest in plugin.COMMANDS:
        assert f"Plugins > {plugin.MENU} > {name}" in long, name


def test_repository_files_exist():
    for name in ("README.md", "LICENSE", "plugin.json", "__init__.py", ".gitignore", ".gitattributes",
                 "pyproject.toml", ".github/workflows/ci.yml", ".github/workflows/release.yml", ".github/PROVENANCE.md",
                 "tests/fake_binaryninja/PROVENANCE.md"):
        assert (ROOT / name).is_file(), name
    assert (ROOT / ".gitattributes").read_bytes() == b"* text=auto eol=lf\n"
    gitignore = (ROOT / ".gitignore").read_text(encoding="utf-8").split()
    assert {"__pycache__/", "*.pyc", ".pytest_cache/", "*.bndb", "dist/", "*.egg-info/", ".coverage",
            "htmlcov/"} <= set(gitignore)
    pyproject = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    first_line = "# Kernel Image Loader is a Binary Ninja plugin, not an installable Python distribution."
    assert pyproject.startswith(first_line + "\n")
    assert 'testpaths = ["tests"]' in pyproject and 'addopts = "--import-mode=importlib -q"' in pyproject
    for line in ("fail_under = 90", "branch = true", 'include = ["kernel_image_loader/core/*"]',
                 'source = ["kernel_image_loader"]', "show_missing = true"):
        assert line in pyproject, line
    assert "[project]" not in pyproject
    assert (ROOT / "kernel_image_loader" / "__init__.py").is_file()
    assert (ROOT / "kernel_image_loader" / "core" / "__init__.py").is_file()


def test_readme_documents_commands_settings_and_test_variables():
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    from kernel_image_loader import plugin

    for _method, name, *_rest in plugin.COMMANDS:
        assert f"Plugins > {plugin.MENU} > {name}" in readme, name
    for key, properties in plugin.SETTINGS:
        assert f"`kernel_image_loader.{key}`" in readme and properties["title"] in readme, key
    variables = set()
    for path in sorted((ROOT / "tests").glob("*.py")):
        variables |= set(re.findall(r"""os\.environ(?:\.get\(|\[)\s*["']([A-Z][A-Z0-9_]*)["']""",
                                    path.read_text(encoding="utf-8")))
    variables -= {"LOCALAPPDATA", "ProgramFiles"}  # where Binary Ninja and WSL are looked for, not switches
    assert {"KERNEL_IMAGE_LOADER_REAL_BINARIES", "KERNEL_IMAGE_LOADER_SAMPLES", "KERNEL_IMAGE_LOADER_REFERENCE",
            "KERNEL_IMAGE_LOADER_PERF", "BN_PYTHON_API"} <= variables
    for variable in sorted(variables):
        assert f"`{variable}`" in readme, variable
    prior_art = readme.split("\n## Prior art\n", 1)[1].split("\n## ", 1)[0]
    assert "not affiliated with or endorsed by" in prior_art and "No code from these projects is used" in prior_art
    for section in ("## Features", "## Installation", "## Usage", "## Settings", "## Limitations", "## Prior art",
                    "## Development", "## License"):
        assert f"\n{section}\n" in readme, section
    assert readme.rstrip("\n").endswith("MIT, see [LICENSE](LICENSE).")


def test_ci_runs_the_two_os_matrix_with_coverage():
    ci = (ROOT / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "os: [ubuntu-latest, windows-latest]" in ci
    assert "macos" not in ci
    assert 'python-version: ["3.10", "3.11", "3.12", "3.13"]' in ci
    assert "python -m coverage run -m pytest tests/ -v" in ci and "python -m coverage report" in ci
    release = (ROOT / ".github" / "workflows" / "release.yml").read_text(encoding="utf-8")
    assert "Vector35/plugin_actions@v1" in release and "workflow_dispatch" in release
