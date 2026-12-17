"""Static checks of the repository's engineering rules (no plugin code is executed)."""

from __future__ import annotations

import ast
import io
import os
import sys
import tokenize
import unicodedata

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PACKAGE = os.path.join(ROOT, "kernel_image_loader")


def _python_files(base: str) -> list:
    found = []
    for directory, subdirectories, files in os.walk(base):
        subdirectories[:] = sorted(name for name in subdirectories if name not in ("__pycache__", ".pytest_cache"))
        found.extend(os.path.join(directory, name) for name in sorted(files) if name.endswith(".py"))
    return found


PACKAGE_FILES = [os.path.join(ROOT, "__init__.py")] + _python_files(PACKAGE)
CORE_FILES = _python_files(os.path.join(PACKAGE, "core"))
TEST_FILES = _python_files(os.path.join(ROOT, "tests"))
BN_FILES = {os.path.join(PACKAGE, name) for name in ("bn_adapter.py", "plugin.py")}
CORE_MODULES = ("decompress", "elf", "errors", "kallsyms", "mapping", "model", "pipeline", "reader", "report",
                "unwrap")
SKIPPED_DIRECTORIES = ("__pycache__", ".pytest_cache", ".git", ".venv", "venv", "htmlcov")


def _rel(path: str) -> str:
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def _tree(path: str) -> ast.Module:
    with open(path, encoding="utf-8") as handle:
        return ast.parse(handle.read(), filename=path)


def _imports(tree: ast.AST) -> list:
    result = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            result.extend((0, alias.name, []) for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            result.append((node.level, node.module or "", [alias.name for alias in node.names]))
    return result


def _repository_files() -> list:
    found = []
    for directory, subdirectories, files in os.walk(ROOT):
        subdirectories[:] = sorted(name for name in subdirectories if name not in SKIPPED_DIRECTORIES)
        found.extend(os.path.join(directory, name) for name in sorted(files) if not name.endswith((".pyc", ".bndb"))
                     and name != ".coverage")
    return found


def test_the_required_layout_exists():
    names = {_rel(path) for path in PACKAGE_FILES}
    assert {"__init__.py", "kernel_image_loader/__init__.py", "kernel_image_loader/bn_adapter.py",
            "kernel_image_loader/plugin.py", "kernel_image_loader/core/__init__.py"} | \
        {f"kernel_image_loader/core/{m}.py" for m in CORE_MODULES} == names
    tests = {_rel(path) for path in TEST_FILES}
    assert {"tests/conftest.py", "tests/fake_binaryninja/binaryninja/__init__.py", "tests/test_adapter.py",
            "tests/test_plugin.py", "tests/test_manifest.py", "tests/test_registration.py", "tests/test_core_fuzz.py",
            "tests/test_core_hostile.py", "tests/test_api_conformance.py", "tests/test_engineering_rules.py",
            "tests/test_real_kernels.py", "tests/kernelfixtures.py", "tests/bnviews.py"} <= tests
    for module in CORE_MODULES:
        assert f"tests/test_core_{module}.py" in tests, module


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_imports_only_the_standard_library(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            assert level == 1, f"{_rel(path)}: core modules import only their siblings"
            continue
        top = module.split(".")[0]
        assert top != "binaryninja", f"{_rel(path)} imports binaryninja"
        assert top in sys.stdlib_module_names, f"{_rel(path)} imports the non-stdlib module {module}"


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_never_mentions_binaryninja_imports(path):
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    assert "import binaryninja" not in source and "from binaryninja" not in source


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_package_imports_are_relative(path):
    for level, module, _ in _imports(_tree(path)):
        if level:
            continue
        top = module.split(".")[0]
        assert top != "kernel_image_loader", f"{_rel(path)} imports its own package absolutely"
        if top == "binaryninja":
            assert path in BN_FILES, f"{_rel(path)} must not import binaryninja"
        else:
            assert top != "binaryninjaui", f"{_rel(path)} must not import binaryninjaui"
            assert top in sys.stdlib_module_names, f"{_rel(path)} imports {module}"


def test_entry_point_has_the_required_shape():
    tree = _tree(os.path.join(ROOT, "__init__.py"))
    (handler,) = [node for node in tree.body if isinstance(node, ast.Try)]
    first = handler.body[0]
    assert isinstance(first, ast.ImportFrom) and first.level == 1 and first.module == "kernel_image_loader.plugin"
    assert [(alias.name, alias.asname) for alias in first.names] == [("register", "_r")]
    call = handler.body[1]
    assert isinstance(call, ast.Expr) and isinstance(call.value, ast.Call) and call.value.func.id == "_r"
    (except_handler,) = handler.handlers
    assert isinstance(except_handler.type, ast.Name) and except_handler.type.id == "ImportError"
    assert except_handler.name == "_exc" and isinstance(except_handler.body[0], ast.If)


DANGEROUS_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint", "input"}
DANGEROUS_MODULES = {"subprocess", "socket", "ssl", "urllib", "http", "ftplib", "smtplib", "telnetlib", "xmlrpc",
                     "requests", "pickle", "marshal", "shelve", "ctypes", "multiprocessing", "webbrowser", "asyncio"}
DANGEROUS_OS = {"system", "popen", "startfile", "remove", "unlink"}
#: Whole families: os.spawnl/spawnv/spawnle/..., os.execv/execvp/execle/..., os.posix_spawn(p), os.fork/forkpty.
DANGEROUS_OS_PREFIXES = ("spawn", "exec", "posix_spawn", "fork")


def _dangerous_os(name: str) -> bool:
    return name in DANGEROUS_OS or name.startswith(DANGEROUS_OS_PREFIXES)


def _forbidden(tree: ast.AST) -> list:
    """What in ``tree`` runs dynamic code, starts processes, deletes files or opens the network."""
    problems = []
    for level, module, names in _imports(tree):
        if not level and module.split(".")[0] in DANGEROUS_MODULES:
            problems.append(f"imports {module}")
        if not level and module == "os":
            problems += [f"imports os.{name}" for name in names if _dangerous_os(name)]
        if not level and module == "builtins":
            problems += [f"imports builtins.{name}" for name in names if name in DANGEROUS_CALLS]
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Name) and func.id in DANGEROUS_CALLS:
                problems.append(f"{node.lineno} calls {func.id}")
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if func.value.id == "os" and _dangerous_os(func.attr):
                    problems.append(f"{node.lineno} calls os.{func.attr}")
                if func.value.id == "builtins" and func.attr in DANGEROUS_CALLS:
                    problems.append(f"{node.lineno} calls builtins.{func.attr}")
                if func.value.id == "importlib" and func.attr == "import_module":
                    problems.append(f"{node.lineno} calls importlib.import_module")
    return problems


@pytest.mark.parametrize("path", PACKAGE_FILES, ids=_rel)
def test_no_dynamic_code_processes_network_or_telemetry(path):
    assert _forbidden(_tree(path)) == [], _rel(path)


def test_the_forbidden_call_check_catches_indirect_forms():
    snippet = ("from os import execvp, path\nfrom builtins import eval as run\nimport builtins, os\n"
               "builtins.eval(x)\nos.posix_spawnp(a, b, c, d)\nos.forkpty()\nos.spawnvpe(1, a, b, c)\n"
               "os.path.join(a)\n")
    problems = _forbidden(ast.parse(snippet))
    assert problems == ["imports os.execvp", "imports builtins.eval", "4 calls builtins.eval",
                        "5 calls os.posix_spawnp", "6 calls os.forkpty", "7 calls os.spawnvpe"]
    assert _forbidden(ast.parse("import os\nos.path.exists(p)\nos.getcwd()\n")) == []
    assert _forbidden(ast.parse("import subprocess\nimport urllib.request\n")) == ["imports subprocess",
                                                                                     "imports urllib.request"]


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_does_no_file_io(path):
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "open", f"{_rel(path)}:{node.lineno} opens a file"
        if isinstance(node, ast.Attribute):
            assert node.attr not in ("write_text", "write_bytes", "read_text", "read_bytes", "mkdir"), _rel(path)
    for level, module, _names in _imports(_tree(path)):
        assert level or module.split(".")[0] not in ("os", "pathlib", "shutil", "tempfile", "io"), _rel(path)


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_has_no_module_level_mutable_state(path):
    """Module-level names in the core are bound once to immutable values (or functions/classes)."""
    tree = _tree(path)
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets, value = node.targets, node.value
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets, value = [node.target], node.value
        else:
            continue
        names = [t.id for t in targets if isinstance(t, ast.Name)]
        if names == ["__all__"]:
            continue
        assert not isinstance(value, (ast.List, ast.Dict, ast.Set, ast.ListComp, ast.DictComp, ast.SetComp)), (
            f"{_rel(path)}:{node.lineno} binds a mutable container at module level")
        if isinstance(value, ast.Call) and isinstance(value.func, ast.Name):
            assert value.func.id not in {"list", "dict", "set", "bytearray", "defaultdict"}, \
                f"{_rel(path)}:{node.lineno}"
    for node in ast.walk(tree):
        assert not isinstance(node, (ast.Global, ast.Nonlocal)), f"{_rel(path)}:{node.lineno} uses outer state"
        if isinstance(node, ast.AugAssign) and isinstance(node.target, ast.Name) and node.target.id == "__all__":
            raise AssertionError(f"{_rel(path)} extends __all__ at run time")


@pytest.mark.parametrize("path", CORE_FILES, ids=_rel)
def test_core_raises_only_its_own_errors_or_argument_errors(path):
    allowed = {"ParseError", "LimitError", "UnsupportedError", "AnalysisCancelled", "TypeError", "ValueError"}
    for node in ast.walk(_tree(path)):
        if isinstance(node, ast.Raise) and node.exc is not None:
            target = node.exc.func if isinstance(node.exc, ast.Call) else node.exc
            name = target.id if isinstance(target, ast.Name) else getattr(target, "attr", "")
            assert name in allowed, f"{_rel(path)}:{node.lineno} raises {name}"


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_sources_parse_with_the_python_310_grammar(path):
    with open(path, encoding="utf-8") as handle:
        tree = ast.parse(handle.read(), filename=path, feature_version=(3, 10))
    assert not [n for n in ast.walk(tree) if isinstance(n, ast.Match)], "keep to if/elif"


NEWER_NAMES = {
    ("typing", "Self"), ("typing", "override"), ("typing", "Never"), ("typing", "LiteralString"),
    ("typing", "assert_never"), ("typing", "reveal_type"), ("typing", "TypeVarTuple"), ("typing", "Unpack"),
    ("typing", "TypeAliasType"), ("datetime", "UTC"), ("itertools", "batched"), ("enum", "StrEnum"),
    ("contextlib", "chdir"), ("hashlib", "file_digest"), ("asyncio", "TaskGroup"),
}


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_no_apis_newer_than_python_310(path):
    tree = _tree(path)
    for _, module, names in _imports(tree):
        assert module.split(".")[0] != "tomllib", f"{_rel(path)} imports tomllib"
        for name in names:
            assert (module, name) not in NEWER_NAMES, f"{_rel(path)} imports {module}.{name}"
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert (node.value.id, node.attr) not in NEWER_NAMES, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, ast.Name):
            assert node.id not in {"ExceptionGroup", "BaseExceptionGroup"}, f"{_rel(path)}:{node.lineno}"
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            assert not getattr(node, "type_params", None), f"{_rel(path)}:{node.lineno} uses PEP 695 generics"
        assert type(node).__name__ not in {"TypeAlias", "TryStar"}, f"{_rel(path)}:{node.lineno}"


def _quote(token_text: str) -> str:
    return token_text.lstrip("rRbBuUfF")[:1]


@pytest.mark.skipif(not hasattr(tokenize, "FSTRING_START"),
                    reason="Python < 3.12 already refuses to compile PEP 701 f-strings")
@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_fstrings_are_python_310_compatible(path):
    """No PEP 701 f-strings: no reused quote character or backslash inside a replacement field."""
    problems = []
    quotes = []
    with open(path, encoding="utf-8") as handle:
        source = handle.read()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.FSTRING_START:
            if quotes and _quote(token.string) == quotes[-1]:
                problems.append((token.start, token.string))
            quotes.append(_quote(token.string))
        elif token.type == tokenize.FSTRING_END and quotes:
            quotes.pop()
        elif quotes and token.type == tokenize.STRING:
            if _quote(token.string) == quotes[-1] or "\\" in token.string:
                problems.append((token.start, token.string))
    assert not problems, problems


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_modules_with_code_postpone_annotations(path):
    tree = _tree(path)
    if not any(isinstance(node, (ast.FunctionDef, ast.ClassDef)) for node in tree.body):
        return
    assert any(isinstance(node, ast.ImportFrom) and node.module == "__future__" and
               any(a.name == "annotations" for a in node.names) for node in tree.body), _rel(path)


@pytest.mark.parametrize("path", PACKAGE_FILES + TEST_FILES, ids=_rel)
def test_no_invisible_or_bidi_characters_in_sources(path):
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    assert not [(i, hex(ord(c))) for i, c in enumerate(text) if unicodedata.category(c) == "Cf"]


TEXT_SUFFIXES = (".py", ".md", ".json", ".toml", ".yml", ".txt")
TEXT_NAMES = ("LICENSE", ".gitignore", ".gitattributes")


def _text_files() -> list:
    return [p for p in _repository_files() if p.endswith(TEXT_SUFFIXES) or os.path.basename(p) in TEXT_NAMES]


def test_text_files_are_utf8_lf_without_bom():
    for path in _text_files():
        with open(path, "rb") as handle:
            raw = handle.read()
        assert not raw.startswith(b"\xef\xbb\xbf"), _rel(path)
        assert b"\r" not in raw, f"{_rel(path)} has CR line endings"
        assert b"\x00" not in raw, f"{_rel(path)} contains a NUL byte"
        raw.decode("utf-8")


#: The long dashes the owner forbids in anything shipped (spelled by code point so this file has none).
DASHES = (chr(0x2014), chr(0x2013))


def test_no_em_or_en_dashes_in_shipped_text():
    for path in _text_files():
        with open(path, encoding="utf-8") as handle:
            text = handle.read()
        for dash in DASHES:
            assert dash not in text, f"{_rel(path)} contains U+{ord(dash):04X}"


def test_no_binary_or_large_files_under_tests():
    """Fixtures are generated by the tests: nothing under tests/ is binary or over 64 KiB."""
    for path in _repository_files():
        rel = _rel(path)
        if not rel.startswith("tests/"):
            continue
        assert os.path.getsize(path) <= 64 * 1024, rel
        assert rel.endswith((".py", ".md")), f"{rel} is not a source or notice file"
        with open(path, "rb") as handle:
            raw = handle.read()
        assert b"\x00" not in raw and raw.decode("utf-8") is not None, rel


#: Signs of a machine's paths (home directories, user profiles, this workspace) that no shipped file may contain;
#: spelled in pieces so that this file does not match itself.
MACHINE_PATHS = tuple(a + b for a, b in ((b"/ho", b"me/"), (b"/Us", b"ers/"), (b"/ro", b"ot/"), (b":\\Us", b"ers"),
                                         (b":/Us", b"ers"), (b"AppD", b"ata"), (b":/To", b"ols"),
                                         (b":\\To", b"ols"), (b"bn-exte", b"nsions/")))


def test_shipped_files_name_no_machine_paths():
    for path in _repository_files():
        with open(path, "rb") as handle:
            raw = handle.read()
        for needle in MACHINE_PATHS:
            assert needle not in raw, (_rel(path), needle)


ATTRIBUTION_PHRASES = ("co-authored" + "-by", "generated " + "with cl" + "aude", "anthro" + "pic", "cl" + "aude",
                       "chat" + "gpt", "open" + "ai")
"""Spelled in pieces so that this file does not match itself."""


def test_no_ai_attribution_anywhere():
    for path in _text_files():
        with open(path, encoding="utf-8") as handle:
            lowered = handle.read().lower()
        for phrase in ATTRIBUTION_PHRASES:
            assert phrase not in lowered, f"{_rel(path)} mentions {phrase!r}"


def test_no_author_byline_in_the_readme():
    """The author's name belongs in LICENSE and the plugin.json author field only, never in README prose."""
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        readme = handle.read()
    assert "Kazuma Matsumoto" not in readme and "Matsumoto" not in readme
    assert readme.rstrip("\n").endswith("MIT, see [LICENSE](LICENSE).")
    for path in _text_files():
        if os.path.basename(path) in ("LICENSE", "plugin.json", "test_manifest.py", "test_engineering_rules.py"):
            continue
        with open(path, encoding="utf-8") as handle:
            assert "Matsumoto" not in handle.read(), _rel(path)


PRIOR_ART_LINKS = (
    "github.com/marin-m/vmlinux-to-elf", "github.com/zznop/bn-kallsyms", "github.com/zznop/bn-kconfig-recover",
    "github.com/nforest/droidimg", "github.com/mephi42/ida-kallsyms", "github.com/idl3r/GhidraVmlinuxLoader",
    "github.com/mumbel/ghidra_scripts", "github.com/dayzerosec/IDA-Android-Kernel-Symbolizer",
    "github.com/XMCVE/import-kallsyms", "github.com/laginimaineb/static_kallsyms", "github.com/Dere3046/KallRecon",
    "github.com/Has-X/KernelKatana", "github.com/v1X3Q0/bn_vmlinux_2_elf",
    "github.com/lucasduffey/binja_android_kernel",
    "github.com/trailofbits/mquire", "github.com/pagabuc/kallsyms-extractor",
    "github.com/Vector35/binaryninja-api/issues/2953",
)
PRIOR_ART_CREDITS = ("marin-m", "Brandon Miller", "zznop", "nforest", "idl3r", "mephi42", "mumbel", "dayzerosec",
                     "XMCVE", "laginimaineb", "Dere3046", "Has-X", "v1X3Q0", "lucasduffey", "Trail of Bits", "pagabuc",
                     "GNU GPL v3", "GNU GPL v2", "Apache-2.0 license", "MIT license", "Vector 35")
JUDGEMENTS = ("worse", "inferior", "broken", "dead ", "abandoned", "better than", "the first", "the only", "best ",
              "superior", "outdated", "limited")


def test_the_readme_credits_the_prior_art_respectfully():
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        readme = handle.read()
    prior_art = readme.split("\n## Prior art\n", 1)[1].split("\n## ", 1)[0]
    for link in PRIOR_ART_LINKS:
        assert link in prior_art, link
    for credit in PRIOR_ART_CREDITS:
        assert credit in prior_art, credit
    assert "No code from these projects is used" in prior_art and "boot protocol documentation" in prior_art
    assert "not affiliated with or endorsed by" in prior_art
    flat = " ".join(prior_art.lower().split())
    for word in JUDGEMENTS:
        assert word not in flat, word


THIRD_PARTY_NOTICES = {
    ".github/PROVENANCE.md": "Copyright (c) <year> <copyright holders>",
    "tests/fake_binaryninja/PROVENANCE.md": "Copyright (c) 2015-2026 Vector 35 Inc",
}


@pytest.mark.parametrize("path, copyright_line", sorted(THIRD_PARTY_NOTICES.items()))
def test_third_party_notices_are_kept_and_named_in_the_readme(path, copyright_line):
    with open(os.path.join(ROOT, *path.split("/")), encoding="utf-8") as handle:
        notice = handle.read()
    assert copyright_line in notice and "Permission is hereby granted, free of charge" in notice
    assert "Kernel Image Loader is not affiliated with or endorsed by Vector 35" in notice
    with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as handle:
        license_section = handle.read().split("\n## License\n", 1)[1]
    assert f"`{path}`" in license_section and license_section.rstrip("\n").endswith("MIT, see [LICENSE](LICENSE).")


def test_the_fake_api_is_the_one_under_test():
    import binaryninja

    assert getattr(binaryninja, "FAKE", False)
    assert os.path.abspath(binaryninja.__file__).startswith(os.path.join(ROOT, "tests", "fake_binaryninja"))
