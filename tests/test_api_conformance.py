"""Keep the fake Binary Ninja API honest: compare it, and the plugin's calls, with the real Python API sources.

The real sources are only parsed (``ast``), never imported, so no Binary Ninja
core or license is needed.  The module is skipped when no installation is
found; set ``BN_PYTHON_API`` to the directory that contains ``binaryninja/``
to check a specific installation.
"""

from __future__ import annotations

import ast
import functools
import inspect
import os
from pathlib import Path

import binaryninja as fake
import pytest

PACKAGE = Path(__file__).resolve().parent.parent / "kernel_image_loader"
SOURCES = (PACKAGE / "bn_adapter.py", PACKAGE / "plugin.py")


def _candidates():
    if os.environ.get("BN_PYTHON_API"):
        yield Path(os.environ["BN_PYTHON_API"])
    local = os.environ.get("LOCALAPPDATA")
    if local:
        yield Path(local) / "Programs" / "Vector35" / "BinaryNinja" / "python"
    for env in ("ProgramFiles", "ProgramFiles(x86)"):
        if os.environ.get(env):
            yield Path(os.environ[env]) / "Vector35" / "BinaryNinja" / "python"
    yield Path("/Applications/Binary Ninja.app/Contents/Resources/python")
    yield Path.home() / "binaryninja" / "python"
    yield Path("/opt/binaryninja/python")


API = next((p / "binaryninja" for p in _candidates() if (p / "binaryninja" / "binaryview.py").is_file()), None)
pytestmark = pytest.mark.skipif(API is None, reason="no Binary Ninja Python API sources found")

MODULE_FUNCTIONS = {
    "log.py": ["log_debug", "log_info", "log_warn", "log_error"],
    "interaction.py": ["show_message_box", "show_markdown_report"],
    "__init__.py": ["core_ui_enabled"],
    "mainthread.py": ["execute_on_main_thread"],
}
CLASS_METHODS = {
    ("plugin.py", "PluginCommand"): ["register"],
    ("settings.py", "Settings"): ["register_group", "register_setting", "contains", "get_bool", "get_string",
                                  "set_bool", "set_string"],
    ("plugin.py", "BackgroundTask"): ["__init__", "finish", "cancel"],
    ("plugin.py", "BackgroundTaskThread"): ["__init__", "run", "start", "join"],
    ("binaryview.py", "BinaryView"): ["read", "get_symbol_at", "define_user_symbol", "define_auto_symbol",
                                      "get_symbols", "get_comment_at", "set_comment_at", "get_data_var_at", "define_user_data_var",
                                      "store_metadata", "query_metadata", "undoable_transaction", "begin_undo_actions",
                                      "commit_undo_actions", "revert_undo_actions", "show_markdown_report",
                                      "create_user_function", "get_function_at", "add_user_section",
                                      "get_section_by_name", "bulk_modify_symbols", "update_analysis"],
    ("binaryview.py", "MemoryMap"): ["add_memory_region", "get_region", "__contains__", "remove_memory_region"],
    ("transform.py", "Transform"): ["decode"],
    ("transform.py", "_TransformMetaClass"): ["__getitem__", "__contains__"],
    ("platform.py", "_PlatformMetaClass"): ["__getitem__", "__contains__"],
    ("types.py", "Symbol"): ["__init__"],
    ("types.py", "Type"): ["array", "char", "int"],
}
CLASS_ATTRIBUTES = {
    ("binaryview.py", "BinaryView"): ["start", "end", "arch", "platform", "file", "segments", "sections", "functions",
                                      "address_size", "endianness", "parent_view", "view_type", "memory_map"],
    ("binaryview.py", "MemoryMap"): ["is_activated", "regions"],
    ("binaryview.py", "MemoryRegionInfo"): ["name", "start", "length", "enabled"],
    ("binaryview.py", "Segment"): ["start", "end", "length", "data_length", "readable", "writable", "executable"],
    ("binaryview.py", "Section"): ["name", "start", "end", "length", "semantics"],
    ("filemetadata.py", "FileMetadata"): ["filename", "session_id", "raw"],
    ("binaryview.py", "CoreDataVariable"): ["type", "address", "auto_discovered"],
    ("types.py", "CoreSymbol"): ["name", "raw_name", "address"],
    ("plugin.py", "BackgroundTask"): ["progress", "cancelled"],
    ("platform.py", "Platform"): ["name", "arch"],
    ("function.py", "Function"): ["platform", "start"],
}
ENUMS = ["Endianness", "MessageBoxButtonResult", "MessageBoxButtonSet", "MessageBoxIcon", "SegmentFlag",
         "SymbolType", "SettingsScope", "SectionSemantics", "MetadataStoreFlag"]
#: Methods the plugin calls on objects, by name: where the real definition is.
METHOD_TARGETS = {
    "add_memory_region": ("binaryview.py", "MemoryMap"), "get_region": ("binaryview.py", "MemoryMap"),
    "remove_memory_region": ("binaryview.py", "MemoryMap"),
    "add_user_section": ("binaryview.py", "BinaryView"), "create_user_function": ("binaryview.py", "BinaryView"),
    "get_function_at": ("binaryview.py", "BinaryView"), "define_user_data_var": ("binaryview.py", "BinaryView"),
    "get_data_var_at": ("binaryview.py", "BinaryView"), "get_section_by_name": ("binaryview.py", "BinaryView"),
    "define_user_symbol": ("binaryview.py", "BinaryView"), "get_symbol_at": ("binaryview.py", "BinaryView"),
    "set_comment_at": ("binaryview.py", "BinaryView"), "get_comment_at": ("binaryview.py", "BinaryView"),
    "store_metadata": ("binaryview.py", "BinaryView"), "read": ("binaryview.py", "BinaryView"),
    "decode": ("transform.py", "Transform"), "get_bool": ("settings.py", "Settings"),
    "get_string": ("settings.py", "Settings"), "register_setting": ("settings.py", "Settings"),
    "register_group": ("settings.py", "Settings"),
}


@functools.lru_cache(maxsize=None)
def _tree(name):
    return ast.parse((API / name).read_text(encoding="utf-8"))


def _real_params(node):
    args = node.args
    names = [a.arg for a in args.posonlyargs + args.args]
    if names and names[0] in ("self", "cls"):
        names = names[1:]
    return names + [a.arg for a in args.kwonlyargs]


def _fake_params(func):
    params = list(inspect.signature(func).parameters.values())
    return [p.name for p in params if p.kind not in (p.VAR_POSITIONAL, p.VAR_KEYWORD)]


def _class(tree, name):
    return next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == name)


def _method(module, cls, name):
    return next(n for n in _class(_tree(module), cls).body if isinstance(n, ast.FunctionDef) and n.name == name)


@pytest.mark.parametrize("module, name", [(m, n) for m, names in MODULE_FUNCTIONS.items() for n in names])
def test_module_functions(module, name):
    real = next(n for n in _tree(module).body if isinstance(n, ast.FunctionDef) and n.name == name)
    assert _fake_params(getattr(fake, name)) == _real_params(real)


def _fake_class(name):
    if name == "_TransformMetaClass":
        return type(fake.Transform)
    if name == "_PlatformMetaClass":
        return type(fake.Platform)
    return getattr(fake, name)


@pytest.mark.parametrize("module, cls, name", [(m, c, n) for (m, c), names in CLASS_METHODS.items() for n in names])
def test_class_methods(module, cls, name):
    real = _method(module, cls, name)
    method = inspect.getattr_static(_fake_class(cls), name)
    if isinstance(method, (classmethod, staticmethod)):
        method = method.__func__
    params = _fake_params(method)
    if params and params[0] in ("self", "cls"):
        params = params[1:]
    real_params = [p for p in _real_params(real) if p != "handle"]
    assert params[:len(real_params)] == real_params


def _fake_instance(cls):
    view = fake.BinaryView(b"x")
    return {
        "BinaryView": view, "MemoryMap": view.memory_map, "Segment": fake.Segment(0, 1),
        "Section": fake.Section("s", 0, 1),
        "FileMetadata": view.file, "CoreDataVariable": fake.DataVariable(0, fake.Type.int(4)),
        "CoreSymbol": fake.Symbol(fake.SymbolType.DataSymbol, 0, "s"), "BackgroundTask": fake.BackgroundTask(),
        "Platform": fake.Platform["linux-x86"], "Function": fake.Function(view, 0),
        "MemoryRegionInfo": fake.MemoryRegionInfo("r", 0, 1, 0, b"x", 0),
    }[cls]


@pytest.mark.parametrize("module, cls, name",
                         [(m, c, n) for (m, c), names in CLASS_ATTRIBUTES.items() for n in names])
def test_attributes_used_by_the_plugin_exist(module, cls, name):
    real = _class(_tree(module), cls)
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    annotated = {n.target.id for n in real.body if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)}
    assert name in defined | annotated, f"{cls}.{name} is not defined by the real API"
    assert hasattr(_fake_instance(cls), name), f"the fake {cls} lacks {name}"


@pytest.mark.parametrize("name", ENUMS)
def test_enum_values(name):
    real = _class(_tree("enums.py"), name)
    values = {t.targets[0].id: ast.literal_eval(t.value) for t in real.body
              if isinstance(t, ast.Assign) and isinstance(t.targets[0], ast.Name)}
    assert {m.name: int(m.value) for m in getattr(fake, name)}.items() <= values.items()


def test_lookups_raise_key_error_like_the_real_metaclasses():
    for module, cls in (("transform.py", "_TransformMetaClass"), ("platform.py", "_PlatformMetaClass")):
        source = ast.unparse(_method(module, cls, "__getitem__"))
        assert "raise KeyError" in source
    with pytest.raises(KeyError):
        fake.Transform["NoSuchTransform"]
    with pytest.raises(KeyError):
        fake.Platform["no-such-platform"]
    decode = ast.unparse(_method("transform.py", "Transform", "decode"))
    assert "return None" in decode  # a failed decode returns None, which the adapter turns into an error


def test_add_memory_region_takes_bytes_or_none_with_a_length():
    source = ast.unparse(_method("binaryview.py", "MemoryMap", "add_memory_region"))
    assert "if source is None" in source and "length" in source and "bytearray" in source
    assert "isinstance(source, str)" in source  # a str is a file path: the plugin passes bytes only
    adapter = (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")
    assert "source=source" in adapter and "source=None" in adapter and "length=region.unbacked" in adapter


def _star_exports(module):
    tree = _tree(f"{module}.py")
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "__all__" for t in node.targets):
            return set(ast.literal_eval(node.value))
    return {n.name for n in tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and not n.name.startswith("_")}


def _exported_names():
    names = set()
    for node in _tree("__init__.py").body:
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, ast.ImportFrom) and node.level == 1 and (API / f"{node.module}.py").is_file():
            if any(alias.name == "*" for alias in node.names):
                names |= _star_exports(node.module)
            else:
                names.update(alias.asname or alias.name for alias in node.names)
    return names


def test_every_binaryninja_name_the_plugin_uses_is_exported():
    used = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "bn":
                used.add(node.attr)
    assert used >= {"PluginCommand", "Settings", "BackgroundTaskThread", "Symbol", "SymbolType", "Type", "log_info",
                    "Platform", "Transform", "SegmentFlag", "SectionSemantics", "Endianness"}
    assert used <= _exported_names(), used - _exported_names()
    assert used <= set(dir(fake))


def test_bv_methods_the_plugin_calls_exist_in_the_real_api():
    """Every ``bv.<method>(...)`` (also ``self.bv`` and ``getattr(bv, "...")``) is a real BinaryView member."""
    real = _class(_tree("binaryview.py"), "BinaryView")
    defined = {n.name for n in real.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
    called = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Attribute) and node.func.value.attr == "bv":
                called.add(node.func.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and \
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "bv":
                called.add(node.func.attr)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "getattr" and \
                    len(node.args) >= 2 and isinstance(node.args[1], ast.Constant) and \
                    ((isinstance(node.args[0], ast.Name) and node.args[0].id == "bv") or
                     (isinstance(node.args[0], ast.Attribute) and node.args[0].attr == "bv")):
                called.add(node.args[1].value)
    assert called >= {"create_user_function", "add_user_section", "bulk_modify_symbols", "update_analysis",
                      "memory_map", "view_type"}
    assert called <= defined, called - defined


def test_plugin_call_sites_fit_the_real_signatures():
    """Positional and keyword arguments of ``bn.<function>(...)`` calls fit the real parameter lists."""
    targets = {
        "log_debug": ("log.py", None, "log_debug"), "log_info": ("log.py", None, "log_info"),
        "log_warn": ("log.py", None, "log_warn"), "log_error": ("log.py", None, "log_error"),
        "show_message_box": ("interaction.py", None, "show_message_box"),
        "show_markdown_report": ("interaction.py", None, "show_markdown_report"),
        "Symbol": ("types.py", "Symbol", "__init__"),
        "Settings": ("settings.py", "Settings", "__init__"),
    }
    seen = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and
                    isinstance(node.func.value, ast.Name) and node.func.value.id == "bn"):
                continue
            name = node.func.attr
            if name not in targets:
                continue
            seen.add(name)
            module, cls, function = targets[name]
            body = _class(_tree(module), cls).body if cls else _tree(module).body
            real = next(n for n in body if isinstance(n, ast.FunctionDef) and n.name == function)
            params = [p for p in _real_params(real) if p != "handle"]
            assert len(node.args) <= len(params), (name, params)
            assert all(k.arg in params for k in node.keywords), (name, params)
    assert {"show_message_box", "Symbol", "Settings", "show_markdown_report"} <= seen


def test_method_call_sites_fit_the_real_signatures():
    """``<object>.<method>(...)`` calls of the API methods the plugin uses fit the real parameter lists."""
    seen = set()
    for source in SOURCES:
        for node in ast.walk(ast.parse(source.read_text(encoding="utf-8"))):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)):
                continue
            name = node.func.attr
            if name not in METHOD_TARGETS or (isinstance(node.func.value, ast.Name) and node.func.value.id == "self"):
                continue
            seen.add(name)
            params = [p for p in _real_params(_method(*METHOD_TARGETS[name], name)) if p != "handle"]
            assert len(node.args) <= len(params), (name, params)
            assert all(k.arg in params for k in node.keywords), (name, params)
    assert {"add_memory_region", "add_user_section", "create_user_function", "define_user_data_var", "decode",
            "get_region", "remove_memory_region", "store_metadata"} <= seen


def test_type_constructors_the_adapter_calls():
    real = _class(_tree("types.py"), "Type")
    methods = {n.name: n for n in real.body if isinstance(n, ast.FunctionDef)}
    assert _real_params(methods["array"]) == ["type", "count"]
    assert _real_params(methods["char"]) == ["alternate_name"]
    assert _real_params(methods["int"])[:2] == ["width", "sign"]
    adapter = (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")
    assert "bn.Type.array(bn.Type.char(), " in adapter and "bn.Type.int(label.width, " in adapter


def test_section_and_segment_enum_members_the_adapter_uses():
    adapter = (PACKAGE / "bn_adapter.py").read_text(encoding="utf-8")
    sections = {m.name for m in fake.SectionSemantics}
    segments = {m.name for m in fake.SegmentFlag}
    for name in ("ReadOnlyCodeSectionSemantics", "ReadOnlyDataSectionSemantics", "ReadWriteDataSectionSemantics"):
        assert f"bn.SectionSemantics.{name}" in adapter and name in sections
    for name in ("SegmentReadable", "SegmentWritable", "SegmentExecutable", "SegmentContainsCode",
                 "SegmentContainsData"):
        assert f"bn.SegmentFlag.{name}" in adapter and name in segments
