"""Binary Ninja entry point for Kernel Image Loader.

Binary Ninja imports this folder as a package under a name it chooses, so every
import below is relative.
"""

try:
    from .kernel_image_loader.plugin import register as _r

    _r()
except ImportError as _exc:
    # Nothing to register without Binary Ninja, or when a tool (pytest, a linter) imports
    # this file on its own.  Any other import failure inside the plugin package is a real
    # error: let it reach Binary Ninja's log instead of silently hiding the plugin.
    if __package__ and (_exc.name or "").partition(".")[0] != "binaryninja":
        raise
