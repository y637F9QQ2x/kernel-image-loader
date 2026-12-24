# Kernel Image Loader

Finds the kernel inside a raw Linux or Android kernel image that is open in
Binary Ninja, decodes its kallsyms tables without `/proc/kallsyms`, maps the
kernel at its link address and names its functions and data.

## Features

### Unwrapping

The plugin reads the whole file behind the open view: Binary Ninja's PE view
of a bzImage or EFI zboot image, the ELF view of a stripped `vmlinux`, or a
Mapped view from Open with Options. It looks for the kernel in the file
itself, in the payload a header declares, and in compressed streams found by
their magic bytes.

A declared payload is the one the x86 setup header's `payload_offset` or the
EFI zboot header points to, or the data of a U-Boot legacy `uImage` whose
header CRC matches; the uImage data is cut out when it is stored uncompressed.
Streams found by their magic bytes include ARM zImage, the ELF-wrapped
`vmlinuz` of MIPS and PowerPC, `Image.gz`, `Image.lz4` and other whole-file
streams. They are decoded like this:

| Stream | Decoder |
|---|---|
| gzip, xz, LZMA, bzip2 | The Python standard library. |
| LZ4 legacy frame (`Image.lz4`) | Pure Python. |
| zstd | Binary Ninja's own Zstd transform. The plugin first measures the frame and bounds its output from the block headers. |
| xz with a branch filter that Python's `lzma` does not know (arm64 or RISC-V BCJ on an older liblzma) | Binary Ninja's XZ transform, once the exact size has been read from the LZMA2 chunk headers and the stream's index and footer have been found to match its blocks. |

### kallsyms without `/proc/kallsyms`

The token table is found from its single-character digit (or letter) tokens
and accepted only when the exact `kallsyms_token_index` follows it. The
markers, the names and `kallsyms_num_syms` are found from there, and every
marker must match the names. When the kernel lists the tables' own symbols,
they cross-check the reading.

| Layout | Kernel versions |
|---|---|
| Absolute `kallsyms_addresses` | before 4.6 |
| 2-byte name lengths | 6.1 |
| `kallsyms_seqs_of_names` between the markers and the token table | 6.2, 6.3 |
| Names-first table order | 6.4 and later |
| Names-first table order with absolute per-CPU values, as x86_64 has it | 6.4 up to 6.14 |
| `kallsyms_offsets` relative to their own place, with no `kallsyms_relative_base` | 7.0 and later |
| `kallsyms_offsets` holding the absolute addresses of a 32-bit kernel that is not relocatable | 7.0 and later |

Base-relative `kallsyms_offsets` are read with and without absolute per-CPU
values. The tables may be 32-bit or 64-bit, in either byte order, with 4-byte
or pointer-size markers and counts, and with uncompressed (identity) token
tables.

### Loading

The architecture comes from the ELF payload, the wrapper ELF, the image header
(bzImage, ARM zImage, arm64 or RISC-V Image, or the `ih_arch` field of a
uImage, which gives no byte order) or the EFI zboot PE header, in that order.
The platform is `linux-x86`, `linux-x86_64`, `linux-armv7`, `linux-armv7eb`,
`linux-aarch64`, `linux-mips`, `linux-mipsel`, `linux-mips64`, `linux-ppc32`,
`linux-ppc32_le`, `linux-ppc64`, `linux-ppc64_le`, `linux-rv32gc` or
`linux-rv64gc`. A Thumb-2 kernel is recognized from the first instruction of
its functions and gets `linux-thumb2` functions.

The load address comes from the ELF program headers (the PT_LOAD that holds
`_text`, not a per-CPU segment linked at 0), from a kallsyms table symbol and
the offset where that table was found (exact), or from `_text` at the start of
the image. A RISC-V `Image` starts at `_start`, a page or more before `_text`.
That distance comes from `_start` or `linux_banner` when kallsyms lists them,
and otherwise from the page where the head's padding ends and the functions'
code begins.

When the view does not already show the kernel there, the plugin adds memory
regions at the link address and sections named `kernel:<name>`. An ELF kernel
gets one region per PT_LOAD. For a raw image the regions are split at
`_etext`, `__start_rodata`, `__init_begin`, `__init_end`, `_sdata`, `_edata`
and `__bss_start`, with the bss up to `_end`. A region that would overlap the
view's own mapping is not added, and nothing is named inside it.

### Naming

Functions are created at text symbols (types `T`, `t`, `W`), and data symbols
are defined for the rest. `__pfx_` padding labels, `__cfi_` stubs, mapping
symbols (`$x`, `$d`, ...) and absolute symbols are skipped. Section-boundary
labels (`_etext`, `__bss_start`, `__start_*`, ...) never become functions, nor
the main name of an address that has a real name. When several names share an
address, one is used and the others are listed in a `[kernel-image-loader]`
comment. `linux_banner` and the kallsyms tables are typed, and the start of the
kernel gets a comment with the version and the load address.

### Undo, re-runs and the report

One command changes the view in one undo step, the stored summary included,
and cancelling undoes it. Existing names, data you typed differently, and
existing regions and functions are kept, so running the command again adds
nothing. It only refreshes the summary in the view's metadata, without marking
the database as changed.

Message boxes and the report are shown once the background task has finished,
so an open dialog does not keep the task running. When the view returns fewer
bytes than the file has, the report says how many were read and the analysis
covers only those.

## Installation

Install it from the Extension Manager (`Plugins > Manage Extensions`) once it
is listed there, or copy (or clone) this repository into the Binary Ninja
user plugin directory (`Plugins > Open Plugin Folder...`) and restart Binary
Ninja. It needs Binary Ninja build 10601 or later with Python 3 and no other
packages.

## Usage

| Command | What it does |
|---|---|
| Plugins > Kernel Image Loader > Load Kernel Image | Finds the kernel and its kallsyms tables in the file behind the view, maps it at its link address if needed, creates functions and names, and shows a report. |
| Plugins > Kernel Image Loader > Show Report (No Changes) | The same analysis, reported without changing the view. |

Log messages come from the `Kernel Image Loader` logger.

How to open the image:

| Image | How to open it |
|---|---|
| bzImage or EFI zboot image | Open it normally. Binary Ninja shows the EFI stub as a PE file; the plugin adds the kernel next to it at its link address and creates its functions with the kernel's platform. |
| Stripped `vmlinux` | Open it normally. The ELF view already maps the kernel, so only functions, names, types and comments are added. |
| `Image`, `Image.gz`, `Image.lz4`, ARM `zImage`, a headerless image | Use `File > Open with Options` and choose the Mapped view and the kernel's platform. Any image base works, because the kernel is added at its own link address. |
| Any file in the Raw view | The Raw view cannot hold the kernel's mapping; the command says how to open the file instead. |

For a headerless image (an ARM `Image` without a header, a MIPS
`vmlinux.bin`), the platform you choose in Open with Options, or the
`Platform override` setting, says what the kernel is. A U-Boot `uImage` names
the architecture in its header, so a MIPS or PowerPC `vmlinux.bin` inside one
needs neither.

### Scripting

A load stores a summary in the view metadata under
`kernel_image_loader.state` (`format` is `kernel-image-loader-state` and
`version` is `1`; treat anything else as absent). Its integers are never
negative; `kallsyms.relative_base` is present only when the kernel has one:

```python
info = bv.query_metadata("kernel_image_loader.state")
info["kernel_version"], info["image_base"], info["kallsyms"]["count"]
```

The analysis in `kernel_image_loader.core` works without Binary Ninja:

```python
from kernel_image_loader.core.pipeline import analyze

analysis = analyze(open("bzImage", "rb").read())
print(analysis.plan.platform, hex(analysis.plan.image_base))
for symbol in analysis.plan.symbols[:10]:
    print(hex(symbol.address), symbol.kind, symbol.name)
```

## Settings

The settings are under `Settings > Kernel Image Loader`.

| Setting | Title | Default | Meaning |
|---|---|---|---|
| `kernel_image_loader.platform` | Platform override | (empty) | A Binary Ninja platform name used instead of the detected one, for example `linux-aarch64`. |
| `kernel_image_loader.createFunctions` | Create functions | true | Create a function at every text symbol; off applies the names only. |
| `kernel_image_loader.showReport` | Show report | true | Show a Markdown report after Load Kernel Image (Show Report always shows one). |

## Limitations

- Kernels built without `CONFIG_KALLSYMS` have no tables to read; the report
  then says what was unwrapped and that nothing was found. Kernel modules,
  initramfs images and memory dumps are not handled.
- LZO (`lzop`) payloads are reported, not decoded. zstd needs Binary Ninja's
  Zstd transform. The zstd path, and the xz path for branch filters that
  Python's `lzma` lacks, have been tested only against a stand-in of the
  Binary Ninja API, not yet against Binary Ninja's own transforms.
- Kernels 7.0 and later (`kallsyms_offsets` relative to their own place) and
  Thumb-2 kernels (recognized from the code, because `nm` clears the Thumb bit
  of function symbols) are handled as their formats are documented. They are
  tested on synthetic images only; no real 7.x or Thumb-2 image has been
  checked yet. From 7.0 the tables do not show the pointer size, so it comes
  from the ELF file, the image header or the platform of the view (when that
  platform is for the same architecture). When none of them says, a RISC-V,
  arm64, x86_64 or ppc64 kernel is taken to be 64-bit and any other is judged
  by the alignment of its tables, and the report says that the size was
  inferred.
- Binary Ninja 6.0 has no Linux platform for big-endian aarch64,
  little-endian mips64, LoongArch or s390. Those kernels are reported with
  their symbols; to apply the symbols, set `Platform override` to a suitable
  platform.
- When kallsyms lists none of its table symbols, a headerless image is taken
  to begin with `_text`, or with `_start` for RISC-V. When nothing says where
  the kernel is linked, the usual address for the architecture is used and the
  report says it is assumed.
- Other containers (an Android `boot.img` or a U-Boot FIT image, for example)
  are only searched for the compressed streams inside them; Container Formats
  Pack can unpack them first. A multi-file uImage is searched the same way,
  and its header still gives the architecture.
- kallsyms does not record where functions end, so a few labels inside
  assembly routines become separate functions.

Input size and work are capped:

| What | Cap |
|---|---|
| Input file | Files larger than 512 MiB are not read (a `vmlinux` with debug information already has its symbols). |
| One decompressed stream | 256 MiB |
| All decompressed streams together | 512 MiB |
| LZMA or xz dictionary | 256 MiB |
| Streams tried per codec | The first 256 with a plausible header, among the first 65,536 magic-byte hits. |
| Streams decoded in full | 4 in all, in file order (a declared payload first). |
| Trial decode before a full decode | Up to 4 MiB of the stream; the trials of one buffer read at most twice its size plus 4 MiB together. |

Because at most 4 streams are decoded in full, a kernel stream that follows
four other decodable streams (a ramdisk-first firmware blob, for example) is
not reached. When one of these limits leaves streams untried, the report lists
it under Warnings and the log has it at warning level. The kallsyms search has
a fixed work budget per buffer, so input built to slow it down ends with a note
in the report.

## Prior art

Recovering symbols from the kallsyms tables of a raw kernel image is work that
others did and shared long before this plugin existed, and they deserve the
credit for it. Kernel Image Loader is a modest helper that applies the same idea
to the view that is already open in Binary Ninja; the tools below cover a great
deal that it does not. Many thanks to their authors:

- [vmlinux-to-elf](https://github.com/marin-m/vmlinux-to-elf) by marin-m (GNU GPL
  v3) turns a raw kernel (vmlinux, vmlinuz, bzImage, zImage) into an ELF file
  with the recovered function and variable symbols, for many architectures and
  compression formats; Binary Ninja opens that ELF file directly. Kernel Image
  Loader writes no new file and applies the symbols to the open view instead.
- [kallsyms](https://github.com/zznop/bn-kallsyms) by Brandon Miller (zznop; MIT
  according to its plugin.json) applies `/proc/kallsyms` output taken from a
  running system to a kernel in Binary Ninja, and
  [BN KConfig Recover](https://github.com/zznop/bn-kconfig-recover) by the same
  author (MIT license) recovers the kernel build configuration.
- [droidimg](https://github.com/nforest/droidimg) by nforest loads Android kernel
  images with their kallsyms in IDA Pro and radare2, and
  [GhidraVmlinuxLoader](https://github.com/idl3r/GhidraVmlinuxLoader) by idl3r
  brings its output to Ghidra (neither repository states a license).
- [ida-kallsyms](https://github.com/mephi42/ida-kallsyms) by mephi42 finds
  kallsyms for IDA Pro, Ghidra and standalone use (its repository states no
  license), and the `kallsyms.py` script in
  [ghidra_scripts](https://github.com/mumbel/ghidra_scripts) by mumbel (Apache-2.0
  license) applies kallsyms in Ghidra.
- [IDA-Android-Kernel-Symbolizer](https://github.com/dayzerosec/IDA-Android-Kernel-Symbolizer)
  by dayzerosec (MIT license) and
  [import-kallsyms](https://github.com/XMCVE/import-kallsyms) by XMCVE
  (Apache-2.0 license) import `/proc/kallsyms` output into IDA Pro.
- [static_kallsyms](https://github.com/laginimaineb/static_kallsyms) by
  laginimaineb (its LICENSE file holds the GNU GPL v2 text),
  [KallRecon](https://github.com/Dere3046/KallRecon) by Dere3046 (GNU GPL v2) and
  [KernelKatana](https://github.com/Has-X/KernelKatana) by Has-X (GNU GPL v3)
  rebuild kallsyms or symbolized ELF files from kernel images.
- [bn_vmlinux_2_elf](https://github.com/v1X3Q0/bn_vmlinux_2_elf) by v1X3Q0 (MIT
  according to its plugin.json) and
  [binja_android_kernel](https://github.com/lucasduffey/binja_android_kernel) by
  Lucas Duffey (lucasduffey; MIT according to its plugin.json) are earlier
  Binary Ninja scripts for kernel images.
- [mquire](https://github.com/trailofbits/mquire) by Trail of Bits (Apache-2.0
  license) and [kallsyms-extractor](https://github.com/pagabuc/kallsyms-extractor)
  by pagabuc (Apache-2.0 license) read kallsyms from memory dumps.
- The feature request
  [binaryninja-api#2953](https://github.com/Vector35/binaryninja-api/issues/2953)
  on Vector 35's issue tracker asks for Android kernel image support in Binary
  Ninja itself.

No code from these projects is used; this implementation follows the public
Linux boot protocol documentation (`Documentation/arch/x86/boot.rst`,
`Documentation/arch/arm64/booting.rst`, `Documentation/arch/arm/booting.rst`,
`Documentation/arch/riscv/boot-image-header.rst`), the LZ4 frame and block
format descriptions, RFC 1952 and RFC 8878, the xz file format
specification, and the kallsyms table layout as found in kernel images. Kernel
Image Loader is
not affiliated with or endorsed by any of these projects, their authors, Trail
of Bits or Vector 35.

## Development

The core in `kernel_image_loader/core/` uses only the Python standard library.
The tests replace Binary Ninja with a stand-in of its Python API
(`tests/fake_binaryninja`), so no Binary Ninja installation is needed:

```
python -m pip install pytest "coverage[toml]"
python -m coverage run -m pytest tests/ -v
python -m coverage report
```

No kernel image is stored in the repository: `tests/kernelfixtures.py` builds
every test image in memory (synthetic symbol sets, a token compressor of its
own, the kallsyms layouts, raw and ELF kernels, and the containers and codecs
above; LZ4 and zstd test data come from small encoders written for the tests).
Tests that need something outside the repository are skipped unless an
environment variable turns them on:

| Variable | Effect |
|---|---|
| `KERNEL_IMAGE_LOADER_REAL_BINARIES` | `1`: analyzes the WSL2 kernel (`%ProgramFiles%/WSL/tools/kernel`) when it is installed. |
| `KERNEL_IMAGE_LOADER_SAMPLES` | A directory: analyzes every file below it. |
| `KERNEL_IMAGE_LOADER_REFERENCE` | A directory of `<sample name>.kallsyms` files (`/proc/kallsyms` of the same kernel) compared with the decoded symbols of the samples. |
| `KERNEL_IMAGE_LOADER_PERF` | `1`: checks a wall-clock bound on the WSL2 kernel analysis. |
| `BN_PYTHON_API` | Binary Ninja's `python` directory: the API conformance test compares the stand-in with its sources (the usual install locations are tried without it). |

### Measured

| Kernel | Result |
|---|---|
| WSL2 kernel 6.18.33.1 (x86_64 bzImage with a gzip ELF payload, 17,334,784 bytes) | 206,765 kallsyms entries decoded; all 206,765 equal the running kernel's `/proc/kallsyms` lines for the kernel image (name, type, and address minus the KASLR offset); load address 0xffffffff81000000. |

With `KERNEL_IMAGE_LOADER_PERF=1` the test of this kernel also requires the
analysis to finish within 15 seconds of wall-clock time. Every other format
and layout in this README is covered by the synthetic images that the
tests build.

## License

Third-party material and credits, with thanks:

- `.github/workflows/release.yml` is the release workflow of
  [Vector35/sample_plugin](https://github.com/Vector35/sample_plugin) (MIT
  license), copied unmodified as its header invites; its notice is in
  `.github/PROVENANCE.md`.
- The stand-in in `tests/fake_binaryninja/` was written for these tests and
  contains no code of Binary Ninja, but it repeats names, signatures and
  enumeration values of the Binary Ninja Python API
  ([Vector35/binaryninja-api](https://github.com/Vector35/binaryninja-api), MIT
  license, Copyright (c) 2015-2026 Vector 35 Inc); its notice is in
  `tests/fake_binaryninja/PROVENANCE.md`.

MIT, see [LICENSE](LICENSE).
