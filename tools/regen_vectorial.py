"""Re-execute notebooks with `savefig` patched so every PNG output is mirrored
as a vector PDF alongside it.

Usage:
    python3 simulator/tools/regen_vectorial.py NOTEBOOK [NOTEBOOK...]

The original .ipynb files on disk are NOT modified - the patch cell is only
inserted into the in-memory notebook before execution.
"""

from __future__ import annotations

import pathlib
import sys
import time

import nbformat
from nbclient import NotebookClient

PATCH_SOURCE_NO_SUPTITLE = r"""
# --- Disable Figure.suptitle (LaTeX caption replaces it) ----------------
import matplotlib.figure as _mfig_noop
_mfig_noop.Figure.suptitle = lambda self, *a, **kw: None
"""

PATCH_SOURCE = r"""
# --- PDF mirror (injected by tools/regen_vectorial.py) ------------------
import matplotlib
import matplotlib.figure as _mfig
import matplotlib.pyplot as _plt


def _mirror_pdf(orig_savefig, self_or_none, fname, args, kwargs):
    # 1) Save the PNG (or whatever was requested) untouched.
    if self_or_none is None:
        orig_savefig(fname, *args, **kwargs)
    else:
        orig_savefig(self_or_none, fname, *args, **kwargs)

    s = str(fname)
    if not s.lower().endswith(".png"):
        return

    # 2) Save the same figure as PDF.  Drop dpi (irrelevant for vector).
    pdf_kwargs = {k: v for k, v in kwargs.items() if k != "dpi"}
    pdf_name = s[:-4] + ".pdf"
    if self_or_none is None:
        orig_savefig(pdf_name, *args, **pdf_kwargs)
    else:
        orig_savefig(self_or_none, pdf_name, *args, **pdf_kwargs)


_orig_fig_savefig = _mfig.Figure.savefig
def _patched_fig_savefig(self, fname, *args, **kwargs):
    _mirror_pdf(_orig_fig_savefig, self, fname, args, kwargs)
_mfig.Figure.savefig = _patched_fig_savefig


_orig_plt_savefig = _plt.savefig
def _patched_plt_savefig(fname, *args, **kwargs):
    _mirror_pdf(_orig_plt_savefig, None, fname, args, kwargs)
_plt.savefig = _patched_plt_savefig

print("[regen_vectorial] PDF mirror enabled")
# ------------------------------------------------------------------------
"""


def run(nb_path: pathlib.Path, timeout: int, no_suptitle: bool) -> float:
    t0 = time.perf_counter()
    nb = nbformat.read(str(nb_path), as_version=4)
    patches = [PATCH_SOURCE]
    if no_suptitle:
        patches.append(PATCH_SOURCE_NO_SUPTITLE)
    patch_cell = nbformat.v4.new_code_cell("\n".join(patches))
    nb.cells.insert(0, patch_cell)

    client = NotebookClient(
        nb,
        timeout=timeout,
        kernel_name="python3",
        allow_errors=False,
    )
    client.execute(cwd=str(nb_path.parent))
    # Original notebook on disk is NOT overwritten.
    return time.perf_counter() - t0


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 1

    timeout = 3600
    no_suptitle = False
    paths: list[pathlib.Path] = []
    for arg in argv:
        if arg.startswith("--timeout="):
            timeout = int(arg.split("=", 1)[1])
            continue
        if arg == "--no-suptitle":
            no_suptitle = True
            continue
        paths.append(pathlib.Path(arg).resolve())

    for p in paths:
        if not p.exists():
            print(f"[skip] {p} does not exist")
            continue
        print(f">>> executing {p.name} (timeout={timeout}s, no_suptitle={no_suptitle})")
        elapsed = run(p, timeout=timeout, no_suptitle=no_suptitle)
        print(f"    finished in {elapsed:0.1f}s")

    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
