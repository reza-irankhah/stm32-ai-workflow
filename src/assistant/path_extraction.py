"""
path_extraction.py - find the firmware project and the generated AI code in a
user's message without an LLM.

Paths are taken from the text (Windows, POSIX, ~ and ./ forms, quoted or not),
checked on disk, and classified:
  * firmware project: a folder with .cproject, Core/Src + Core/Inc, or Src + Inc,
    found at the given path or in a subfolder up to two levels down
    (CubeIDE often nests the project inside a workspace-like folder)
  * AI code: a folder with generated X-CUBE-AI / ST Edge AI sources
    (<name>.c and <name>_data.c, or a header that includes ai_platform.h),
    at the given path or one level down
"""

from __future__ import annotations

import os
import re
from pathlib import Path

_SKIP_DIRS = {"Debug", "Release", "Drivers", "Middlewares", ".settings", ".metadata", "__pycache__", ".git"}

_QUOTED = re.compile(r"""["'`]([^"'`\n]+)["'`]""")
_UNQUOTED = re.compile(r"""(?:(?<=\s)|^)((?:[A-Za-z]:[\\/]|\\\\|~[\\/]|\.{1,2}[\\/]|/)[^\s"'`<>|*?,;]+)""")
_TRAILING = ".,;:!?)]}"


def find_paths(text: str) -> list[str]:
    """Path-looking substrings of text, in order, without duplicates."""
    found: list[str] = []
    for m in _QUOTED.finditer(text or ""):
        cand = m.group(1).strip()
        if re.match(r"^([A-Za-z]:[\\/]|\\\\|~[\\/]|\.{1,2}[\\/]|/)", cand):
            found.append(cand)
    for m in _UNQUOTED.finditer(text or ""):
        found.append(m.group(1).rstrip(_TRAILING))
    out, seen = [], set()
    for p in found:
        if p and p not in seen:
            seen.add(p)
            out.append(p)
    return out


def _expand(p: str) -> Path:
    return Path(os.path.expandvars(os.path.expanduser(p)))


def is_project_root(d: Path) -> bool:
    return ((d / ".cproject").is_file()
            or ((d / "Core" / "Src").is_dir() and (d / "Core" / "Inc").is_dir())
            or ((d / "Src").is_dir() and (d / "Inc").is_dir()))


def find_project_root(path: str | Path, max_depth: int = 2) -> Path | None:
    """The CubeIDE project folder at path or below it (breadth first)."""
    start = _expand(str(path))
    if start.is_file():
        start = start.parent
    if not start.is_dir():
        return None
    level = [start]
    for _ in range(max_depth + 1):
        hits = [d for d in level if is_project_root(d)]
        if hits:
            return sorted(hits, key=lambda d: (not (d / ".cproject").is_file(), str(d)))[0]
        nxt = []
        for d in level:
            try:
                nxt += [c for c in sorted(d.iterdir()) if c.is_dir() and c.name not in _SKIP_DIRS
                        and not c.name.startswith(".")]
            except OSError:
                pass
        level = nxt
    return None


def is_ai_code_dir(d: Path) -> bool:
    if not d.is_dir():
        return False
    names = {f.name for f in d.iterdir() if f.is_file()}
    for c in names:
        if c.endswith("_data.c") and c[:-len("_data.c")] + ".c" in names:
            return True
    for h in (n for n in names if n.endswith(".h")):
        try:
            if "ai_platform.h" in (d / h).read_text(errors="ignore")[:4000]:
                return True
        except OSError:
            pass
    return False


def find_ai_code_dir(path: str | Path, max_depth: int = 1) -> Path | None:
    start = _expand(str(path))
    if start.is_file():
        start = start.parent
    if not start.is_dir():
        return None
    level = [start]
    for _ in range(max_depth + 1):
        for d in level:
            if is_ai_code_dir(d):
                return d
        level = [c for d in level for c in sorted(d.iterdir())
                 if c.is_dir() and c.name not in _SKIP_DIRS and not c.name.startswith(".")]
    return None


def extract_integration_paths(text: str) -> tuple[str | None, str | None]:
    """(firmware_project_dir, ai_code_dir) found in text and verified on disk."""
    fw, ai = None, None
    for p in find_paths(text):
        if ai is None:
            hit = find_ai_code_dir(p)
            if hit is not None and not is_project_root(hit):
                ai = str(hit)
                continue
        if fw is None:
            hit = find_project_root(p)
            if hit is not None:
                fw = str(hit)
    return fw, ai
