"""
self_repair.py - deterministic repairs for integration faults that the build
check reports. Each repair changes the project, logs what it did, and the graph
then runs build_check again.

Known causes and their repairs:
  header       ai_platform.h not on the include path
               -> copy the runtime headers into Middlewares/ST/AI/Inc and add
                  ../Middlewares/ST/AI/Inc to the C compiler include paths
  runtime_lib  NetworkRuntime library missing, not found, or for the wrong core
               -> copy NetworkRuntime*_<core>_GCC.a into Middlewares/ST/AI/Lib,
                  link it with -l:<file> and add ../Middlewares/ST/AI/Lib (-L)
  loop         ai_<net>_run() outside while (1)
               -> move the inference statement to USER CODE BEGIN 3

Where runtime files are looked for: the project itself, folders around the
generated AI code (e.g. <demo>/st_ai_ws/.../include), and ST Edge AI installs
(STEDGEAI_ROOT, default C:\\ST\\STEdgeAI\\<version>). Everything is copied into the
project and referenced with relative paths, so the project builds on any machine.
"""

from __future__ import annotations

import html
import os
import random
import re
import shutil
from pathlib import Path

from src.assistant.build_checker import (
    FAMILY_CORE, family_of, find_while1_bodies, read_cproject, strip_comments,
)

PREFIX = "com.st.stm32cube.ide.mcu.gnu.managedbuild.tool."
AI_INC_REL = "../Middlewares/ST/AI/Inc"
AI_LIB_REL = "../Middlewares/ST/AI/Lib"
CORE_ARCH = {"CM0": "ARMCortexM0", "CM0PLUS": "ARMCortexM0plus", "CM3": "ARMCortexM3",
             "CM4": "ARMCortexM4", "CM7": "ARMCortexM7", "CM33": "ARMCortexM33", "CM55": "ARMCortexM55"}


# --------------------------------------------------------------------------
# Finding runtime files
# --------------------------------------------------------------------------

def stedgeai_roots() -> list[Path]:
    """ST Edge AI version folders, newest first."""
    bases = [os.environ["STEDGEAI_ROOT"]] if os.environ.get("STEDGEAI_ROOT") else []
    bases += [r"C:\ST\STEdgeAI", str(Path.home() / "ST" / "STEdgeAI"), "/opt/ST/STEdgeAI"]
    roots: list[Path] = []
    for b in bases:
        p = Path(b)
        if not p.is_dir():
            continue
        if (p / "Middlewares").is_dir():
            roots.append(p)
        vers = [v for v in p.iterdir() if v.is_dir() and (v / "Middlewares").is_dir()]
        roots += sorted(vers, key=lambda v: [int(x) if x.isdigit() else x for x in re.split(r"[.]", v.name)],
                        reverse=True)
    return roots


def generated_version(ai_code_dir: str | None) -> str | None:
    """'2.2' if the generated sources name the tool version that made them."""
    if not ai_code_dir or not Path(ai_code_dir).is_dir():
        return None
    for f in sorted(Path(ai_code_dir).glob("*.c"))[:3]:
        head = f.read_text(errors="ignore")[:3000]
        m = re.search(r"(?:ST Edge AI|STEdgeAI|X-CUBE-AI|stedgeai)[^\n]*?(\d+)\.(\d+)\.\d+", head, re.I)
        if m:
            return f"{m.group(1)}.{m.group(2)}"
    return None


def _walk(root: Path, pattern: str, max_depth: int) -> list[Path]:
    hits = []
    root = root.resolve()
    base_depth = len(root.parts)
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).parts) - base_depth
        dirnames[:] = [d for d in dirnames if not d.startswith(".") and d not in ("Debug", "Release")]
        if depth >= max_depth:
            dirnames[:] = []
        hits += [Path(dirpath) / f for f in filenames if re.fullmatch(pattern, f)]
    return hits


def _search_dirs(project_dir: Path, ai_code_dir: str | None) -> list[Path]:
    """The AI code folder and its parent (e.g. <demo>/generated and <demo>, where
    stedgeai leaves st_ai_ws/). Never a drive or filesystem root."""
    dirs = []
    if ai_code_dir:
        a = Path(ai_code_dir).resolve()
        dirs = [d for d in (a, a.parent) if d != Path(d.anchor) and len(d.parts) > 2]
    return dirs


def _prefer_version(paths: list[Path], version: str | None) -> list[Path]:
    if not version:
        return paths
    return sorted(paths, key=lambda p: version not in str(p))


def find_runtime_include(project_dir: Path, ai_code_dir: str | None) -> Path | None:
    own = project_dir / "Middlewares" / "ST" / "AI" / "Inc"
    if (own / "ai_platform.h").is_file():
        return own
    for d in _search_dirs(project_dir, ai_code_dir):
        hits = _walk(d, r"ai_platform\.h", 5)
        if hits:
            return hits[0].parent
    for r in _prefer_version(stedgeai_roots(), generated_version(ai_code_dir)):
        inc = r / "Middlewares" / "ST" / "AI" / "Inc"
        if (inc / "ai_platform.h").is_file():
            return inc
    return None


def find_runtime_lib(project_dir: Path, ai_code_dir: str | None, core: str) -> Path | None:
    pattern = rf"NetworkRuntime\d*_{core}_GCC\.a"
    own = project_dir / "Middlewares" / "ST" / "AI" / "Lib"
    if own.is_dir():
        hits = [p for p in own.iterdir() if re.fullmatch(pattern, p.name)]
        if hits:
            return hits[0]
    for d in _search_dirs(project_dir, ai_code_dir):
        hits = _prefer_version(sorted(_walk(d, pattern, 6), reverse=True), generated_version(ai_code_dir))
        if hits:
            return hits[0]
    arch = CORE_ARCH.get(core, "")
    for r in _prefer_version(stedgeai_roots(), generated_version(ai_code_dir)):
        lib_dir = r / "Middlewares" / "ST" / "AI" / "Lib" / "GCC" / arch
        if lib_dir.is_dir():
            hits = sorted(p for p in lib_dir.iterdir() if re.fullmatch(pattern, p.name))
            if hits:
                return hits[-1]
    return None


# --------------------------------------------------------------------------
# .cproject editing (as text, so the file keeps CubeIDE's exact format)
# --------------------------------------------------------------------------

def _config_span(text: str, config: str) -> tuple[int, int]:
    m = re.search(rf'<configuration\b[^>]*\bname="{re.escape(config)}"[^>]*>', text)
    if not m:
        raise ValueError(f"configuration '{config}' not found in .cproject")
    end = text.index("</configuration>", m.end())
    return m.start(), end


def _tool(text: str, span: tuple[int, int], tool: str):
    """(start, end_of_open_tag, end_of_element, self_closing) of a <tool> in span."""
    rx = re.compile(rf'<tool\b[^>]*\bsuperClass="{re.escape(PREFIX + tool)}"[^>]*?(/?)>')
    m = rx.search(text, span[0], span[1])
    if not m:
        raise ValueError(f"tool {tool} not found in .cproject")
    if m.group(1) == "/":
        return m.start(), m.end(), m.end(), True
    close = text.index("</tool>", m.end())
    return m.start(), m.end(), close + len("</tool>"), False


def cproject_values(text: str, config: str, tool: str, option: str) -> list[str]:
    span = _config_span(text, config)
    t0, t1, t2, _ = _tool(text, span, tool)
    m = re.search(rf'<option\b[^>]*\bsuperClass="{re.escape(PREFIX + tool + ".option." + option)}"[^>]*?(/?)>',
                  text[t0:t2])
    if not m or m.group(1) == "/":
        return []
    body_end = text.index("</option>", t0 + m.end())
    return [html.unescape(v) for v in re.findall(r'<listOptionValue\b[^>]*\bvalue="([^"]*)"', text[t0 + m.end():body_end])]


def cproject_set_values(text: str, config: str, tool: str, option: str, value_type: str,
                        add: list[str], remove=lambda v: False) -> str:
    """Add values to (and drop values matching `remove` from) a list option of a
    tool in one build configuration, creating the option or opening a
    self-closing <tool/> when needed."""
    sc = PREFIX + tool + ".option." + option
    span = _config_span(text, config)
    t0, t1, t2, self_closing = _tool(text, span, tool)
    if self_closing:
        open_tag = text[t0:t1][:-2].rstrip() + ">"
        text = text[:t0] + open_tag + "</tool>" + text[t2:]
        t1, t2 = t0 + len(open_tag), t0 + len(open_tag) + len("</tool>")

    m = re.search(rf'<option\b[^>]*\bsuperClass="{re.escape(sc)}"[^>]*?(/?)>', text[t1:t2])
    if m is None:
        oid = f"{sc}.{random.randint(10**8, 10**9 - 1)}"
        element = (f'\n\t\t\t\t\t\t\t\t\t<option IS_BUILTIN_EMPTY="false" IS_VALUE_EMPTY="false" id="{oid}" '
                   f'superClass="{sc}" valueType="{value_type}"></option>')
        text = text[:t1] + element + text[t1:]
        m = re.search(rf'<option\b[^>]*\bsuperClass="{re.escape(sc)}"[^>]*?(/?)>', text[t1:])
    o_start, o_open_end = t1 + m.start(), t1 + m.end()
    if m.group(1) == "/":
        open_tag = text[o_start:o_open_end][:-2].rstrip() + ">"
        text = text[:o_start] + open_tag + "</option>" + text[o_open_end:]
        o_open_end = o_start + len(open_tag)
    o_close = text.index("</option>", o_open_end)
    body = text[o_open_end:o_close]

    items = re.findall(r'\s*<listOptionValue\b[^>]*/>', body)
    kept = [i for i in items if not remove(html.unescape(re.search(r'value="([^"]*)"', i).group(1)))]
    present = {html.unescape(re.search(r'value="([^"]*)"', i).group(1)) for i in kept}
    indent = re.match(r"\s*", items[0]).group(0) if items else "\n\t\t\t\t\t\t\t\t\t\t"
    new = [f'{indent}<listOptionValue builtIn="false" value="{html.escape(v, quote=True)}"/>'
           for v in add if v not in present]
    tail = re.search(r"\s*$", body).group(0) if items else "\n\t\t\t\t\t\t\t\t\t"
    new_body = "".join(kept + new) + tail
    return text[:o_open_end] + new_body + text[o_close:]


# --------------------------------------------------------------------------
# main.c: move the inference statement into the loop
# --------------------------------------------------------------------------

def _statement_end(code: str, i: int) -> int:
    """End index of the statement starting at i: an if/else chain or up to ';'."""
    m = re.match(r"\s*if\s*\(", code[i:])
    if not m:
        return code.index(";", i) + 1
    j, depth = i + m.end(), 1
    while depth:                      # condition parentheses
        depth += {"(": 1, ")": -1}.get(code[j], 0)
        j += 1
    k = re.match(r"\s*", code[j:]).end() + j
    if code[k] == "{":
        depth, k = 1, k + 1
        while depth:
            depth += {"{": 1, "}": -1}.get(code[k], 0)
            k += 1
    else:
        k = code.index(";", k) + 1
    e = re.match(r"\s*else\b", code[k:])
    if e:
        return _else_end(code, k + e.end())
    return k


def _else_end(code: str, i: int) -> int:
    k = re.match(r"\s*", code[i:]).end() + i
    if code.startswith("if", k):
        return _statement_end(code, k)
    if code[k] == "{":
        depth, k = 1, k + 1
        while depth:
            depth += {"{": 1, "}": -1}.get(code[k], 0)
            k += 1
        return k
    return code.index(";", k) + 1


def move_run_into_loop(main_c: Path) -> str | None:
    """Move every ai_*_run() statement outside while (1) to USER CODE BEGIN 3.
    Returns a description, or None if nothing could be moved."""
    src = main_c.read_text(encoding="utf-8", errors="replace")
    code = strip_comments(src)
    bodies = find_while1_bodies(code)
    outside = [m for m in re.finditer(r"\bai_\w+_run\s*\(", code)
               if not any(a <= m.start() < b for a, b in bodies)]
    marker = re.search(r"/\* USER CODE BEGIN 3 \*/", src)
    if not outside or not marker:
        return None
    m = outside[0]
    line_start = code.rfind("\n", 0, m.start()) + 1
    before = code[line_start:m.start()]
    stmt_start = line_start + (re.search(r"if\s*\(\s*$", before).start() if re.search(r"if\s*\(\s*$", before) else
                               len(before) - len(before.lstrip()))
    stmt_end = _statement_end(code, stmt_start)
    block = src[stmt_start:stmt_end]
    lines = block.splitlines()
    first_indent = len(src[line_start:stmt_start])
    dedented = [lines[0]] + [l[first_indent:] if l[:first_indent].strip() == "" else l.lstrip() for l in lines[1:]]
    moved = "\n" + "\n".join("    " + l if l.strip() else l for l in dedented) + "\n"
    # cut (with its line), then insert after the marker (which comes later in the file)
    cut_end = stmt_end + (1 if src[stmt_end:stmt_end + 1] == "\n" else 0)
    new = src[:line_start] + src[cut_end:]
    mk = re.search(r"/\* USER CODE BEGIN 3 \*/", new)
    new = new[:mk.end()] + moved + new[mk.end():]
    main_c.write_text(new, encoding="utf-8")
    return f"moved the inference call from line {src.count(chr(10), 0, m.start()) + 1} into while (1) (USER CODE BEGIN 3)"


# --------------------------------------------------------------------------
# Repair
# --------------------------------------------------------------------------

def _act(check: str, ok: bool, action: str) -> dict:
    return {"check": check, "ok": ok, "action": action}


def repair_header(project_dir: Path, config: str, ai_code_dir: str | None) -> dict:
    inc = find_runtime_include(project_dir, ai_code_dir)
    if inc is None:
        return _act("header", False, "ai_platform.h not found near the AI code or in an ST Edge AI install "
                                     "(set STEDGEAI_ROOT)")
    dst = project_dir / "Middlewares" / "ST" / "AI" / "Inc"
    copied = 0
    if inc.resolve() != dst.resolve():
        dst.mkdir(parents=True, exist_ok=True)
        for h in inc.glob("*.h"):
            shutil.copy2(h, dst / h.name)
            copied += 1
    cp = project_dir / ".cproject"
    text = cp.read_text(encoding="utf-8")
    text = cproject_set_values(text, config, "c.compiler", "includepaths", "includePath", [AI_INC_REL])
    cp.write_text(text, encoding="utf-8")
    src = f"copied {copied} runtime headers from {inc} and " if copied else ""
    return _act("header", True, f"{src}added {AI_INC_REL} to the include paths ({config})")


def repair_runtime_lib(project_dir: Path, config: str, ai_code_dir: str | None) -> dict:
    cp = project_dir / ".cproject"
    info = read_cproject(project_dir, config)
    fam = family_of(info["mcu"])
    core = FAMILY_CORE.get(fam or "")
    if not core:
        return _act("runtime_lib", False, f"unknown core for MCU {info['mcu']}")
    lib = find_runtime_lib(project_dir, ai_code_dir, core)
    if lib is None:
        return _act("runtime_lib", False, f"no NetworkRuntime*_{core}_GCC.a found (set STEDGEAI_ROOT)")
    dst_dir = project_dir / "Middlewares" / "ST" / "AI" / "Lib"
    dst_dir.mkdir(parents=True, exist_ok=True)
    if lib.resolve() != (dst_dir / lib.name).resolve():
        shutil.copy2(lib, dst_dir / lib.name)
    is_runtime = lambda v: "networkruntime" in v.lower()
    text = cp.read_text(encoding="utf-8")
    text = cproject_set_values(text, config, "c.linker", "libraries", "libs", [f":{lib.name}"], remove=is_runtime)
    text = cproject_set_values(text, config, "c.linker", "directories", "libPaths", [AI_LIB_REL])
    cp.write_text(text, encoding="utf-8")
    return _act("runtime_lib", True, f"linked :{lib.name} ({core}, from {lib.parent}) with -L {AI_LIB_REL} ({config})")


def repair_loop(project_dir: Path) -> dict:
    main_c = next((p for p in (project_dir / "Core/Src/main.c", project_dir / "Src/main.c") if p.is_file()), None)
    if main_c is None:
        return _act("loop", False, "main.c not found")
    done = move_run_into_loop(main_c)
    return _act("loop", bool(done), done or "could not move the call (no USER CODE BEGIN 3 marker?)")


REPAIRS = ("header", "runtime_lib", "loop")


def failing_causes(report: dict) -> list[str]:
    """Known, repairable causes in a build_check report (pre-check or build)."""
    causes = [f["check"] for f in report.get("precheck", []) if f["status"] == "fail" and f["check"] in REPAIRS
              # a missing call cannot be moved into the loop: not repairable here
              and not (f["check"] == "loop" and "outside while" not in f.get("message", ""))]
    for c in (report.get("build") or {}).get("causes", []):
        if c["kind"] == "missing_header" and "ai_platform" in c["key"] and "header" not in causes:
            causes.append("header")
        if c["kind"] in ("ai_runtime", "cannot_find_library") and "runtime_lib" not in causes:
            causes.append("runtime_lib")
    return causes


def repair(project_dir: str, config: str, report: dict, ai_code_dir: str | None) -> list[dict]:
    pdir = Path(project_dir)
    actions = []
    for cause in failing_causes(report):
        try:
            if cause == "header":
                actions.append(repair_header(pdir, config, ai_code_dir))
            elif cause == "runtime_lib":
                actions.append(repair_runtime_lib(pdir, config, ai_code_dir))
            elif cause == "loop":
                actions.append(repair_loop(pdir))
        except Exception as e:
            actions.append(_act(cause, False, f"repair failed: {e}"))
    return actions
