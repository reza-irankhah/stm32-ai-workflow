#!/usr/bin/env python3
"""
build_checker.py - deterministic integration checker for STM32CubeIDE projects.

Stage 1, pre-check (static, no build):
  * ai_platform.h is reachable from the C compiler include paths
  * an X-CUBE-AI runtime library (NetworkRuntime*.a) is linked and found,
    and its core (CM4, CM7, ...) matches the target MCU family
  * the inference call ai_<network>_run() sits inside while (1) in main.c
  * include / library paths that are absolute and outside the project (fragile)

Stage 2, build:
  * headless clean build with STM32CubeIDE (headless-build.bat / .sh)
  * success = exit code 0 AND a fresh ELF file
  * first useful error, and all errors grouped by root cause

Usage (Windows, CubeIDE closed):
  python build_checker.py --workspace E:\\LandGraph_Lab\\ws_russo_test --project case_B

Exit code: 0 = PASS, 1 = FAIL, 2 = the checker itself could not run.
A JSON report is written next to the build log (see --report).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass, field
from pathlib import Path

DEFAULT_HEADLESS = r"C:\ST\STM32CubeIDE_2.3.0\STM32CubeIDE\headless-build.bat"

# MCU family -> Cortex core used in X-CUBE-AI runtime library names.
FAMILY_CORE = {
    "F0": "CM0", "G0": "CM0PLUS", "L0": "CM0PLUS", "C0": "CM0PLUS",
    "F1": "CM3", "F2": "CM3", "L1": "CM3",
    "F3": "CM4", "F4": "CM4", "G4": "CM4", "L4": "CM4", "WB": "CM4", "WL": "CM4",
    "F7": "CM7", "H7": "CM7",
    "L5": "CM33", "U5": "CM33", "H5": "CM33",
    "N6": "CM55",
}


@dataclass
class Finding:
    check: str
    status: str  # "ok" | "fail" | "warn" | "skip"
    message: str
    hint: str = ""
    detail: dict = field(default_factory=dict)


# --------------------------------------------------------------------------
# .cproject reading
# --------------------------------------------------------------------------

def read_cproject(project_dir: Path, config: str) -> dict:
    """Return include paths, libraries, library dirs, all option values and MCU
    of one build configuration (e.g. Debug) from the Eclipse .cproject file."""
    root = ET.parse(project_dir / ".cproject").getroot()
    conf = next((c for c in root.iter("configuration") if c.get("name") == config), None)
    if conf is None:
        names = sorted({c.get("name") for c in root.iter("configuration") if c.get("name")})
        raise ValueError(f"configuration '{config}' not in .cproject (found: {', '.join(names)})")

    out = {"includes": [], "libs": [], "libdirs": [], "all_values": [], "mcu": None}
    for opt in conf.iter("option"):
        key = f"{opt.get('superClass', '')} {opt.get('id', '')}"
        values = [v.get("value") for v in opt.findall("listOptionValue") if v.get("value")]
        out["all_values"].extend(values)
        if "compiler.option.includepaths" in key:
            out["includes"].extend(values)
        elif "linker.option.libraries" in key:
            out["libs"].extend(values)
        elif "linker.option.directories" in key:
            out["libdirs"].extend(values)
        if "target_mcu" in key and opt.get("value"):
            out["mcu"] = opt.get("value")
    return out


def resolve_path(value: str, project_dir: Path, workspace: Path, build_dir: Path) -> Path | None:
    """Resolve an Eclipse path value. Relative paths are relative to the build
    folder (e.g. Debug), as in the generated makefiles."""
    v = value.strip().strip('"')
    v = v.replace("${ProjDirPath}", str(project_dir)).replace("${ProjName}", project_dir.name)
    m = re.match(r"\$\{workspace_loc:/?(.*?)\}(.*)", v)
    if m:
        v = str(workspace / m.group(1)) + m.group(2)
    if "${" in v:
        return None  # a variable we do not know; reported as unresolved
    p = Path(v)
    if not p.is_absolute():
        p = build_dir / p
    return p.resolve()


def is_under(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
        return True
    except ValueError:
        return False


# --------------------------------------------------------------------------
# Pre-check
# --------------------------------------------------------------------------

def check_header(cp: dict, project_dir: Path, workspace: Path, build_dir: Path) -> Finding:
    resolved, unresolved = [], []
    for v in cp["includes"]:
        p = resolve_path(v, project_dir, workspace, build_dir)
        (resolved if p else unresolved).append(p or v)
    hits = [str(p) for p in resolved if (p / "ai_platform.h").is_file()]
    if hits:
        return Finding("header", "ok", "ai_platform.h is on the include path", detail={"found_in": hits})
    candidates = [str(p.parent) for p in project_dir.rglob("ai_platform.h")][:3]
    hint = "Add the folder that holds ai_platform.h to MCU GCC Compiler > Include paths."
    if candidates:
        hint += f" Found in the project at: {candidates[0]}"
    return Finding("header", "fail", "ai_platform.h is not on any include path", hint,
                   {"include_paths": [str(p) for p in resolved], "unresolved": unresolved,
                    "candidates": candidates})


def family_of(mcu: str | None) -> str | None:
    if not mcu:
        return None
    m = re.match(r"STM32([A-Z]{1,2}\d|[A-Z]{2})", mcu.upper())
    if not m:
        return None
    fam = m.group(1)
    if fam in FAMILY_CORE:
        return fam
    return fam[:2] if fam[:2] in FAMILY_CORE else None


def check_runtime_lib(cp: dict, project_dir: Path, workspace: Path, build_dir: Path) -> Finding:
    refs = [v for v in cp["all_values"] if "networkruntime" in v.lower()]
    if not refs:
        return Finding("runtime_lib", "fail", "no NetworkRuntime library is linked",
                       "Add the runtime (e.g. :NetworkRuntime1020_CM4_GCC.a) to MCU GCC Linker > "
                       "Libraries and its folder to Library search path.")
    ref = refs[0].strip().strip('"')
    # -l:name.a uses the exact file name; -lname uses libname.a
    if ref.startswith(":"):
        fname = ref[1:]
    elif ref.lower().endswith(".a"):
        fname = Path(ref).name
    else:
        fname = f"lib{ref}.a"

    dirs = [resolve_path(v, project_dir, workspace, build_dir) for v in cp["libdirs"]]
    dirs = [d for d in dirs if d]
    direct = resolve_path(ref, project_dir, workspace, build_dir) if ref.lower().endswith(".a") else None
    found = [str(d / fname) for d in dirs if (d / fname).is_file()]
    if direct and direct.is_file():
        found.append(str(direct))

    detail = {"reference": ref, "file": fname, "library_dirs": [str(d) for d in dirs], "mcu": cp["mcu"]}
    if not found:
        return Finding("runtime_lib", "fail", f"{fname} is referenced but not found in any library path",
                       "Add the folder holding the .a file to MCU GCC Linker > Library search path (-L).",
                       detail)

    fam = family_of(cp["mcu"])
    lib_core = re.search(r"_(CM\d+(?:PLUS)?)_", fname.upper())
    if fam and lib_core and lib_core.group(1) != FAMILY_CORE[fam]:
        return Finding("runtime_lib", "fail",
                       f"{fname} is for {lib_core.group(1)}, but {cp['mcu']} is a {FAMILY_CORE[fam]}",
                       f"Use the NetworkRuntime library built for {FAMILY_CORE[fam]}.", detail)
    detail["found"] = found
    return Finding("runtime_lib", "ok", f"{fname} is linked and found", detail=detail)


def strip_comments(src: str) -> str:
    """Blank out C comments but keep every character position and newline."""
    def blank(m):
        return re.sub(r"[^\n]", " ", m.group(0))
    return re.sub(r"/\*.*?\*/|//[^\n]*", blank, src, flags=re.S)


def find_while1_bodies(code: str) -> list[tuple[int, int]]:
    bodies = []
    for m in re.finditer(r"\bwhile\s*\(\s*1\s*\)\s*\{", code):
        depth, i = 1, m.end()
        while i < len(code) and depth:
            depth += {"{": 1, "}": -1}.get(code[i], 0)
            i += 1
        bodies.append((m.end(), i))
    return bodies


def check_loop(project_dir: Path) -> Finding:
    main_c = next((p for p in (project_dir / "Core/Src/main.c", project_dir / "Src/main.c") if p.is_file()), None)
    if main_c is None:
        return Finding("loop", "skip", "main.c not found under Core/Src or Src")
    src = main_c.read_text(encoding="utf-8", errors="replace")
    code = strip_comments(src)
    calls = list(re.finditer(r"\bai_\w+_run\s*\(", code))
    if not calls:
        return Finding("loop", "fail", "no ai_<network>_run() call in main.c",
                       "The model is never executed. Check modify_main_c.", {"file": str(main_c)})
    bodies = find_while1_bodies(code)
    outside = [c for c in calls if not any(a <= c.start() < b for a, b in bodies)]
    lines = [code.count("\n", 0, c.start()) + 1 for c in outside]
    if outside:
        return Finding("loop", "fail",
                       f"ai_*_run() at line {', '.join(map(str, lines))} of main.c is outside while (1): "
                       "it compiles, but the model runs only once",
                       "Move it into USER CODE BEGIN 3, inside the loop.",
                       {"file": str(main_c), "lines": lines})
    return Finding("loop", "ok", "ai_*_run() is inside while (1)", detail={"file": str(main_c)})


def check_absolute_paths(cp: dict, project_dir: Path, workspace: Path, build_dir: Path) -> Finding:
    risky = []
    for v in cp["includes"] + cp["libdirs"]:
        raw = v.strip().strip('"')
        if re.match(r"^([A-Za-z]:[\\/]|/)", raw):
            p = resolve_path(v, project_dir, workspace, build_dir)
            if p and not is_under(p, project_dir):
                risky.append(raw)
    if risky:
        return Finding("paths", "warn", f"{len(risky)} absolute path(s) point outside the project",
                       "Fine on this PC, but the project breaks on another machine or if these folders "
                       "move. Copy the headers and library into the project (e.g. Middlewares/ST/AI) "
                       "and use relative paths.", {"paths": risky})
    return Finding("paths", "ok", "no absolute paths outside the project")


def precheck(project_dir: Path, workspace: Path, config: str) -> list[Finding]:
    build_dir = project_dir / config
    try:
        cp = read_cproject(project_dir, config)
    except Exception as e:  # missing or malformed .cproject
        return [Finding("cproject", "fail", f"cannot read .cproject: {e}")]
    return [
        check_header(cp, project_dir, workspace, build_dir),
        check_runtime_lib(cp, project_dir, workspace, build_dir),
        check_loop(project_dir),
        check_absolute_paths(cp, project_dir, workspace, build_dir),
    ]


# --------------------------------------------------------------------------
# Build and log parsing
# --------------------------------------------------------------------------

NOISE = re.compile(r"dangerous relocation|^make(\[\d+\])?: \*\*\*|ld returned \d+ exit status"
                   r"|Build might be incomplete|terminated with exit code", re.I)

PATTERNS = [
    ("missing_header", re.compile(r"fatal error: ([\w./\\-]+): No such file or directory")),
    ("undefined_reference", re.compile(r"undefined reference to [`'\u2018]([\w$]+)[`'\u2019]")),
    ("undeclared", re.compile(r"[`'\u2018](\w+)[`'\u2019] undeclared")),
    ("cannot_find_library", re.compile(r"cannot find -l:?([\w.\-]+)")),
    ("memory_overflow", re.compile(r"region [`'\u2018](\w+)[`'\u2019] overflowed")),
    ("error", re.compile(r"\berror:\s*(.+)")),
]

HINTS = {
    "missing_header": "Add the folder of this header to MCU GCC Compiler > Include paths.",
    "ai_runtime": "Link the NetworkRuntime library for this core (MCU GCC Linker > Libraries, -l:) "
                  "and add its folder (-L).",
    "undefined_reference": "A function is declared but not linked: a missing source file or library.",
    "undeclared": "A name used by the injected code is not defined in this project (e.g. a GPIO pin "
                  "label). Define it in CubeMX or change the injected code.",
    "cannot_find_library": "The library file is not in any Library search path.",
    "memory_overflow": "The program does not fit in this memory region: the model may be too large "
                       "for the target (try more compression or a bigger MCU).",
    "error": "",
}


RUNTIME_PREFIXES = ("ai_", "forward_", "nl_func_", "func_")
GENERATED_MODEL_FILE = re.compile(r"\bnetwork\w*\.(?:o|c)\b")


def is_runtime_symbol(symbol: str, line: str) -> bool:
    """An undefined reference belongs to the X-CUBE-AI runtime when the symbol is
    a runtime API or layer kernel (ai_*, forward_*, nl_func_*), or when the
    reference comes from the generated model code (network*.o / network*.c)."""
    return symbol.startswith(RUNTIME_PREFIXES) or bool(GENERATED_MODEL_FILE.search(line))


def parse_log(log: str) -> dict:
    hits = []
    for line in log.splitlines():
        if NOISE.search(line):
            continue
        for kind, rx in PATTERNS:
            m = rx.search(line)
            if m:
                key = m.group(1).strip()
                if kind == "undefined_reference" and is_runtime_symbol(key, line):
                    kind, key = "ai_runtime", "X-CUBE-AI runtime functions"
                hits.append((kind, key, line.strip()))
                break
    causes: dict[tuple[str, str], dict] = {}
    for kind, key, line in hits:
        c = causes.setdefault((kind, key), {"kind": kind, "key": key, "lines": 0, "first": line,
                                            "hint": HINTS.get(kind, "")})
        c["lines"] += 1
    return {
        "error_lines": len(hits),
        "first_error": hits[0][2] if hits else None,
        "causes": list(causes.values()),
    }


def run_build(headless: str, workspace: Path, project: str, config: str, elf: Path,
              timeout: int, log_path: Path, import_dir: Path | None = None) -> dict:
    cmd = [headless]
    # The IDE executable itself needs the headless-build application;
    # headless-build.bat / .sh add these arguments on their own.
    exe = re.split(r"[\\/]", headless)[-1].lower()
    if exe.removesuffix(".exe") in ("stm32cubeidec", "stm32cubeide"):
        cmd += ["--launcher.suppressErrors", "-nosplash",
                "-application", "org.eclipse.cdt.managedbuilder.core.headlessbuild"]
    cmd += ["-data", str(workspace)]
    if import_dir is not None:  # project not yet known to this workspace
        cmd += ["-import", str(import_dir)]
    cmd += ["-cleanBuild", f"{project}/{config}"]
    start = time.time()
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8",
                              errors="replace", timeout=timeout)
    except FileNotFoundError:
        raise RuntimeError(f"headless build script not found: {headless}")
    except subprocess.TimeoutExpired:
        return {"exit_code": None, "timed_out": True, "seconds": timeout, "elf": str(elf),
                "elf_fresh": False, "log": str(log_path), **parse_log("")}
    seconds = round(time.time() - start, 1)
    log = (proc.stdout or "") + (proc.stderr or "")
    log_path.write_text(log, encoding="utf-8")
    elf_fresh = elf.is_file() and elf.stat().st_mtime >= start - 2
    result = {"exit_code": proc.returncode, "timed_out": False, "seconds": seconds,
              "elf": str(elf), "elf_fresh": elf_fresh, "log": str(log_path), **parse_log(log)}
    if re.search(r"workspace.{0,40}(in use|locked)", log, re.I):
        result["note"] = "the workspace seems to be open in CubeIDE: close the IDE and run again"
    return result


# --------------------------------------------------------------------------
# Main entry, usable from a LangGraph node
# --------------------------------------------------------------------------

def run_checker(workspace: str, project: str, config: str = "Debug",
                headless: str = DEFAULT_HEADLESS, project_dir: str | None = None,
                skip_build: bool = False, timeout: int = 600, out_dir: str | None = None,
                import_project: bool = False) -> dict:
    ws = Path(workspace).resolve()
    pdir = Path(project_dir).resolve() if project_dir else ws / project
    if not (pdir / ".cproject").is_file():
        raise RuntimeError(f"no .cproject in {pdir}")
    out = Path(out_dir).resolve() if out_dir else pdir
    out.mkdir(parents=True, exist_ok=True)

    findings = precheck(pdir, ws, config)
    report = {"project": project, "config": config, "project_dir": str(pdir),
              "precheck": [asdict(f) for f in findings], "build": None}

    if not skip_build:
        report["build"] = run_build(headless, ws, project, config, pdir / config / f"{project}.elf",
                                    timeout, out / f"{project}_{config}_build.log",
                                    import_dir=pdir if import_project else None)

    pre_fail = any(f.status == "fail" for f in findings)
    b = report["build"]
    if b is None:
        build_ok = None
    else:
        build_ok = b["exit_code"] == 0 and b["elf_fresh"]
        if b["exit_code"] == 0 and not b["elf_fresh"]:
            b.setdefault("note", "exit code 0 but no fresh ELF: treated as a failure")
    report["status"] = "PASS" if not pre_fail and build_ok is not False else "FAIL"
    if build_ok is None and not pre_fail:
        report["status"] = "PRECHECK_PASS"
    return report


def eclipse_project_name(project_dir: Path) -> str:
    """Project name as Eclipse knows it (<name> in .project), else the folder name."""
    try:
        name = ET.parse(Path(project_dir) / ".project").getroot().findtext("name")
        if name and name.strip():
            return name.strip()
    except Exception:
        pass
    return Path(project_dir).name


def is_in_workspace(workspace: Path, project: str) -> bool:
    """True if the Eclipse workspace already has this project registered."""
    meta = Path(workspace) / ".metadata" / ".plugins" / "org.eclipse.core.resources" / ".projects" / project
    return meta.is_dir()


def summarize(r: dict) -> str:
    """One short failure summary: the first failing pre-check, else the first build error."""
    fails = [f for f in r["precheck"] if f["status"] == "fail"]
    if fails:
        f = fails[0]
        return f"{f['message']}. {f['hint']}".strip()
    b = r.get("build") or {}
    if b.get("first_error"):
        cause = b["causes"][0]
        return f"Build failed: {b['first_error']}" + (f" -> {cause['hint']}" if cause.get("hint") else "")
    if b.get("note"):
        return b["note"]
    return ""


def print_report(r: dict) -> None:
    mark = {"ok": "OK  ", "fail": "FAIL", "warn": "WARN", "skip": "SKIP"}
    print(f"\n== {r['project']} / {r['config']} ==")
    print("Pre-check:")
    for f in r["precheck"]:
        print(f"  [{mark[f['status']]}] {f['message']}")
        if f["hint"] and f["status"] in ("fail", "warn"):
            print(f"         -> {f['hint']}")
        if f["status"] == "warn":
            for p in f["detail"].get("paths", []):
                print(f"            {p}")
    b = r["build"]
    if b:
        print(f"Build: exit code {b['exit_code']}, fresh ELF: {'yes' if b['elf_fresh'] else 'no'}, "
              f"{b['seconds']} s")
        if b.get("note"):
            print(f"  note: {b['note']}")
        if b["first_error"]:
            print(f"  first error: {b['first_error']}")
            print(f"  {b['error_lines']} error line(s), {len(b['causes'])} cause(s):")
            for c in b["causes"]:
                print(f"    - {c['kind']}: {c['key']} ({c['lines']} line(s))")
                if c["hint"]:
                    print(f"      -> {c['hint']}")
        print(f"  log: {b['log']}")
    print(f"Status: {r['status']}\n")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Pre-check and headless clean build for an STM32CubeIDE project.")
    ap.add_argument("--workspace", required=True, help="CubeIDE workspace folder (-data)")
    ap.add_argument("--project", required=True, help="project name in the workspace")
    ap.add_argument("--config", default="Debug")
    ap.add_argument("--project-dir", help="project folder, if not <workspace>/<project>")
    ap.add_argument("--headless", default=DEFAULT_HEADLESS, help="path to headless-build.bat or .sh")
    ap.add_argument("--precheck-only", action="store_true", help="skip the build")
    ap.add_argument("--timeout", type=int, default=600, help="build timeout in seconds")
    ap.add_argument("--report", help="JSON report path (default: <project>/build_check_report.json)")
    a = ap.parse_args(argv)
    try:
        r = run_checker(a.workspace, a.project, a.config, a.headless, a.project_dir,
                        a.precheck_only, a.timeout,
                        import_project=not is_in_workspace(Path(a.workspace), a.project))
    except Exception as e:
        print(f"checker error: {e}", file=sys.stderr)
        return 2
    print_report(r)
    report_path = Path(a.report) if a.report else Path(r["project_dir"]) / "build_check_report.json"
    report_path.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(f"Report: {report_path}")
    return 0 if r["status"] in ("PASS", "PRECHECK_PASS") else 1


if __name__ == "__main__":
    sys.exit(main())
