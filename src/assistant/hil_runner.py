#!/usr/bin/env python3
"""
hil_runner.py - hardware-in-the-loop check for STM32 AI firmware over SWD.

No UART needed: the firmware keeps a small probe struct in RAM and the runner
reads it with STM32_Programmer_CLI in HOTPLUG mode (no reset, no halt).

Firmware contract (add to main.c, see the README section in the docstring below):

    typedef struct { uint32_t magic; uint32_t step; float x; float y; } ai_probe_t;
    volatile ai_probe_t ai_probe;                 /* global, not static */
    ...after AI init:          ai_probe.magic = 0xA15EED01u;
    ...after each inference:   ai_probe.x = in_data[0]; ai_probe.y = out_data[0];
                               ai_probe.step++;

Steps:
  1. flash the ELF (under reset), verify, and start it
  2. find the address of `ai_probe` in the ELF symbol table
  3. read the probe a few times while the firmware runs
  4. verdict:
       NOT_RUNNING   magic missing: the firmware never reached the AI init (or wrong ELF)
       NO_INFERENCE  magic ok, step stays 0
       RAN_ONCE      step stays at the same value > 0 (e.g. inference outside while (1))
       RUNNING       step keeps increasing
     With --expect sine, each sample also checks |y - sin(x)| <= tolerance.

Usage (Windows):
  python hil_runner.py --elf E:\\...\\HW_A\\Debug\\HW_A.elf
Exit code: 0 = PASS, 1 = FAIL, 2 = the runner itself could not run.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import struct
import subprocess
import sys
import time
from pathlib import Path

DEFAULT_PROGRAMMER = (
    r"C:\ST\STM32CubeIDE_2.3.0\STM32CubeIDE\plugins"
    r"\com.st.stm32cube.ide.mcu.externaltools.cubeprogrammer.win32_2.2.600.202608181627"
    r"\tools\bin\STM32_Programmer_CLI.exe"
)
PROBE_SYMBOL = "ai_probe"
PROBE_MAGIC = 0xA15EED01
EXPECTED = {"sine": math.sin}


# --------------------------------------------------------------------------
# ELF symbol lookup (no dependencies; ELF32 and ELF64, little endian)
# --------------------------------------------------------------------------

def elf_symbol(elf_path: str | Path, name: str) -> tuple[int, int]:
    """Return (address, size) of a symbol from the ELF .symtab."""
    data = Path(elf_path).read_bytes()
    if data[:4] != b"\x7fELF":
        raise ValueError(f"{elf_path} is not an ELF file")
    is64 = data[4] == 2
    if data[5] != 1:
        raise ValueError("only little-endian ELF is supported")
    if is64:
        shoff, = struct.unpack_from("<Q", data, 0x28)
        shentsize, shnum = struct.unpack_from("<HH", data, 0x3A)
    else:
        shoff, = struct.unpack_from("<I", data, 0x20)
        shentsize, shnum = struct.unpack_from("<HH", data, 0x2E)

    def section(i):
        off = shoff + i * shentsize
        if is64:
            _, typ, _, _, sh_offset, sh_size, sh_link, _, _, sh_entsize = struct.unpack_from("<IIQQQQIIQQ", data, off)
        else:
            _, typ, _, _, sh_offset, sh_size, sh_link, _, _, sh_entsize = struct.unpack_from("<IIIIIIIIII", data, off)
        return typ, sh_offset, sh_size, sh_link, sh_entsize

    for i in range(shnum):
        typ, off, size, link, entsize = section(i)
        if typ != 2:  # SHT_SYMTAB
            continue
        _, stroff, _, _, _ = section(link)
        for j in range(size // entsize):
            e = off + j * entsize
            if is64:
                st_name, _, _, _, st_value, st_size = struct.unpack_from("<IBBHQQ", data, e)
            else:
                st_name, st_value, st_size, _, _, _ = struct.unpack_from("<IIIBBH", data, e)
            end = data.index(b"\0", stroff + st_name)
            if data[stroff + st_name:end].decode(errors="replace") == name:
                return st_value, st_size
    raise KeyError(f"symbol '{name}' not found in {elf_path}: add the probe to main.c")


# --------------------------------------------------------------------------
# STM32_Programmer_CLI
# --------------------------------------------------------------------------

def run_cli(programmer: str, args: list[str], timeout: int = 60) -> tuple[int, str]:
    try:
        p = subprocess.run([programmer, *args], capture_output=True, text=True,
                           encoding="utf-8", errors="replace", timeout=timeout)
    except FileNotFoundError:
        raise RuntimeError(f"STM32_Programmer_CLI not found: {programmer}")
    return p.returncode, (p.stdout or "") + (p.stderr or "")


def flash(programmer: str, elf: str) -> dict:
    t0 = time.time()
    code, out = run_cli(programmer, ["-c", "port=SWD", "mode=UR", "-w", str(elf), "-v", "-rst"], timeout=120)
    errors = [l.strip() for l in out.splitlines() if re.search(r"\berror\b", l, re.I)]
    ok = code == 0 and not errors
    return {"ok": ok, "exit_code": code, "seconds": round(time.time() - t0, 1),
            "errors": errors[:5], "no_board": bool(re.search(r"No (ST-?LINK|debug probe)|not found", out, re.I))
            and not ok}


def read_words(programmer: str, address: int, count: int) -> list[int]:
    code, out = run_cli(programmer, ["-c", "port=SWD", "mode=HOTPLUG", "-r32", hex(address), str(4 * count)])
    words: list[int] = []
    for m in re.finditer(r"0x([0-9A-Fa-f]{8})\s*:\s*((?:[0-9A-Fa-f]{8}\s*)+)", out):
        words += [int(w, 16) for w in m.group(2).split()]
    if code != 0 or len(words) < count:
        tail = " | ".join(out.strip().splitlines()[-3:])
        raise RuntimeError(f"memory read at {hex(address)} failed (exit {code}): {tail}")
    return words[:count]


def as_float(word: int) -> float:
    return struct.unpack("<f", struct.pack("<I", word))[0]


# --------------------------------------------------------------------------
# Verdict
# --------------------------------------------------------------------------

def judge(samples: list[dict], expect: str | None, tolerance: float) -> dict:
    steps = [s["step"] for s in samples]
    if any(s["magic"] != PROBE_MAGIC for s in samples):
        state = "NOT_RUNNING"
        msg = "probe magic not set: the firmware did not reach the AI init (crash, wrong ELF, or probe missing)"
    elif max(steps) == 0:
        state, msg = "NO_INFERENCE", "AI init done, but no inference ran"
    elif steps[-1] == steps[0]:
        state, msg = "RAN_ONCE", (f"inference count stays at {steps[0]}: the model does not run in the loop "
                                  "(e.g. ai_*_run() placed before while (1))")
    elif all(b >= a for a, b in zip(steps, steps[1:])):
        state, msg = "RUNNING", f"inference count rose from {steps[0]} to {steps[-1]}"
    else:
        state, msg = "RESET", "inference count went down: the MCU restarted during the test"

    accuracy = None
    if expect and state in ("RUNNING", "RAN_ONCE"):
        f = EXPECTED[expect]
        errs = [abs(s["y"] - f(s["x"])) for s in samples]
        accuracy = {"expect": expect, "max_abs_error": round(max(errs), 4), "tolerance": tolerance,
                    "ok": max(errs) <= tolerance}
    passed = state == "RUNNING" and (accuracy is None or accuracy["ok"])
    return {"state": state, "message": msg, "accuracy": accuracy, "status": "PASS" if passed else "FAIL"}


def run_hil(elf: str, programmer: str = DEFAULT_PROGRAMMER, samples: int = 4, interval: float = 1.0,
            boot_wait: float = 1.5, expect: str | None = None, tolerance: float = 0.15,
            skip_flash: bool = False) -> dict:
    report: dict = {"elf": str(elf), "flash": None, "samples": [], "status": "FAIL"}
    address, size = elf_symbol(elf, PROBE_SYMBOL)
    report["probe"] = {"symbol": PROBE_SYMBOL, "address": hex(address), "size": size}

    if not skip_flash:
        report["flash"] = flash(programmer, elf)
        if not report["flash"]["ok"]:
            report.update(state="FLASH_FAILED", message="flashing failed" +
                          (": is the board connected?" if report["flash"]["no_board"] else ""))
            return report
        time.sleep(boot_wait)

    for i in range(samples):
        if i:
            time.sleep(interval)
        magic, step, x, y = read_words(programmer, address, 4)
        report["samples"].append({"t": round(i * interval, 2), "magic": magic, "step": step,
                                  "x": round(as_float(x), 4), "y": round(as_float(y), 4)})
    report.update(judge(report["samples"], expect, tolerance))
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Flash an STM32 AI firmware and check it runs, over SWD.")
    ap.add_argument("--elf", required=True)
    ap.add_argument("--programmer", default=DEFAULT_PROGRAMMER, help="path to STM32_Programmer_CLI")
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--interval", type=float, default=1.0, help="seconds between probe reads")
    ap.add_argument("--expect", choices=sorted(EXPECTED), help="check outputs against a known function")
    ap.add_argument("--tolerance", type=float, default=0.15)
    ap.add_argument("--no-flash", action="store_true", help="only read the probe of the running firmware")
    ap.add_argument("--report", help="JSON report path (default: next to the ELF)")
    a = ap.parse_args(argv)
    try:
        r = run_hil(a.elf, a.programmer, a.samples, a.interval, expect=a.expect,
                    tolerance=a.tolerance, skip_flash=a.no_flash)
    except Exception as e:
        print(f"HIL runner error: {e}", file=sys.stderr)
        return 2
    if r.get("flash"):
        f = r["flash"]
        print(f"Flash: {'ok' if f['ok'] else 'FAILED'} ({f['seconds']} s)" + ("".join(f"\n  {e}" for e in f["errors"])))
    print(f"Probe {r['probe']['symbol']} at {r['probe']['address']}")
    for s in r["samples"]:
        print(f"  t={s['t']:>4} s  step={s['step']:<6} x={s['x']:<8} y={s['y']}")
    print(f"State: {r.get('state')} - {r.get('message', '')}")
    if r.get("accuracy"):
        acc = r["accuracy"]
        print(f"Accuracy vs {acc['expect']}: max |error| {acc['max_abs_error']} (tolerance {acc['tolerance']})")
    print(f"Status: {r['status']}")
    out = Path(a.report) if a.report else Path(a.elf).with_name("hil_report.json")
    out.write_text(json.dumps(r, indent=2), encoding="utf-8")
    print(f"Report: {out}")
    return 0 if r["status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
