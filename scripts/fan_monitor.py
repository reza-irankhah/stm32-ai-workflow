#!/usr/bin/env python3
"""
fan_monitor.py - put the fan network on the Discovery and check it there.

  setup    copy the clean project, add the sensor code, the generated network and
           firmware/fan_monitor, build, flash
  check    record 8 s, let the board and the PC classify the same samples and
           compare the numbers (hardware validation of the network)
  watch    show live what the board says and save it

The same firmware can still record data: record_accel.py and record_fan.py work
with it, because setup writes the new ELF path to --capture-work.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import record_accel as ra                       # noqa: E402
from record_accel import bc, hil                # noqa: E402

MAGIC = 0xFA4E0001
FIELDS = ["magic", "state", "windows", "result", "run_cycles", "core_hz", "lost",
          "test_request", "test_served", "test_windows"]
CLASSES = ["normal", "unbalanced", "outlet blocked"]
WINDOW, TEST_WINDOWS = 1024, 12
ERRORS = {0xE1: "the network could not be created", 0xE2: "the network could not be initialised",
          0xE3: "the inference failed", 0xE4: "no data from the accelerometer"}


def patch_main(text: str) -> str:
    text = ra.patch_main(text)
    for old, new in (('#include "accel_capture.h"', '#include "accel_capture.h"\n#include "fan_monitor.h"'),
                     ("  Accel_Init();", "  Accel_Init();\n  Fan_Init();"),
                     ("    Accel_Process();", "    Accel_Process();\n    Fan_Process();")):
        text = text.replace(old, new)
    return text


def prepare_project(src: Path, dst: Path, network: Path) -> list[dict]:
    """Copy the project and add everything the firmware needs. No build."""
    from src.assistant import self_repair as sr
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("Debug", "Release", ".metadata", "*_build.log"))
    inc, csrc = dst / "Core" / "Inc", dst / "Core" / "Src"
    for name in ("accel_capture", "fan_monitor"):
        shutil.copy(ROOT / "firmware" / name / f"{name}.h", inc)
        shutil.copy(ROOT / "firmware" / name / f"{name}.c", csrc)
    for f in network.iterdir():
        if f.suffix in (".c", ".h"):
            shutil.copy(f, inc if f.suffix == ".h" else csrc)
    main_c = csrc / "main.c"
    main_c.write_text(patch_main(main_c.read_text(encoding="utf-8")), encoding="utf-8")
    return [sr.repair_header(dst, "Debug", str(network)), sr.repair_runtime_lib(dst, "Debug", str(network))]


def setup(a) -> int:
    src, work = Path(a.project).resolve(), Path(a.work).resolve()
    network, dst = work / "generated", work / src.name
    if not (network / "network.c").is_file():
        raise RuntimeError(f"no generated network in {network}: run fan_4_model.bat first")
    for r in prepare_project(src, dst, network):
        print(("ok: " if r["ok"] else "FAILED: ") + r["action"])
        if not r["ok"]:
            return 1
    name = bc.eclipse_project_name(dst)
    elf = dst / "Debug" / f"{name}.elf"
    b = bc.run_build(a.headless, work, name, "Debug", elf, 600, work / "build.log",
                     import_dir=None if bc.is_in_workspace(work, name) else dst)
    print(f"Build: exit {b['exit_code']}, fresh ELF {b['elf_fresh']}, {b['seconds']} s")
    if b["exit_code"] != 0 or not b["elf_fresh"]:
        print(f"Build failed, see {work / 'build.log'}")
        return 1
    f = hil.flash(a.programmer, str(elf))
    print(f"Flash: {'ok' if f['ok'] else 'FAILED'} ({f['seconds']} s) {' | '.join(f['errors'])}")
    if not f["ok"]:
        return 1
    text = json.dumps({"elf": str(elf), "built": datetime.now().isoformat()}, indent=2)
    (work / "setup.json").write_text(text)
    if a.capture_work:
        (Path(a.capture_work) / "setup.json").write_text(text)
    time.sleep(7)
    m = Monitor(a.programmer, elf)
    h = m.header()
    print(f"Running: {h['windows']} windows, one inference {1000 * h['run_cycles'] / h['core_hz']:.1f} ms")
    return 0 if h["windows"] else 1


class Monitor:
    def __init__(self, programmer: str, elf: Path):
        self.programmer = programmer
        self.addr = hil.elf_symbol(elf, "fan_mon")[0]

    def words(self, offset: int, n: int) -> list[int]:
        return hil.read_words(self.programmer, self.addr + 4 * offset, n)

    def header(self) -> dict:
        w = self.words(0, len(FIELDS) + 6)
        h = dict(zip(FIELDS, w))
        if h["magic"] != MAGIC:
            raise RuntimeError("the fan monitor is not running on the board: run 'setup' first")
        if h["state"] != 1:
            raise RuntimeError(ERRORS.get(h["state"], f"unexpected state {h['state']}"))
        v = [hil.as_float(x) for x in w[len(FIELDS):]]
        return {**h, "now": v[:3], "mean": v[3:]}

    def classify_recording(self) -> list[list[float]]:
        """The board classifies the recording that is in its RAM."""
        h = self.header()
        req = (h["test_served"] + 1) & 0xFFFFFFFF
        ra.write_word(self.programmer, self.addr + 4 * FIELDS.index("test_request"), req)
        for _ in range(10):
            time.sleep(1)
            h = self.header()
            if h["test_served"] == req:
                break
        else:
            raise RuntimeError("the board did not answer the test request")
        n = h["test_windows"]
        v = [hil.as_float(x) for x in self.words(len(FIELDS) + 6, 3 * n)]
        return [v[3 * i:3 * i + 3] for i in range(n)]


def pc_result(model: Path, csv_file: Path, n: int):
    """The same preparation as train_fan_model.py, on the same counts."""
    import numpy as np
    import tensorflow as tf
    counts = np.round(np.loadtxt(csv_file, delimiter=",", skiprows=1) / 6e-5)
    it = tf.lite.Interpreter(str(model))
    it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    res = []
    for k in range(n):
        w = counts[k * WINDOW:(k + 1) * WINDOW]
        it.set_tensor(i, ((w - w.mean(0)) * 0.06 / 50.0).astype("float32")[None])
        it.invoke()
        res.append(it.get_tensor(o)[0].tolist())
    return res


def check(a) -> int:
    work = Path(a.work).resolve()
    data = work / "data"
    before = set(data.glob("*.csv")) if data.is_dir() else set()
    if ra.record(argparse.Namespace(work=str(work), label="check", note="board against PC",
                                    programmer=a.programmer)) == 2:
        return 2
    csv_file = (set(data.glob("*.csv")) - before).pop()
    m = Monitor(a.programmer, ra.elf_path(work))
    board = m.classify_recording()
    pc = pc_result(work / "fan_cnn.tflite", csv_file, len(board))
    diffs = [abs(x - y) for p, q in zip(board, pc) for x, y in zip(p, q)]
    h = m.header()
    top = [max(range(3), key=p.__getitem__) for p in board]
    # written as "not all below", so that NaN fails too
    ok = len(board) == TEST_WINDOWS and all(d < a.tolerance for d in diffs)
    print(f"Board and PC: {len(board)} windows, largest difference {max(diffs):.1e} (allowed {a.tolerance})")
    print(f"Inference: {1000 * h['run_cycles'] / h['core_hz']:.2f} ms, samples lost {h['lost']}")
    print("Result: " + ", ".join(f"{CLASSES[c]} {top.count(c)}" for c in sorted(set(top))))
    print("Status: " + ("PASS" if ok else "FAIL"))
    report = {"status": "PASS" if ok else "FAIL", "recording": csv_file.name, "largest_difference": max(diffs),
              "tolerance": a.tolerance, "inference_ms": 1000 * h["run_cycles"] / h["core_hz"],
              "board": board, "pc": pc}
    (work / "board_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0 if ok else 1


def watch(a) -> int:
    work = Path(a.work).resolve()
    m = Monitor(a.programmer, ra.elf_path(work))
    out = work / f"live_{datetime.now():%Y%m%d_%H%M%S}.csv"
    print("Press Ctrl+C to stop. The result is the mean of the last 5 s.\n")
    with out.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "windows", "result", *(f"mean_{c.replace(' ', '_')}" for c in CLASSES)])
        try:
            t_end = time.monotonic() + a.seconds
            while time.monotonic() < t_end:
                h = m.header()
                now = f"{datetime.now():%H:%M:%S}"
                w.writerow([now, h["windows"], CLASSES[h["result"]], *(f"{x:.4f}" for x in h["mean"])])
                f.flush()
                print(f"{now}  {CLASSES[h['result']]:15}" +
                      "   ".join(f"{c} {100 * x:3.0f} %" for c, x in zip(CLASSES, h["mean"])), flush=True)
                time.sleep(1)
        except KeyboardInterrupt:
            pass
    print(f"\nSaved {out}")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Fan network on the Discovery board.")
    ap.add_argument("--programmer", default=os.environ.get("STM32_PROGRAMMER_CLI", hil.DEFAULT_PROGRAMMER))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--project", required=True)
    s.add_argument("--work", required=True)
    s.add_argument("--capture-work")
    s.add_argument("--headless", default=os.environ.get("STM32CUBEIDE_HEADLESS", bc.DEFAULT_HEADLESS))
    c = sub.add_parser("check")
    c.add_argument("--work", required=True)
    c.add_argument("--tolerance", type=float, default=0.001)
    w = sub.add_parser("watch")
    w.add_argument("--work", required=True)
    w.add_argument("--seconds", type=float, default=600)
    a = ap.parse_args(argv)
    try:
        return {"setup": setup, "check": check, "watch": watch}[a.cmd](a)
    except (RuntimeError, OSError, KeyError) as e:
        print(f"ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
