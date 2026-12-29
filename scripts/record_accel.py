#!/usr/bin/env python3
"""
record_accel.py - record labelled windows from the accelerometer on the
STM32F407G-DISC1 over the ST-LINK cable, and check their quality.

  setup    copy a clean CubeMX project, add firmware/accel_capture, build, flash
  record   start a recording on the board, read it back, check it, save it

Each recording gives <out>/<label>_<time>.csv (x_g, y_g, z_g) and a .json with
the settings, the measured sample rate and the quality checks.

  python scripts\\record_accel.py setup  --project E:\\...\\F407_Clean_Sine --work E:\\...\\accel_capture
  python scripts\\record_accel.py record --work E:\\...\\accel_capture --label still
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import struct
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "assistant"))
import build_checker as bc  # noqa: E402
import hil_runner as hil    # noqa: E402

SRC = ROOT / "firmware" / "accel_capture"
MAGIC = 0xACCE1501
FIELDS = ["magic", "state", "who_am_i", "nominal_hz", "ug_per_lsb", "n_samples",
          "overruns", "cycles", "core_hz", "request", "served"]
HEADER = 4 * len(FIELDS)
IDLE, DONE = 1, 3
SENSORS = {0x3F: "LIS3DSH", 0x3B: "LIS302DL"}
ERRORS = {0xE1: "unknown accelerometer (WHO_AM_I)", 0xE2: "the sensor stopped giving data"}


def patch_main(text: str) -> str:
    def after(marker: str, code: str, s: str) -> str:
        if s.count(marker) != 1:
            raise RuntimeError(f"'{marker}' not found once in main.c")
        return s.replace(marker, marker + "\n" + code)
    text = after("/* USER CODE BEGIN Includes */", '#include "accel_capture.h"', text)
    text = after("/* USER CODE BEGIN 2 */", "  Accel_Init();", text)
    return after("/* USER CODE BEGIN 3 */", "    Accel_Process();", text)


def elf_path(work: Path) -> Path:
    return Path(json.loads((work / "setup.json").read_text())["elf"])


def setup(a) -> int:
    src, work = Path(a.project).resolve(), Path(a.work).resolve()
    dst = work / src.name
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns("Debug", "Release", ".metadata", "*_build.log"))
    shutil.copy(SRC / "accel_capture.h", dst / "Core" / "Inc")
    shutil.copy(SRC / "accel_capture.c", dst / "Core" / "Src")
    main_c = dst / "Core" / "Src" / "main.c"
    main_c.write_text(patch_main(main_c.read_text(encoding="utf-8")), encoding="utf-8")

    name = bc.eclipse_project_name(dst)
    elf = dst / "Debug" / f"{name}.elf"
    known = bc.is_in_workspace(work, name)
    b = bc.run_build(a.headless, work, name, "Debug", elf, 600, work / "build.log",
                     import_dir=None if known else dst)
    print(f"Build: exit {b['exit_code']}, fresh ELF {b['elf_fresh']}, {b['seconds']} s")
    if b["exit_code"] != 0 or not b["elf_fresh"]:
        print(f"Build failed, see {work / 'build.log'}")
        return 1
    f = hil.flash(a.programmer, str(elf))
    print(f"Flash: {'ok' if f['ok'] else 'FAILED'} ({f['seconds']} s) {' | '.join(f['errors'])}")
    if not f["ok"]:
        return 1
    (work / "setup.json").write_text(json.dumps({"elf": str(elf), "built": datetime.now().isoformat()}, indent=2))
    time.sleep(1.5)
    h = header(a.programmer, hil.elf_symbol(elf, "accel_cap")[0])
    print(f"Sensor: {SENSORS.get(h['who_am_i'], 'unknown')} (WHO_AM_I {h['who_am_i']:#04x}), "
          f"{h['nominal_hz']} Hz, {h['ug_per_lsb'] / 1000} mg per count")
    return 0 if h["state"] == IDLE else 1


def header(programmer: str, addr: int) -> dict:
    h = dict(zip(FIELDS, hil.read_words(programmer, addr, len(FIELDS))))
    if h["magic"] != MAGIC:
        raise RuntimeError("the recording firmware is not running on the board: run 'setup' first")
    return h


def write_word(programmer: str, addr: int, value: int) -> None:
    code, out = hil.run_cli(programmer, ["-c", "port=SWD", "mode=HOTPLUG", "-w32", hex(addr), hex(value)])
    if code != 0:
        raise RuntimeError("write failed: " + " | ".join(out.strip().splitlines()[-3:]))


def quality(rows, h: dict, fs: float) -> tuple[dict, list[str]]:
    """Measurements in g and the list of problems. Pure code, no LLM."""
    import numpy as np
    g = np.asarray(rows, float) * h["ug_per_lsb"] / 1e6
    mean, std = g.mean(0), g.std(0)
    full = 32767 if h["who_am_i"] == 0x3F else 127
    clipped = int((np.abs(np.asarray(rows)) >= full - 1).any(1).sum())
    ac = (g - mean) * np.hanning(len(g))[:, None]
    spec = (np.abs(np.fft.rfft(ac, axis=0)) ** 2).sum(1)
    freq = np.fft.rfftfreq(len(g), 1 / fs)
    # Fan band. The board shows a broad hump around 550-650 Hz even at rest.
    band = (freq >= 5) & (freq <= 500)
    scale = 2 / (np.hanning(len(g)) ** 2).sum() / len(g)
    m = {"mean_g": mean.round(4).tolist(), "std_mg": (std * 1000).round(3).tolist(),
         "gravity_g": round(float(np.linalg.norm(mean)), 4), "clipped": clipped,
         "vib_5_500hz_mg": round(float(np.sqrt(spec[band].sum() * scale)) * 1000, 2),
         "peak_hz": round(float(freq[band][spec[band].argmax()]), 1)}
    bad = []
    if h["overruns"]:
        bad.append(f"{h['overruns']} samples lost")
    if abs(fs / h["nominal_hz"] - 1) > 0.1:
        bad.append(f"sample rate {fs:.0f} Hz, expected about {h['nominal_hz']}")
    if clipped:
        bad.append(f"{clipped} samples at full scale")
    if not 0.85 < m["gravity_g"] < 1.15:
        bad.append(f"mean acceleration {m['gravity_g']} g, expected about 1 g")
    if (std == 0).any():
        bad.append("an axis never changes")
    return m, bad


def record(a) -> int:
    work = Path(a.work).resolve()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", a.label):
        print("Use only letters, digits, _ and - in the label")
        return 2
    addr, _ = hil.elf_symbol(elf_path(work), "accel_cap")
    h = header(a.programmer, addr)
    if h["state"] in ERRORS and h["state"] == 0xE1:
        raise RuntimeError(ERRORS[0xE1])
    req = (h["served"] + 1) & 0xFFFFFFFF
    write_word(a.programmer, addr + 4 * FIELDS.index("request"), req)
    print("Recording 8 s (orange LED)...", flush=True)
    time.sleep(8.5)
    for _ in range(10):
        h = header(a.programmer, addr)
        if h["served"] == req:
            break
        time.sleep(1)
    if h["served"] != req or h["state"] != DONE:
        raise RuntimeError(ERRORS.get(h["state"], f"recording did not finish (state {h['state']})"))

    out = work / "data"
    out.mkdir(exist_ok=True)
    stem = f"{a.label}_{datetime.now():%Y%m%d_%H%M%S}"
    raw = out / f"{stem}.bin"
    size = h["n_samples"] * 6
    code, log = hil.run_cli(a.programmer, ["-c", "port=SWD", "mode=HOTPLUG", "-u", hex(addr + HEADER),
                                           str(size), str(raw)])
    if code != 0 or not raw.is_file() or raw.stat().st_size < size:
        raise RuntimeError("reading the recording failed: " + " | ".join(log.strip().splitlines()[-3:]))
    v = struct.unpack(f"<{size // 2}h", raw.read_bytes()[:size])
    rows = [v[i:i + 3] for i in range(0, len(v), 3)]
    raw.unlink()

    fs = (h["n_samples"] - 1) * h["core_hz"] / h["cycles"]
    m, bad = quality(rows, h, fs)
    k = h["ug_per_lsb"] / 1e6
    with (out / f"{stem}.csv").open("w", newline="") as f:
        f.write("x_g,y_g,z_g\n")
        f.writelines(f"{x * k:.5f},{y * k:.5f},{z * k:.5f}\n" for x, y, z in rows)
    meta = {"label": a.label, "note": a.note, "recorded": datetime.now().isoformat(timespec="seconds"),
            "sensor": SENSORS[h["who_am_i"]], "sample_rate_hz": round(fs, 2), "samples": h["n_samples"],
            "overruns": h["overruns"], "quality": "FAIL" if bad else "PASS", "problems": bad, **m}
    (out / f"{stem}.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"{a.label}: {meta['quality']}  {meta['samples']} samples at {fs:.1f} Hz, lost {h['overruns']}, "
          f"gravity {m['gravity_g']} g, vibration 5-500 Hz {m['vib_5_500hz_mg']} mg, strongest frequency there {m['peak_hz']} Hz")
    for p in bad:
        print("  problem: " + p)
    print(f"Saved {out / stem}.csv")
    return 1 if bad else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Record labelled accelerometer data from the Discovery board.")
    ap.add_argument("--programmer", default=os.environ.get("STM32_PROGRAMMER_CLI", hil.DEFAULT_PROGRAMMER))
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("setup")
    s.add_argument("--project", required=True)
    s.add_argument("--work", required=True)
    s.add_argument("--headless", default=os.environ.get("STM32CUBEIDE_HEADLESS", bc.DEFAULT_HEADLESS))
    r = sub.add_parser("record")
    r.add_argument("--work", required=True)
    r.add_argument("--label", required=True)
    r.add_argument("--note", default="")
    a = ap.parse_args(argv)
    try:
        return setup(a) if a.cmd == "setup" else record(a)
    except (RuntimeError, OSError, KeyError) as e:
        print(f"ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
