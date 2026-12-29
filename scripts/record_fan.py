#!/usr/bin/env python3
"""
record_fan.py - record the fan at several speeds without touching anything.

For each speed it sets the PWM on the ESP32 (esp32_fan.ino), waits until the
speed is stable, records 8 s with the accelerometer of the Discovery
(record_accel.py) and stores the measured speed with the recording.

The order of the speeds is shuffled in every round, so a slow change (for
example a battery that gets weaker) is not mistaken for an effect of the speed.

  python scripts\\record_fan.py --work E:\\...\\accel_capture --label fan_normal
Needs pyserial. Close the Arduino Serial Monitor first.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import record_accel as ra  # noqa: E402


def parse_line(line: str) -> tuple[int, float] | None:
    """(pwm, rpm) of a good line, else None. Two lines can arrive glued together
    when bytes are lost, so rpm is checked against tach_hz (2 pulses per turn)."""
    p = line.strip().split(",")
    try:
        pwm, hz, rpm = int(p[1]), float(p[2]), float(p[3])
    except (ValueError, IndexError):
        return None
    good = len(p) == 4 and p[0].isdigit() and 0 <= pwm <= 100 and 0 <= rpm <= 15000 and abs(rpm - 30 * hz) <= 3
    return (pwm, rpm) if good else None


class Fan:
    """The ESP32 sketch sends time_ms,pwm_percent,tach_hz,rpm once per second."""

    def __init__(self, port: str):
        import serial
        self.ser = serial.Serial()
        self.ser.port, self.ser.baudrate, self.ser.timeout = port, 115200, 0.5
        self.ser.dtr = self.ser.rts = False      # do not reset the ESP32
        self.ser.open()
        self.rows: list[tuple[float, int, float]] = []   # (pc time, pwm, rpm)
        self.bad: list[str] = []                         # damaged lines
        self.running = True
        self.thread = threading.Thread(target=self._read, daemon=True)
        self.thread.start()

    def _read(self):
        while self.running:
            try:
                line = self.ser.readline().decode("ascii", "replace").strip()
            except Exception:
                return
            v = parse_line(line)
            if v:
                self.rows.append((time.monotonic(), *v))
            elif line and not line.startswith(("#", "time_ms")):
                self.bad.append(line)

    def wait_alive(self, seconds: float = 10) -> bool:
        t0 = time.monotonic()
        while time.monotonic() - t0 < seconds:
            if self.rows:
                return True
            time.sleep(0.1)
        return False

    def set(self, percent: int):
        self.ser.write(f"{percent}\n".encode())

    def between(self, t0: float, t1: float) -> list[float]:
        return [rpm for t, _, rpm in list(self.rows) if t0 <= t <= t1]

    def wait_stable(self, percent: int, timeout: float = 30) -> float | None:
        """Mean speed once 4 readings in a row stay within 1 %, else None."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < timeout:
            last = [(p, r) for t, p, r in list(self.rows) if t > t0 + 1][-4:]
            if len(last) == 4 and all(p == percent for p, _ in last):
                rpm = [r for _, r in last]
                mean = sum(rpm) / 4
                if mean > 0 and max(rpm) - min(rpm) <= 0.01 * mean:
                    return mean
            time.sleep(0.2)
        return None

    def close(self):
        try:
            self.set(100)
            time.sleep(0.2)
        except Exception:
            pass
        self.running = False
        self.thread.join(2)
        self.ser.close()


def find_port() -> str:
    from serial.tools import list_ports
    ports = [p.device for p in list_ports.comports() if p.vid == 0x10C4]   # CP210x on the ESP32 board
    if len(ports) != 1:
        raise RuntimeError(f"ESP32 port not found automatically ({ports or 'none'}): use --port COM4")
    return ports[0]


def rotation_amplitude(csv_path: Path, fs: float, hz: float) -> tuple[float, float]:
    """Strongest vibration within 2 Hz of the speed the fan reports: (mg, Hz)."""
    import numpy as np
    g = np.loadtxt(csv_path, delimiter=",", skiprows=1) * 1000
    w = np.hanning(len(g))[:, None]
    amp = 2 * np.abs(np.fft.rfft((g - g.mean(0)) * w, axis=0)) / w.sum()
    total = np.sqrt((amp ** 2).sum(1))
    f = np.fft.rfftfreq(len(g), 1 / fs)
    near = np.abs(f - hz) <= 2
    i = int(total[near].argmax())
    return float(total[near][i]), float(f[near][i])


def one_recording(a, fan: Fan, percent: int, session: str) -> dict | None:
    fan.set(percent)
    rpm = fan.wait_stable(percent)
    if rpm is None:
        print(f"  PWM {percent} %: the speed did not become stable (stopped, or not wired), skipped")
        return None
    data = Path(a.work) / "data"
    before = set(data.glob("*.json")) if data.is_dir() else set()
    t0 = time.monotonic()
    code = ra.record(argparse.Namespace(work=a.work, label=a.label, note=a.note, programmer=a.programmer))
    speeds = fan.between(t0, t0 + 9)
    new = sorted(set(data.glob("*.json")) - before)
    if code == 2 or len(new) != 1:
        raise RuntimeError("the recording was not saved")
    if len(speeds) < 5:
        raise RuntimeError(f"only {len(speeds)} good speed readings from the ESP32 in 9 s")
    path = new[0]
    meta = json.loads(path.read_text(encoding="utf-8"))
    mean = statistics.median(speeds)
    spread = (max(speeds) - min(speeds)) / mean if mean else 1.0
    if mean:
        mg, hz = rotation_amplitude(path.with_suffix(".csv"), meta["sample_rate_hz"], mean / 60)
    else:
        mg, hz = 0.0, 0.0
    if spread > 0.03:
        meta["problems"].append(f"speed changed by {spread:.1%} during the recording")
        meta["quality"] = "FAIL"
    meta["fan"] = {"pwm_percent": percent, "rpm": round(mean), "rpm_spread": round(spread, 4),
                   "vib_1x_mg": round(mg, 2), "vib_1x_hz": round(hz, 2), "supply_v": a.volts,
                   "mounting": a.mounting, "session": session}
    path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"  PWM {percent} %: {mean:.0f} rpm, {mg:.1f} mg at {hz:.1f} Hz")
    return {"session": session, "file": path.with_suffix(".csv").name, "label": a.label,
            "quality": meta["quality"], **{k: v for k, v in meta["fan"].items() if k != "session"},
            "vib_5_500hz_mg": meta["vib_5_500hz_mg"]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Record the fan at several speeds.")
    ap.add_argument("--work", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--speeds", default="100,80,60,40,20")
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--mounting", default="1", help="change it when the board is fixed again")
    ap.add_argument("--volts", default="", help="fan supply voltage from the multimeter")
    ap.add_argument("--note", default="")
    ap.add_argument("--port")
    ap.add_argument("--programmer", default=os.environ.get("STM32_PROGRAMMER_CLI", ra.hil.DEFAULT_PROGRAMMER))
    a = ap.parse_args(argv)
    speeds = [int(s) for s in a.speeds.split(",")]
    session = f"{datetime.now():%Y%m%d_%H%M%S}"
    fan, rows, skipped = None, [], 0
    try:
        fan = Fan(a.port or find_port())
        if not fan.wait_alive():
            raise RuntimeError("no data from the ESP32: is esp32_fan.ino uploaded?")
        for r in range(a.rounds):
            order = random.sample(speeds, len(speeds))
            print(f"\nRound {r + 1}/{a.rounds}, speeds {order}", flush=True)
            for s in order:
                row = None
                for attempt in (1, 2):
                    try:
                        row = one_recording(a, fan, s, session)
                        break
                    except (RuntimeError, ValueError) as e:
                        print(f"  PWM {s} %: {e}" + (", trying again" if attempt == 1 else ", skipped"))
                if row:
                    rows.append(row)
                else:
                    skipped += 1
    except ImportError:
        print("ERROR: pyserial is missing: python -m pip install pyserial")
        return 2
    except KeyboardInterrupt:
        print("Stopped by the user")
    except Exception as e:
        hint = " (close the Arduino Serial Monitor)" if "denied" in str(e).lower() else ""
        print(f"ERROR: {type(e).__name__}: {e}{hint}")
    finally:
        if fan:
            fan.close()
    if rows:
        table = Path(a.work) / "fan_recordings.csv"
        exists = table.is_file()
        with table.open("a", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            if not exists:
                w.writeheader()
            w.writerows(rows)
        print(f"\n{'PWM':>4} {'rpm':>6} {'mg at rotation':>15}  quality")
        for x in sorted(rows, key=lambda x: -x["pwm_percent"]):
            print(f"{x['pwm_percent']:>4} {x['rpm']:>6} {x['vib_1x_mg']:>15}  {x['quality']}")
    if fan and fan.bad:
        print(f"\n{len(fan.bad)} damaged lines from the ESP32 were ignored, for example: {fan.bad[0]!r}")
    want = a.rounds * len(speeds)
    print(f"\n{len(rows)} of {want} recordings saved, {skipped} skipped")
    return 0 if len(rows) == want and all(x["quality"] == "PASS" for x in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
