#!/usr/bin/env python3
"""
fan_agent.py - run the monitoring agent (src/assistant/monitor_agent.py) on the fan.

  reference   learn the limits from recordings that are already labelled
  check       read the board and the ESP32 once, diagnose, ask if needed
  replay      run the diagnosis on labelled recordings, without hardware

Files in <work>/agent: reference.json, log.jsonl (every check) and
retrain_queue.csv (recordings whose state was confirmed by a person).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import record_accel as ra                                   # noqa: E402
import record_fan as rf                                     # noqa: E402
from src.assistant import monitor_agent as ma               # noqa: E402

def volts(text: str) -> float | None:
    """Empty means not measured. A typing error must not become evidence."""
    if not text.strip():
        return None
    v = float(text.replace(",", "."))
    if not 2.5 <= v <= 6:
        raise argparse.ArgumentTypeError(f"{v} V is not possible for this fan")
    return v


LABELS = {"fan_" + s: s for s in ma.STATES}


def labelled(work: Path, mountings: list[str], skip: list[str]) -> list[dict]:
    out = []
    for r in csv.DictReader(open(work / "fan_recordings.csv", encoding="utf-8")):
        if r["mounting"] not in mountings or r["session"] in skip or r["quality"] != "PASS" or not r["supply_v"]:
            continue
        meta = json.loads((work / "data" / r["file"]).with_suffix(".json").read_text(encoding="utf-8"))
        out.append({"state": LABELS[r["label"]], "pwm": int(r["pwm_percent"]), "rpm": float(r["rpm"]),
                    "rpm_spread": float(r["rpm_spread"]), "volts": float(r["supply_v"]),
                    "vib_mg": float(r["vib_1x_mg"]), "mean_g": meta["mean_g"], "file": r["file"],
                    "session": r["session"], "mounting": r["mounting"]})
    if not out:
        raise RuntimeError(f"no usable recordings for mounting {','.join(mountings)}")
    return out


def reference(a) -> int:
    rows = labelled(a.capture_work, a.mountings.split(","), a.skip_session)
    ref = {"mountings": a.mountings, "recordings": len(rows), **ma.build_reference(rows)}
    (a.work / "agent").mkdir(parents=True, exist_ok=True)
    (a.work / "agent" / "reference.json").write_text(json.dumps(ref, indent=2), encoding="utf-8")
    print(f"Reference from {len(rows)} recordings, mounting {a.mountings}")
    for p, v in ref["pwm"].items():
        print(f"  PWM {p:>3} %: blocked above {v['rpm_per_volt']:.0f} rpm per volt, unbalanced above {v['vib_mg']:.1f} mg")
    return 0


class QuietFan(rf.Fan):
    """Only listens: the agent never changes the speed of the fan."""
    def set(self, percent: int):
        pass


def read_once(a) -> dict:
    """What the network says, then 8 s of measurements."""
    import fan_monitor as fm
    fan = QuietFan(a.port or rf.find_port())
    try:
        if not fan.wait_alive():
            raise RuntimeError("no data from the ESP32")
        h = fm.Monitor(a.programmer, ra.elf_path(a.work)).header()
        data = a.work / "data"
        before = set(data.glob("*.json")) if data.is_dir() else set()
        t0 = time.monotonic()
        code = ra.record(argparse.Namespace(work=str(a.work), label="monitor", note="monitoring agent",
                                            programmer=a.programmer))
        rows = [(p, r) for t, p, r in list(fan.rows) if t0 <= t <= t0 + 9]
    finally:
        fan.close()
    new = sorted(set(data.glob("*.json")) - before)
    if code != 0 or len(new) != 1:
        raise RuntimeError("the recording did not pass its quality check")
    meta = json.loads(new[0].read_text(encoding="utf-8"))
    reading = {"time": datetime.now().isoformat(timespec="seconds"), "file": new[0].with_suffix(".csv").name,
               "model": ma.STATES[h["result"]], "confidence": round(max(h["mean"]), 3), "volts": a.volts,
               "mean_g": meta["mean_g"], "pwm": rows[-1][0] if rows else 0, "rpm": None, "rpm_spread": 0.0, "vib_mg": 0.0}
    if len(rows) >= 5:
        import statistics
        speeds = [r for _, r in rows]
        rpm = statistics.median(speeds)
        reading.update(rpm=rpm, rpm_spread=round((max(speeds) - min(speeds)) / rpm, 4) if rpm else 0.0)
        if rpm:
            reading["vib_mg"] = round(rf.rotation_amplitude(new[0].with_suffix(".csv"), meta["sample_rate_hz"], rpm / 60)[0], 2)
        if len({p for p, _ in rows}) > 1:
            reading["rpm_spread"] = 1.0                      # somebody changed the speed
    return reading


def make_act(folder: Path):
    def act(state: dict, answer: dict) -> dict:
        folder.mkdir(parents=True, exist_ok=True)
        rd, d, label = state["reading"], state["diagnosis"], answer.get("label")
        done = {"kind": d["kind"], "alert": d["action"] == "alert" or label in ma.STATES[1:], "queued": False}
        if label:
            q = folder / "retrain_queue.csv"
            row = {"file": rd.get("file", ""), "label": "fan_" + label, "model": rd["model"], "evidence": d["evidence"],
                   "pwm_percent": rd["pwm"], "rpm": rd["rpm"], "supply_v": rd.get("volts") or "",
                   "label_conflicts": ma.label_conflict(label, d)}
            exists = q.is_file()
            with q.open("a", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(row))
                if not exists:
                    w.writeheader()
                w.writerow(row)
            done["queued"] = True
        with (folder / "log.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps({**state, "action": done}) + "\n")
        return done
    return act


def ask_person(q: dict) -> str:
    print("\n" + q["question"])
    for i, c in enumerate(q["choices"], 1):
        print(f"  {i} = {c.replace('_', ' ')}")
    while True:
        try:
            s = input("Your answer: ").strip()
        except EOFError:
            return "skip"
        if s.isdigit() and 1 <= int(s) <= len(q["choices"]):
            return q["choices"][int(s) - 1]


def check(a, collect=None, ask=ask_person) -> dict:
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command
    folder = a.work / "agent"
    ref = json.loads((folder / "reference.json").read_text(encoding="utf-8"))
    graph = ma.build_graph(collect or (lambda: read_once(a)), ref, make_act(folder),
                           None if a.no_llm else ma.ollama, InMemorySaver())
    cfg = {"configurable": {"thread_id": "check"}}
    s = graph.invoke({}, cfg)
    r, d, e = s["reading"], s["diagnosis"], s["explanation"]
    print(f"\nNetwork:     {r['model'].replace('_', ' ')} ({100 * r['confidence']:.0f} %)")
    print(f"Evidence:    {d['evidence'].replace('_', ' ').replace('+', ' and ')}")
    print(f"Diagnosis:   {d['kind'].replace('_', ' ')}")
    print(f"Explanation ({'local LLM' if e['by'] == 'llm' else 'template'}): {e['text']}")
    if e.get("reason"):
        print(f"  ({e['reason']})")
    while s.get("__interrupt__"):
        s = graph.invoke(Command(resume=ask(s["__interrupt__"][0].value)), cfg)
    done = s["action"]
    if done["alert"]:
        print("ALERT: the fan needs attention")
    print("Saved for retraining" if done["queued"] else "Nothing added to the training data")
    return s


def replay(a) -> int:
    """How often the agent notices that the network is wrong."""
    import numpy as np
    import tensorflow as tf
    ref = json.loads((a.work / "agent" / "reference.json").read_text(encoding="utf-8"))
    if set(ref["mountings"].split(",")) & set(a.mountings.split(",")):
        print("WARNING: these mountings are also in the reference")
    it = tf.lite.Interpreter(str(a.model or a.work / "fan_cnn.tflite"))
    it.allocate_tensors()
    i, o = it.get_input_details()[0]["index"], it.get_output_details()[0]["index"]
    count, missed, false = Counter(), [], []
    for r in labelled(a.capture_work, a.mountings.split(","), a.skip_session):
        g = np.loadtxt(a.capture_work / "data" / r["file"], delimiter=",", skiprows=1) * 1000
        p = []
        for k in range(0, len(g) - 1023, 1024):
            w = g[k:k + 1024]
            it.set_tensor(i, ((w - w.mean(0)) / 50).astype("float32")[None])
            it.invoke()
            p.append(it.get_tensor(o)[0].copy())
        p = np.mean(p, 0)
        d = ma.diagnose({**r, "model": ma.STATES[int(p.argmax())], "confidence": float(p.max())}, ref)
        wrong, flagged = d["model"] != r["state"], d["kind"] != "confirmed"
        count[("wrong" if wrong else "right", d["kind"])] += 1
        name = f"{r['state']} PWM {r['pwm']} % (network: {d['model']}, evidence: {d['evidence']})"
        if wrong and not flagged:
            missed.append(name)
        if not wrong and d["kind"] == "model_wrong":
            false.append(name)
    n = sum(count.values())
    w = sum(v for (x, _), v in count.items() if x == "wrong")
    print(f"{n} recordings, the network is wrong in {w}, the agent noticed {w - len(missed)}")
    print(f"False accusations of the network: {len(false)}")
    for (x, k), v in sorted(count.items()):
        print(f"  network {x:5} -> {k.replace('_', ' '):15} {v}")
    for m in missed:
        print("  missed: " + m)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Monitoring agent for the fan.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("reference", "check", "replay"):
        p = sub.add_parser(name)
        p.add_argument("--work", required=True, type=Path)
        if name != "check":
            p.add_argument("--capture-work", required=True, type=Path)
            p.add_argument("--mountings", required=True)
            p.add_argument("--skip-session", action="append", default=[])
        if name == "replay":
            p.add_argument("--model", type=Path)
        if name == "check":
            p.add_argument("--volts", type=volts, default=None)
            p.add_argument("--port")
            p.add_argument("--no-llm", action="store_true")
            p.add_argument("--programmer", default=os.environ.get("STM32_PROGRAMMER_CLI", ra.hil.DEFAULT_PROGRAMMER))
    a = ap.parse_args(argv)
    try:
        r = {"reference": reference, "check": check, "replay": replay}[a.cmd](a)
        return r if isinstance(r, int) else 0
    except (RuntimeError, OSError, KeyError, ValueError) as e:
        print(f"ERROR: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
