#!/usr/bin/env python3
"""
fan_retrain.py - retrain the fan network and put it on the board (src/assistant/retrain_agent.py).

Training data: the labelled mountings in --train and the recordings that a person
confirmed in the monitoring agent (agent/retrain_queue.csv). The mountings in --test
are never used for training, only to compare the new network with the active one.

Every network is kept in <work>/versions/<name>; versions/registry.json says which
one is on the board and why the others are not.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent)]
import fan_agent as fa                                       # noqa: E402
import fan_monitor as fm                                     # noqa: E402
import train_fan_model as tm                                 # noqa: E402
from src.assistant import monitor_agent as ma                # noqa: E402
from src.assistant import retrain_agent as rt                # noqa: E402

MODEL_FILES = ("fan_cnn.keras", "fan_cnn.tflite", "fan_cnn.json")


# ---------------------------------------------------------------- versions

class Versions:
    def __init__(self, work: Path):
        self.work, self.dir = work, work / "versions"
        self.file = self.dir / "registry.json"
        if not self.file.is_file():                          # the network that is on the board now
            self.save("v1", work)
            self.write({"active": "v1", "versions": {"v1": {"status": "active", "note": "first network"}}})

    def read(self) -> dict:
        return json.loads(self.file.read_text(encoding="utf-8"))

    def write(self, reg: dict) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        self.file.write_text(json.dumps(reg, indent=2), encoding="utf-8")

    def new_name(self) -> str:
        used = [int(p.name[1:]) for p in self.dir.glob("v*") if p.name[1:].isdigit()]
        return f"v{max(used) + 1}"

    def save(self, name: str, src: Path) -> None:
        dst = self.dir / name
        dst.mkdir(parents=True, exist_ok=True)
        for f in MODEL_FILES:
            shutil.copy2(src / f, dst / f)
        shutil.copytree(src / "generated", dst / "generated", dirs_exist_ok=True)

    def use(self, name: str) -> None:
        """Copy a version to the place from which the firmware is built."""
        src = self.dir / name
        if not (src / "generated" / "network.c").is_file():
            raise RuntimeError(f"version {name} has no generated code")
        for f in MODEL_FILES:
            shutil.copy2(src / f, self.work / f)
        shutil.copytree(src / "generated", self.work / "generated", dirs_exist_ok=True)


# ---------------------------------------------------------------- steps

def recordings(work: Path, mountings: str, skip: list[str]):
    rows = [r for r in csv.DictReader(open(work / "fan_recordings.csv", encoding="utf-8"))
            if r["mounting"] in mountings.split(",") and r["session"] not in skip and r["quality"] == "PASS"
            and r["label"] in tm.CLASSES]
    return [(r, read_csv(work / "data" / r["file"])) for r in rows]


def read_csv(path: Path):
    import numpy as np
    return np.loadtxt(path, delimiter=",", skiprows=1) * 1000


def confirmed(work: Path) -> tuple[list, int]:
    """Recordings from the monitoring agent. A label that contradicts the measurements is not used."""
    q = work / "agent" / "retrain_queue.csv"
    if not q.is_file():
        return [], 0
    rows = {r["file"]: r for r in csv.DictReader(q.open(encoding="utf-8"))}       # the last answer counts
    good = [r for r in rows.values() if r["label_conflicts"] != "True" and r["label"] in tm.CLASSES
            and (work / "data" / r["file"]).is_file()]
    return [(r, read_csv(work / "data" / r["file"])) for r in good], len(rows) - len(good)


def score(model: Path, recs) -> dict:
    r = tm.evaluate(lambda x: tm.tflite_predict(model, x), recs)
    cm = r["confusion"]
    return {"accuracy": r["window_accuracy"], "recordings": r["recordings_correct"], "wrong": r["wrong_recordings"],
            "recall": {c[4:]: round(cm[i][i] / max(1, sum(cm[i])), 3) for i, c in enumerate(tm.CLASSES)}}


def find_stedgeai() -> Path:
    base = Path(os.environ.get("STEDGEAI_ROOT", r"C:\ST\STEdgeAI"))
    hits = sorted(base.glob("**/Utilities/windows/stedgeai.exe"))
    if not hits:
        raise RuntimeError(f"stedgeai.exe not found in {base} (set STEDGEAI_ROOT)")
    return hits[-1]


def generate(folder: Path) -> None:
    p = subprocess.run([str(find_stedgeai()), "generate", "-m", str(folder / "fan_cnn.tflite"), "--target", "stm32f4",
                        "--name", "network", "--output", str(folder / "generated"), "--workspace", str(folder / "st_ai_ws")],
                       capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=600)
    (folder / "generate_log.txt").write_text(p.stdout + p.stderr, encoding="utf-8")
    if p.returncode != 0 or not (folder / "generated" / "network.c").is_file():
        raise RuntimeError(f"ST Edge AI failed, see {folder / 'generate_log.txt'}")


def make_graph(a, checkpointer):
    ver = Versions(a.work)
    skip = a.skip_session
    if set(a.train.split(",")) & set(a.test.split(",")):
        raise RuntimeError("a mounting is in both --train and --test")
    train_recs, test_recs = [], []
    name, active = ver.new_name(), ver.read()["active"]

    def prepare(s):
        base, (extra, refused) = recordings(a.capture_work, a.train, skip), confirmed(a.work)
        train_recs.extend(base + extra)
        test_recs.extend(recordings(a.capture_work, a.test, skip))
        d = {"base": len(base), "confirmed_by_person": len(extra), "refused_labels": refused, "test": len(test_recs)}
        print(f"Training: {d['base']} labelled recordings and {d['confirmed_by_person']} confirmed in the agent "
              f"({refused} refused). Test: {d['test']}.", flush=True)
        if not base or not test_recs:
            raise RuntimeError("no recordings for training or test")
        return d

    def train(s):
        print(f"Training {name}, this takes a few minutes...", flush=True)
        m = tm.train(train_recs, a.seed, a.epochs)
        info = tm.export(m, ver.dir / name, {"trained_on_mountings": a.train, "confirmed_recordings": s["data"]["confirmed_by_person"],
                                             "tested_on_mountings": a.test, "seed": a.seed}, train_recs)
        return {"name": name, "parameters": info["parameters"]}

    def compare(s):
        out = {"active": score(ver.dir / active / "fan_cnn.tflite", test_recs),
               "candidate": score(ver.dir / name / "fan_cnn.tflite", test_recs), "active_name": active}
        ref = a.work / "agent" / "reference.json"
        if ref.is_file():                                    # what plain measurements reach without a network
            r = json.loads(ref.read_text(encoding="utf-8"))
            rows = fa.labelled(a.capture_work, a.test.split(","), skip)
            right = sum(ma.diagnose({**x, "model": "normal"}, r)["evidence"] == x["state"] for x in rows)
            out["measurements_only"] = f"{right} of {len(rows)}"
        print(f"\n{'':22}{active:>8}{name:>8}")
        print(f"{'accuracy':22}{100 * out['active']['accuracy']:7.0f}%{100 * out['candidate']['accuracy']:7.0f}%")
        for c, v in out["active"]["recall"].items():
            print(f"{'  ' + c.replace('_', ' '):22}{100 * v:7.0f}%{100 * out['candidate']['recall'][c]:7.0f}%")
        print(f"recordings right: {active} {out['active']['recordings']}, {name} {out['candidate']['recordings']}, "
              f"speed and vibration limits without a network {out.get('measurements_only', '-')}", flush=True)
        return out

    def build(version: str) -> dict:
        ver.use(version)
        code = fm.setup(argparse.Namespace(project=a.project, work=str(a.work), capture_work=str(a.capture_work),
                                           headless=a.headless, programmer=a.programmer))
        return {"ok": code == 0, "version": version}

    def deploy(s):
        print("\nGenerating C code...", flush=True)
        generate(ver.dir / name)
        return build(name)

    def check_board(s=None):
        return {"ok": fm.check(argparse.Namespace(work=str(a.work), programmer=a.programmer, tolerance=0.001)) == 0}

    def restore(s):
        print(f"\nProblem with {name}, {active} goes back on the board", flush=True)
        r = build(active)
        return {**check_board(), "version": active} if r["ok"] else r

    def record(s):
        reg = ver.read()
        entry = {k: s.get(k) for k in ("status", "data", "comparison", "gate", "deploy", "verify", "restore") if s.get(k)}
        reg["versions"][name] = {**entry, "time": datetime.now().isoformat(timespec="seconds"), "trained_on": a.train, "tested_on": a.test}
        if s["status"] == "active":
            reg["versions"][active]["status"] = "replaced"
            reg["active"] = name
        ver.write(reg)

    return rt.build_graph(prepare, train, compare, deploy, check_board, restore, record, checkpointer)


def ask_person(q: dict) -> bool:
    print("\n" + q["question"] + " The old one stays saved.")
    while True:
        try:
            s = input("y = yes, n = no: ").strip().lower()
        except EOFError:
            return False
        if s in ("y", "n"):
            return s == "y"


MESSAGES = {"active": "The new network is on the board and gives the same numbers as the PC.",
            "rejected": "The new network is not better, so the board keeps the old one:",
            "declined": "Not installed. The board keeps the old network.",
            "restored": "The new network failed on the board. The old one is back and checked.",
            "restore_failed": "WARNING: the new network failed and the old one could not be checked. Run fan_5_board.bat."}


def run(a, ask=ask_person) -> dict:
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command
    g = make_graph(a, InMemorySaver())
    cfg = {"configurable": {"thread_id": "retrain"}}
    s = g.invoke({}, cfg)
    while s.get("__interrupt__"):
        s = g.invoke(Command(resume=ask(s["__interrupt__"][0].value)), cfg)
    print("\n" + MESSAGES[s["status"]])
    for r in s["gate"]["reasons"]:
        print("  " + r)
    for step in ("deploy", "verify", "restore"):
        if (s.get(step) or {}).get("error"):
            print(f"  {step}: {s[step]['error']}")
    return s


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Retrain the fan network, compare it and put it on the board.")
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--capture-work", required=True, type=Path)
    ap.add_argument("--project", required=True, help="clean CubeMX project")
    ap.add_argument("--train", required=True, help="mounting numbers")
    ap.add_argument("--test", required=True, help="mounting numbers, never used for training")
    ap.add_argument("--skip-session", action="append", default=[])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--headless", default=os.environ.get("STM32CUBEIDE_HEADLESS", fm.bc.DEFAULT_HEADLESS))
    ap.add_argument("--programmer", default=os.environ.get("STM32_PROGRAMMER_CLI", fm.hil.DEFAULT_PROGRAMMER))
    a = ap.parse_args(argv)
    try:
        return 0 if run(a)["status"] in ("active", "rejected", "declined", "restored") else 1
    except (RuntimeError, OSError, KeyError, ValueError) as e:
        print(f"ERROR: {type(e).__name__}: {e}")
        return 2


if __name__ == "__main__":
    sys.exit(main())
