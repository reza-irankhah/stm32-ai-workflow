#!/usr/bin/env python3
"""
e2e_integration.py - run the integration subgraph (the real wiring from
graph.py: collect -> scan -> copy -> modify_main_c -> verify -> build_check
<-> repair_integration -> hil_check -> finalize) on a fresh copy of a clean
STM32CubeIDE project. The router, Redis and the server are not involved, and
because both paths are written in the message no LLM call is needed.

Each run gets its own folder, <runs-dir>/<YYYYmmdd_HHMMSS>/:
  <project>/         the copy that gets integrated (the clean original is untouched)
  .metadata/         the CubeIDE workspace used by the headless build
  e2e_summary.json   every node with its time, repairs, build and board results

Example (Windows, STM32CubeIDE closed, board connected over ST-LINK):
  set STM32_HIL=1
  python scripts\\e2e_integration.py ^
      --project E:\\LandGraph_Lab\\clean_f407_ws\\F407_Clean_Sine ^
      --ai-code E:\\LandGraph_Lab\\russo_sine_demo\\generated
Exit code: 0 when the integration succeeded (build PASS, and board PASS if enabled).
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _get(state, key, default=None):
    if isinstance(state, dict):
        return state.get(key, default)
    return getattr(state, key, default)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="End-to-end run of the integration subgraph.")
    ap.add_argument("--project", required=True, help="clean CubeIDE project (or a folder above it)")
    ap.add_argument("--ai-code", required=True, help="folder with the generated network*.c/h")
    ap.add_argument("--runs-dir", help="where run folders go (default: <project parent>/runs)")
    ap.add_argument("--target", default="stm32f407")
    ap.add_argument("--no-hil", action="store_true", help="skip the board test")
    ap.add_argument("--expect", choices=["sine"], help="compare board outputs with a known function")
    a = ap.parse_args(argv)

    from langgraph.graph import END, START, StateGraph
    from src.assistant.graph import inject_integration_nodes
    from src.assistant.state import MasterState

    src = Path(a.project).resolve()
    runs = Path(a.runs_dir).resolve() if a.runs_dir else src.parent / "runs"
    run_dir = runs / datetime.now().strftime("%Y%m%d_%H%M%S")
    dst = run_dir / src.name
    shutil.copytree(src, dst, ignore=shutil.ignore_patterns(
        "Debug", "Release", ".metadata", "build_check_report.json", "*_build.log", "runs"))
    ai_code = Path(a.ai_code).resolve()
    message = f"Integrate the AI code {ai_code} into the STM32 project at {dst} for target {a.target}."

    builder = StateGraph(MasterState)
    inject_integration_nodes(builder)
    builder.add_edge(START, "collect_integration_info")
    builder.add_edge("finalize_integration", END)
    graph = builder.compile()

    state = MasterState(message=message, cubeide_workspace=str(run_dir),
                        hil_enabled=not a.no_hil, hil_expect=a.expect)
    print(f"Run folder: {run_dir}\nMessage:    {message}\n", flush=True)

    t0 = time.time()
    timeline, final, error = [], None, None
    try:
        for mode, data in graph.stream(state, stream_mode=["updates", "values"]):
            if mode == "updates":
                for node in data:
                    t = round(time.time() - t0, 1)
                    timeline.append({"node": node, "t_s": t})
                    print(f"[{t:7.1f} s] {node}", flush=True)
                    if node == "__interrupt__":
                        error = "interrupted: the graph asked the user for input (paths not recognised?)"
            else:
                final = data
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        traceback.print_exc()

    seconds = round(time.time() - t0, 1)
    summary = {
        "run_dir": str(run_dir), "project": str(dst), "ai_code": str(ai_code), "seconds": seconds,
        "timeline": timeline, "error": error,
        "integration_success": _get(final, "integration_success"),
        "build_check_status": _get(final, "build_check_status"),
        "repair_attempts": _get(final, "repair_attempts"),
        "repair_log": _get(final, "repair_log"),
        "hil_status": _get(final, "hil_status"),
        "hil_report": _get(final, "hil_report"),
        "build_check_report": _get(final, "build_check_report"),
        "response": _get(final, "response"),
    }
    (run_dir / "e2e_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    print(f"\n===== {seconds} s, integration_success={summary['integration_success']}, "
          f"build={summary['build_check_status']}, repairs={summary['repair_attempts']}, "
          f"board={summary['hil_status']}")
    if error:
        print(f"ERROR: {error}")
    if summary["response"]:
        print("\n" + summary["response"])
    print(f"\nSummary: {run_dir / 'e2e_summary.json'}")
    ok = bool(summary["integration_success"]) and summary["build_check_status"] == "PASS" and (
        a.no_hil or summary["hil_status"] == "PASS")
    return 0 if ok and not error else 1


if __name__ == "__main__":
    sys.exit(main())
