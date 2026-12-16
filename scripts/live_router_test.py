#!/usr/bin/env python3
"""
live_router_test.py - check routing, clarify and chat-with-history through /stream.

Starts its own server on --port (default 8001, so the one on 8000 keeps running),
runs the scenarios below with fresh session ids, prints each stream and a verdict,
then stops the server. Needs Redis and Ollama running, like the normal server.

  python scripts\\live_router_test.py
  python scripts\\live_router_test.py --no-server --port 8000   # test an already running server
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stream(port: int, session: str, messages: list[dict], timeout: float = 240) -> list[dict]:
    # One user per session: the server keeps a profile per user (e.g. last_workflow),
    # and the router reads it, so a shared user would make the scenarios depend on each other.
    body = json.dumps({"messages": messages, "context": {}, "user_id": f"router-test-{session}",
                       "session_id": session}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/stream", data=body,
                                 headers={"Content-Type": "application/json"})
    events = []
    with urllib.request.urlopen(req, timeout=timeout) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                ev = {"type": "raw", "content": line}
            events.append(ev)
            c = str(ev.get("content", ev.get("event", "")))
            print(f"    {ev.get('type', '?'):8s} {c[:160].replace(chr(10), ' | ')}", flush=True)
    return events


def text(events) -> str:
    return "\n".join(str(e.get("content", "")) for e in events if e.get("type") in ("markdown", "progress"))


def status(events) -> str:
    s = [e.get("event") for e in events if e.get("type") == "status"]
    return s[-1] if s else "none"


def routed(events) -> list[str]:
    out = []
    for e in events:
        c = str(e.get("content", ""))
        if "analyzed your request: **" in c:
            out.append(c.split("**")[1].strip().replace(" ", "_"))
    return out


def wait_ready(port: int, proc, seconds: int = 120) -> bool:
    t0 = time.time()
    while time.time() - t0 < seconds:
        if proc is not None and proc.poll() is not None:
            return False
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/docs", timeout=3)
            return True
        except Exception:
            time.sleep(2)
    return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--no-server", action="store_true", help="use a server that is already running")
    a = ap.parse_args(argv)

    proc = None
    if not a.no_server:
        env = dict(os.environ)
        try:
            from dotenv import dotenv_values
            env.update({k: v for k, v in dotenv_values(ROOT / ".env").items() if v is not None and k not in os.environ})
        except ImportError:
            pass
        env["PYTHONUTF8"] = "1"
        log = open(ROOT / "benchmarks" / "router" / "live_server_log.txt", "w", encoding="utf-8")
        proc = subprocess.Popen([sys.executable, "-m", "uvicorn", "src.api.server:app", "--host", "127.0.0.1",
                                 "--port", str(a.port)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        print(f"Starting test server on port {a.port} (log: benchmarks/router/live_server_log.txt)...", flush=True)
    if not wait_ready(a.port, proc):
        print("Server did not start; see benchmarks/router/live_server_log.txt")
        if proc:
            proc.terminate()
        return 2

    run = time.strftime("%H%M%S")
    results = []

    def check(name, ok, detail=""):
        results.append((name, ok, detail))
        print(f"  => {'PASS' if ok else 'FAIL'}: {name} {detail}\n", flush=True)

    try:
        U = lambda c: {"role": "user", "content": c}
        A = lambda c: {"role": "assistant", "content": c}

        # 1. vague request -> waits for the user, does not start firmware
        for reply, want in [("5", "chat"), ("1", "firmware"), ("what can you do?", "chat")]:
            sid = f"clarify-{reply[:6].replace(' ', '_')}-{run}"
            print(f"\n## '{'do it'}' then '{reply}'  (session {sid})")
            ev1 = stream(a.port, sid, [U("do it")])
            r1 = routed(ev1)
            check(f"'do it' pauses at clarify [{reply}]",
                  status(ev1) == "waiting" and r1[:1] == ["unknown"] and "firmware" not in r1,
                  f"routes={r1} status={status(ev1)}")
            ev2 = stream(a.port, sid, [U("do it"), A(text(ev1)[-500:]), U(reply)])
            r2 = routed(ev2)
            if want == "firmware":
                ok = r2[:1] == ["firmware"] and status(ev2) == "waiting"   # firmware then asks for the config
            else:
                ok = r2[:1] == ["chat"] and status(ev2) == "completed"
            check(f"reply '{reply}' -> {want}", ok, f"routes={r2} status={status(ev2)}")

        # 2. follow-up with history -> chat, and the answer uses the history
        sid = f"history-{run}"
        print(f"\n## follow-up with history  (session {sid})")
        hist = [U("Integrate E:\\LandGraph_Lab\\russo_sine_demo\\generated into F407_Clean_Sine"),
                A("AI code integrated. Build check: PASS after 1 repair (added ../Middlewares/ST/AI/Inc to the "
                  "include paths, linked NetworkRuntime1020_CM4_GCC.a). Board test: RUNNING.")]
        ev = stream(a.port, sid, hist + [U("why did it need a repair?")])
        answer = text(ev).lower()
        check("follow-up routed to chat", routed(ev)[:1] == ["chat"], f"routes={routed(ev)}")
        check("chat answer uses the history",
              any(k in answer for k in ("include", "header", "librar", "networkruntime", "link")),
              "(looks for include/header/library/link in the answer)")

        # 3. a clear request still routes directly (gate must not block it)
        sid = f"clear-{run}"
        print(f"\n## clear request  (session {sid})")
        ev = stream(a.port, sid, [U("How do I convert a PyTorch model to TFLite?")])
        check("clear request not sent to clarify", routed(ev)[:1] == ["web_research"], f"routes={routed(ev)}")
    finally:
        if proc:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    passed = sum(ok for _, ok, _ in results)
    print(f"\n===== {passed}/{len(results)} checks passed")
    for name, ok, detail in results:
        print(f"  {'PASS' if ok else 'FAIL'}  {name}  {detail}")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
