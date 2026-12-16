#!/usr/bin/env python3
"""
router_bench.py - compare request routers on benchmarks/router/cases.jsonl.

Routers
  keywords      keyword counting with the lists in router_instructions (floor baseline)
  llm           the router before 16 Dec 2026: last message + profile only
  llm_ctx       same prompt, but the previous turns are also passed
  llm_ctx_rule  previous turns + the follow-up rule = the production prompt (router.py)
  prod          llm_ctx_rule + the ambiguity gate (router_gate.py) = route_request today;
                computed from llm_ctx_rule's answers, no extra LLM calls
  encoder       BERT-like sentence encoder + logistic regression, 5-fold CV x 5 seeds
  encoder_ctx   the same, with the previous assistant turn prepended to the text

Scoring
  strict   the route equals `expected`
  lenient  the route is `expected` or one of `also_ok`
  "unknown" (confidence under the 0.4 chat / 0.6 other threshold) counts as "clarify".

Output: benchmarks/router/results/<timestamp>/ with predictions.csv, summary.json
and summary.md (also printed).

Example (Windows, Ollama running with the model in LOCAL_LLM):
  python scripts\\router_bench.py
  python scripts\\router_bench.py --routers llm,encoder --limit 20
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import os
import re
import statistics
import sys
import time
import concurrent.futures as cf
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

LABELS = ["firmware", "ai_analysis", "integration", "web_research", "chat", "clarify"]
ALL_ROUTERS = ["keywords", "llm", "llm_ctx", "llm_ctx_rule", "prod", "encoder", "encoder_ctx"]
DEFAULT_ENCODER = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"




# --------------------------------------------------------------------------- cases
def load_cases(path: Path, limit: int | None) -> list[dict]:
    cases = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]
    return cases[:limit] if limit else cases


def threshold_route(route: str, conf: float | None) -> str:
    """The rule in route_request: chat needs 0.4, the others 0.6, else 'unknown'."""
    if conf is None:
        return route
    return route if conf >= (0.4 if route == "chat" else 0.6) else "clarify"


# --------------------------------------------------------------------------- keywords
def keyword_router():
    kw = {
        "firmware": ["firmware", "cubemx", "stm32", "project", "board", ".ioc", "toolchain", "generation"],
        "ai_analysis": ["ai", "model", "network", "neural", "stedgeai", "analyze", "validate", "generate", ".h5"],
        "integration": ["integrate", "copy", "merge", "combine", "main.c", "include", "linking"],
        "web_research": ["search", "information", "help me", "which", "how", "best practice",
                         "documentation", "convert", "explain"],
        "chat": ["hello", "hi", "remember", "profile", "who are you", "what did i do", "memory"],
    }

    def route(case):
        text = case["message"].lower()
        words = set(re.findall(r"[a-z0-9_.]+", text))
        score = {r: sum((k in words) if " " not in k and not k.startswith(".") else (k in text)
                        for k in ks) for r, ks in kw.items()}
        # ties go to the more specific workflow
        order = ["integration", "ai_analysis", "web_research", "firmware", "chat"]
        best = max(order, key=lambda r: (score[r], -order.index(r)))
        return {"raw": best if score[best] else "chat", "conf": None, "reason": f"{score}"}
    return route


# --------------------------------------------------------------------------- LLM routers
def llm_router(mode: str, timeout_s: float):
    from src.assistant.router import RouteDecision, build_router_messages
    from src.assistant.utils import get_llm
    from src.assistant.configuration import Configuration

    cfg = Configuration()
    llm = get_llm(config=None, structured_schema=RouteDecision, temperature=cfg.llm_temperature)
    flags = {"llm": (False, False), "llm_ctx": (True, False), "llm_ctx_rule": (True, True)}[mode]
    pool = cf.ThreadPoolExecutor(max_workers=1)

    def route(case):
        msgs = build_router_messages(case["message"], case["profile"], case["history"],
                                     with_history=flags[0], with_rule=flags[1])
        fut = pool.submit(llm.invoke, msgs)
        try:
            result = fut.result(timeout=timeout_s)
            if isinstance(result, dict):
                result = RouteDecision(**result)
            return {"raw": result.route, "conf": float(result.confidence), "reason": result.reasoning}
        except cf.TimeoutError:
            return {"raw": "error", "conf": None, "reason": f"timeout {timeout_s}s"}
        except Exception as e:  # same recovery as route_request
            msg = str(e)
            if "Invalid json output:" in msg:
                try:
                    rec = RouteDecision(**ast.literal_eval(msg.split("Invalid json output:")[-1].strip()))
                    return {"raw": rec.route, "conf": float(rec.confidence), "reason": "recovered: " + rec.reasoning}
                except Exception:
                    pass
            return {"raw": "error", "conf": None, "reason": f"{type(e).__name__}: {msg[:200]}"}
    return route, cfg.local_llm


# --------------------------------------------------------------------------- gate
def gate_rows(base_rows: list[dict], cases: list[dict], model_name: str, tau: float | None):
    """Apply router_gate on top of another router's answers (as route_request does)."""
    from src.assistant.router_gate import AmbiguityGate, DEFAULT_TAU
    gate = AmbiguityGate(model_name, DEFAULT_TAU if tau is None else tau)
    gate._ensure()
    rows, probs = [], {}
    for r, c in zip(base_rows, cases):
        has_hist = bool(c["history"])
        t0 = time.perf_counter()
        p = gate.probabilities(c["message"])
        dt = time.perf_counter() - t0
        probs[c["id"]] = p
        clar = r["final"] != "error" and gate.decide(p, r["final"], has_hist)
        rows.append(r | {"final": "clarify" if clar else r["final"],
                         "reason": f"gate P(clarify)={p.get('clarify', 0):.2f}" + (" -> clarify" if clar else ""),
                         "latency_s": (r["latency_s"] or 0) + dt})
    return rows, probs, gate


def gate_sweep(base_rows, cases, probs, gate) -> list[dict]:
    out = []
    for tau in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
        caught = false_clar = 0
        lenient = 0
        for r, c in zip(base_rows, cases):
            clar = r["final"] != "error" and gate.decide(probs[c["id"]], r["final"], bool(c["history"]), tau)
            final = "clarify" if clar else r["final"]
            ok = final == c["expected"] or final in c["also_ok"]
            lenient += ok
            if c["expected"] == "clarify" and clar:
                caught += 1
            base_ok = r["final"] == c["expected"] or r["final"] in c["also_ok"]
            if clar and base_ok and "clarify" not in [c["expected"], *c["also_ok"]]:
                false_clar += 1
        n_amb = sum(c["expected"] == "clarify" for c in cases)
        out.append({"tau": tau, "ambiguous_caught": f"{caught}/{n_amb}", "correct_answers_lost": false_clar,
                    "lenient": lenient / len(cases)})
    return out


def near_duplicates(cases, gate, threshold=0.9) -> list[tuple]:
    from src.assistant.router_gate import EXEMPLARS
    ex = [(lab, t) for lab, items in EXEMPLARS.items() for t in items]
    E = gate.embed([t for _, t in ex])
    C = gate.embed([c["message"] for c in cases])
    sims = C @ E.T
    dups = []
    for i, c in enumerate(cases):
        j = int(sims[i].argmax())
        if sims[i, j] >= threshold:
            dups.append((c["id"], c["message"], ex[j][1], float(sims[i, j])))
    return dups


# --------------------------------------------------------------------------- encoder
def encoder_predictions(cases, with_ctx: bool, model_name: str, seeds=(0, 1, 2, 3, 4), folds=5):
    import numpy as np
    from sentence_transformers import SentenceTransformer
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold

    def text(c):
        if with_ctx and c["history"]:
            prev = next((t["content"] for t in reversed(c["history"]) if t["role"] == "assistant"), "")
            return f"{prev[:200]} [SEP] {c['message']}"
        return c["message"]

    model = SentenceTransformer(model_name)
    texts = [text(c) for c in cases]
    t0 = time.perf_counter()
    X = model.encode(texts, normalize_embeddings=True, batch_size=32)
    embed_s = (time.perf_counter() - t0) / len(texts)
    y = np.array([c["expected"] for c in cases])

    per_seed_acc, first = [], None
    for seed in seeds:
        pred = np.empty(len(cases), dtype=object)
        conf = np.zeros(len(cases))
        skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=seed)
        for tr, te in skf.split(X, y):
            clf = LogisticRegression(C=10.0, max_iter=5000, class_weight="balanced")
            clf.fit(X[tr], y[tr])
            p = clf.predict_proba(X[te])
            pred[te] = clf.classes_[p.argmax(1)]
            conf[te] = p.max(1)
        per_seed_acc.append(float((pred == y).mean()))
        if first is None:
            first = [{"raw": str(pred[i]), "conf": float(conf[i]), "reason": "cv seed 0"} for i in range(len(cases))]
    return first, embed_s, per_seed_acc


# --------------------------------------------------------------------------- metrics
def score(rows: list[dict]) -> dict:
    n = len(rows)
    strict = sum(r["final"] == r["expected"] for r in rows)
    lenient = sum(r["final"] == r["expected"] or r["final"] in r["also_ok"] for r in rows)
    f1s = []
    for lab in LABELS:
        tp = sum(r["final"] == lab and r["expected"] == lab for r in rows)
        fp = sum(r["final"] == lab and r["expected"] != lab for r in rows)
        fn = sum(r["final"] != lab and r["expected"] == lab for r in rows)
        if tp + fp + fn:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    lat = [r["latency_s"] for r in rows if r["latency_s"] is not None]
    lat_sorted = sorted(lat)
    return {
        "n": n,
        "strict": strict / n, "lenient": lenient / n,
        "macro_f1": sum(f1s) / len(f1s) if f1s else 0.0,
        "clarify_rate": sum(r["final"] == "clarify" for r in rows) / n,
        "errors": sum(r["raw"] == "error" for r in rows),
        "lat_mean_s": statistics.mean(lat) if lat else None,
        "lat_p95_s": lat_sorted[max(0, int(0.95 * len(lat_sorted)) - 1)] if lat_sorted else None,
    }


def calibration(rows: list[dict]) -> list[dict]:
    bins = [(0.0, 0.6), (0.6, 0.8), (0.8, 0.9), (0.9, 1.01)]
    out = []
    for lo, hi in bins:
        sel = [r for r in rows if r["conf"] is not None and lo <= r["conf"] < hi]
        if sel:
            acc = sum(r["raw"] == r["expected"] or r["raw"] in r["also_ok"] for r in sel) / len(sel)
            out.append({"bin": f"{lo:.1f}-{min(hi, 1.0):.1f}", "n": len(sel), "raw_lenient_acc": acc})
    return out


def pct(x):
    return "-" if x is None else f"{100 * x:.0f}%"


def secs(x):
    return "-" if x is None else (f"{x * 1000:.0f} ms" if x < 1 else f"{x:.2f} s")


def write_report(out_dir: Path, rows_by_router: dict, extra: dict, cases: list[dict]) -> str:
    cats = list(dict.fromkeys(c["cat"] for c in cases))
    lines = [f"# Router benchmark ({len(cases)} cases)", "",
             f"Run: {extra['started']} · LLM: {extra.get('llm_model', '-')} · encoder: {extra.get('encoder_model', '-')}", "",
             "## Overall", "",
             "| router | strict | lenient | macro-F1 | asks to clarify | errors | latency mean | p95 |",
             "|---|---|---|---|---|---|---|---|"]
    summary = {"meta": extra, "routers": {}}
    for name, rows in rows_by_router.items():
        s = score(rows)
        s["by_category"] = {c: score([r for r in rows if r["cat"] == c])["lenient"] for c in cats}
        s["calibration"] = calibration(rows)
        if name in extra.get("encoder_seed_acc", {}):
            accs = extra["encoder_seed_acc"][name]
            s["cv_strict_mean"], s["cv_strict_sd"] = statistics.mean(accs), statistics.pstdev(accs)
        summary["routers"][name] = s
        lines.append(f"| {name} | {pct(s['strict'])} | {pct(s['lenient'])} | {s['macro_f1']:.2f} | "
                     f"{pct(s['clarify_rate'])} | {s['errors']} | {secs(s['lat_mean_s'])} | {secs(s['lat_p95_s'])} |")

    lines += ["", "## Lenient accuracy by category", "",
              "| router | " + " | ".join(f"{c} ({sum(x['cat'] == c for x in cases)})" for c in cats) + " |",
              "|---|" + "---|" * len(cats)]
    for name, s in summary["routers"].items():
        lines.append(f"| {name} | " + " | ".join(pct(s["by_category"][c]) for c in cats) + " |")

    for name, s in summary["routers"].items():
        if "cv_strict_mean" in s:
            lines.append(f"\n{name}: strict accuracy over 5 CV seeds {100 * s['cv_strict_mean']:.1f}% "
                         f"± {100 * s['cv_strict_sd']:.1f}")

    g = extra.get("gate")
    if g:
        lines += ["", f"## Ambiguity gate (prod = llm_ctx_rule + gate, tau {g['tau']})", "",
                  "Applied only when there is no earlier conversation and the LLM picked a workflow.", "",
                  "| P(clarify) threshold | ambiguous caught | correct answers turned into clarify | lenient accuracy |",
                  "|---|---|---|---|"]
        for row in g["sweep"]:
            lines.append(f"| {row['tau']:.1f} | {row['ambiguous_caught']} | {row['correct_answers_lost']} | {pct(row['lenient'])} |")
        nd = g["near_duplicates"]
        lines += ["", f"Test cases within cosine 0.9 of a gate exemplar: {len(nd)}"]
        for cid, msg, ex, sim in nd:
            lines.append(f"- {cid} \"{msg}\" ~ \"{ex}\" ({sim:.2f})")

    llm_cal = {k: v["calibration"] for k, v in summary["routers"].items() if k.startswith("llm") and v["calibration"]}
    if llm_cal:
        lines += ["", "## Is the LLM's confidence meaningful? (raw route, before the threshold)", "",
                  "| router | confidence bin | n | lenient accuracy |", "|---|---|---|---|"]
        for k, bins in llm_cal.items():
            for b in bins:
                lines.append(f"| {k} | {b['bin']} | {b['n']} | {pct(b['raw_lenient_acc'])} |")

    for name, rows in rows_by_router.items():
        cm = Counter((r["expected"], r["final"]) for r in rows)
        cols = [l for l in LABELS + ["error"] if any(r["final"] == l for r in rows) or l in LABELS]
        lines += ["", f"## Confusion: {name} (rows = expected, columns = routed)", "",
                  "| expected \\ routed | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
        for e in LABELS:
            if any(r["expected"] == e for r in rows):
                lines.append(f"| {e} | " + " | ".join(str(cm.get((e, c), "")) for c in cols) + " |")

    lines += ["", "## Misses (lenient)", ""]
    for name, rows in rows_by_router.items():
        miss = [r for r in rows if not (r["final"] == r["expected"] or r["final"] in r["also_ok"])]
        lines.append(f"**{name}** ({len(miss)})")
        for r in miss:
            ctx = f" [after {r['history_key']}]" if r["history_key"] else ""
            conf = "" if r["conf"] is None else f" conf {r['conf']:.2f}"
            lines.append(f"- {r['id']}{ctx}: \"{r['message']}\" → {r['final']} (raw {r['raw']}{conf}), expected {r['expected']}")
        lines.append("")

    md = "\n".join(lines)
    (out_dir / "summary.md").write_text(md, encoding="utf-8")
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return md


# --------------------------------------------------------------------------- main
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Benchmark the request routers.")
    ap.add_argument("--cases", default=str(ROOT / "benchmarks" / "router" / "cases.jsonl"))
    ap.add_argument("--routers", default=",".join(ALL_ROUTERS))
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", default=str(ROOT / "benchmarks" / "router" / "results"))
    ap.add_argument("--encoder-model", default=DEFAULT_ENCODER)
    ap.add_argument("--timeout", type=float, default=90.0, help="per LLM call, seconds")
    ap.add_argument("--gate-tau", type=float, help="P(clarify) threshold for prod (default: router_gate.DEFAULT_TAU)")
    a = ap.parse_args(argv)

    try:
        from dotenv import load_dotenv
        load_dotenv(ROOT / ".env")
    except ImportError:
        pass

    cases = load_cases(Path(a.cases), a.limit)
    routers = [r.strip() for r in a.routers.split(",") if r.strip()]
    bad = [r for r in routers if r not in ALL_ROUTERS]
    if bad:
        ap.error(f"unknown routers {bad}; choose from {ALL_ROUTERS}")

    out_dir = Path(a.out) / datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir.mkdir(parents=True, exist_ok=True)
    extra = {"started": datetime.now().isoformat(timespec="seconds"), "cases": a.cases,
             "routers": routers, "encoder_seed_acc": {}}
    rows_by_router: dict[str, list[dict]] = {}

    def base_row(c):
        return {k: c[k] for k in ("id", "cat", "lang", "history_key", "message", "expected")} | {"also_ok": c["also_ok"]}

    for name in routers:
        print(f"\n=== {name}", flush=True)
        rows = []
        try:
            if name == "prod":
                if "llm_ctx_rule" not in rows_by_router:
                    raise RuntimeError("prod needs llm_ctx_rule earlier in --routers")
                rows, probs, gate = gate_rows(rows_by_router["llm_ctx_rule"], cases, a.encoder_model, a.gate_tau)
                extra["gate"] = {"tau": gate.tau, "model": gate.model_name,
                                 "sweep": gate_sweep(rows_by_router["llm_ctx_rule"], cases, probs, gate),
                                 "near_duplicates": near_duplicates(cases, gate)}
                extra["encoder_model"] = a.encoder_model
                for r in rows:
                    if r["final"] != next(x for x in rows_by_router["llm_ctx_rule"] if x["id"] == r["id"])["final"]:
                        print(f"  gate: {r['id']:13s} {r['message'][:40]!r} -> clarify ({r['reason']})", flush=True)
            elif name.startswith("encoder"):
                preds, embed_s, accs = encoder_predictions(cases, name == "encoder_ctx", a.encoder_model)
                extra["encoder_model"] = a.encoder_model
                extra["encoder_seed_acc"][name] = accs
                for c, p in zip(cases, preds):
                    rows.append(base_row(c) | p | {"final": p["raw"], "latency_s": embed_s})
            else:
                if name == "keywords":
                    fn = keyword_router()
                else:
                    fn, model = llm_router(name, a.timeout)
                    extra["llm_model"] = model
                    fn(cases[0])  # warm-up: loads the model, not timed
                for i, c in enumerate(cases, 1):
                    t0 = time.perf_counter()
                    p = fn(c)
                    dt = time.perf_counter() - t0
                    final = threshold_route(p["raw"], p["conf"]) if p["raw"] != "error" else "error"
                    row = base_row(c) | p | {"final": final, "latency_s": dt if name != "keywords" else None}
                    rows.append(row)
                    ok = final == c["expected"] or final in c["also_ok"]
                    if name != "keywords":
                        conf_s = "" if p["conf"] is None else f"{p['conf']:.2f}"
                        mark = "ok " if ok else "MISS"
                        print(f"[{i:3d}/{len(cases)}] {mark} {c['id']:13s} {final:12s} "
                              f"({p['raw']} {conf_s}) {dt:5.1f}s  {c['message'][:50]}", flush=True)
        except Exception as e:
            print(f"!! {name} could not run: {type(e).__name__}: {e}", flush=True)
            extra.setdefault("skipped", {})[name] = f"{type(e).__name__}: {e}"
            continue
        rows_by_router[name] = rows

    with (out_dir / "predictions.csv").open("w", newline="", encoding="utf-8") as f:
        cols = ["router", "id", "cat", "lang", "history_key", "message", "expected", "also_ok",
                "raw", "conf", "final", "latency_s", "reason"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for name, rows in rows_by_router.items():
            for r in rows:
                w.writerow({k: (";".join(r[k]) if k == "also_ok" else r.get(k)) for k in cols if k != "router"} | {"router": name})

    md = write_report(out_dir, rows_by_router, extra, cases)
    print("\n" + md)
    print(f"\nResults: {out_dir}")
    return 0 if rows_by_router else 1


if __name__ == "__main__":
    sys.exit(main())
