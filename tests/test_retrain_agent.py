import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.assistant import retrain_agent as rt  # noqa: E402

pytestmark = pytest.mark.usefixtures("real_graph_libs")
OLD = {"accuracy": 0.80, "recall": {"normal": 0.9, "unbalanced": 0.7, "outlet_blocked": 0.8}}
BASE = {"accuracy": 0.82, "recall": {}}
NEW = {"accuracy": 0.90, "recall": {"normal": 0.9, "unbalanced": 0.9, "outlet_blocked": 0.9}}


def test_gate():
    assert rt.gate(OLD, NEW, BASE)["ok"]
    assert not rt.gate(OLD, {**NEW, "accuracy": 0.81}, BASE)["ok"]
    assert not rt.gate(OLD, {**NEW, "accuracy": float("nan")}, BASE)["ok"]
    worse = {**NEW, "recall": {**NEW["recall"], "normal": 0.6}}
    assert "normal falls" in rt.gate(OLD, worse, BASE)["reasons"][0]


def test_gate_needs_more_than_the_baseline():
    """Better than the active network is not enough."""
    r = rt.gate(OLD, NEW, {"accuracy": 0.89, "recall": {}})
    assert not r["ok"] and len(r["reasons"]) == 1 and "simple baseline reaches 89.0 %" in r["reasons"][0]
    assert rt.gate(OLD, NEW, {"accuracy": 0.88, "recall": {}})["ok"]
    assert not rt.gate(OLD, NEW, {"accuracy": float("nan"), "recall": {}})["ok"]


def run(answer=True, new=NEW, base=BASE, deploy=True, verify=True, restore=True):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command
    steps, saved = [], []

    def step(name, value):
        def f(s):
            steps.append(name)
            if isinstance(value, Exception):
                raise value
            return value if isinstance(value, dict) else {"ok": value}
        return f
    g = rt.build_graph(step("prepare", {"n": 1}), step("train", {"name": "v2"}), step("compare", {"active": OLD, "candidate": new, "baseline": base}),
                       step("deploy", deploy), step("verify", verify), step("restore", restore), saved.append, InMemorySaver())
    cfg = {"configurable": {"thread_id": "t"}}
    s = g.invoke({}, cfg)
    if s.get("__interrupt__"):
        assert "deploy" not in steps          # the board is not touched before the answer
        s = g.invoke(Command(resume=answer), cfg)
    assert len(saved) == 1 and saved[0]["status"] == s["status"]
    assert steps[:3] == ["prepare", "train", "compare"] and steps.count("train") == 1
    return s["status"], steps[3:]


@pytest.mark.parametrize("kwargs, status, steps", [
    ({}, "active", ["deploy", "verify"]),
    ({"new": OLD}, "rejected", []),
    ({"base": NEW}, "rejected", []),
    ({"answer": False}, "declined", []),
    ({"answer": "maybe"}, "declined", []),
    ({"deploy": False}, "restored", ["deploy", "restore"]),
    ({"deploy": RuntimeError("no board")}, "restored", ["deploy", "restore"]),
    ({"verify": False}, "restored", ["deploy", "verify", "restore"]),
    ({"verify": RuntimeError("no board"), "restore": False}, "restore_failed", ["deploy", "verify", "restore"]),
])
def test_paths(kwargs, status, steps):
    assert run(**kwargs) == (status, steps)
