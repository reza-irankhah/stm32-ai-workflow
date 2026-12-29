"""
retrain_agent.py - retraining loop of the monitoring agent (first version).

prepare -> train -> compare -> approve (person) -> deploy -> verify on the board
                       |             |                          |
                    rejected      declined            failed -> restore the old version

The comparison and the decision rule are plain code. On recordings that were not used
for training, the candidate must be better than the active network and better than a
simple baseline that sees the same input. The board must then give the same numbers
as the PC. Otherwise the old version stays, or comes back.
"""
from __future__ import annotations

from typing import Callable, TypedDict

MIN_GAIN = 0.02        # window accuracy on the test recordings, over the active network and the baseline
MAX_DROP = 0.05        # allowed loss for a single state


class RetrainState(TypedDict, total=False):
    data: dict
    candidate: dict
    comparison: dict
    gate: dict
    approved: bool
    deploy: dict
    verify: dict
    restore: dict
    status: str


def baseline_problem(network: dict, baseline: dict) -> str | None:
    over = network["accuracy"] - baseline["accuracy"]
    if over >= MIN_GAIN - 1e-9:           # False for NaN
        return None
    return (f"accuracy is {100 * network['accuracy']:.1f} %, the simple baseline reaches {100 * baseline['accuracy']:.1f} %, "
            f"at least {100 * MIN_GAIN:+.0f} points needed")


def gate(active: dict, candidate: dict, baseline: dict) -> dict:
    """Each one: {"accuracy": x, "recall": {state: x}} on the same recordings."""
    gain = candidate["accuracy"] - active["accuracy"]
    reasons = []
    if not gain >= MIN_GAIN - 1e-9:       # also refuses NaN
        reasons.append(f"accuracy changes by {100 * gain:+.1f} points, at least {100 * MIN_GAIN:+.0f} needed")
    for s, old in active["recall"].items():
        new = candidate["recall"].get(s, 0.0)
        if not new >= old - MAX_DROP - 1e-9:
            reasons.append(f"{s.replace('_', ' ')} falls from {100 * old:.0f} % to {100 * new:.0f} %")
    problem = baseline_problem(candidate, baseline)
    if problem:
        reasons.append(problem)
    return {"ok": not reasons, "gain": round(gain, 4),
            "over_baseline": round(candidate["accuracy"] - baseline["accuracy"], 4), "reasons": reasons}


def _safe(step: Callable[[dict], dict]) -> Callable[[dict], dict]:
    def run(s: dict) -> dict:
        try:
            return step(s)
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {e}"}
    return run


def build_graph(prepare, train, compare, deploy, verify, restore, record, checkpointer=None, gate_rule=None):
    """Every step gets the state. deploy, verify and restore return {"ok": bool, ...}.
    gate_rule replaces gate() only in the fault test of fan_retrain.py."""
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    def approve(s: RetrainState) -> dict:
        return {"approved": interrupt({"question": "Put the new network on the board?", "gate": s["gate"],
                                       "comparison": s["comparison"], "data": s["data"]}) is True}

    def finish(s: RetrainState) -> dict:
        if not s["gate"]["ok"]:
            status = "rejected"
        elif not s.get("approved"):
            status = "declined"
        elif s.get("restore"):
            status = "restored" if s["restore"]["ok"] else "restore_failed"
        else:
            status = "active"
        record({**s, "status": status})
        return {"status": status}

    g = StateGraph(RetrainState)
    g.add_node("prepare", lambda s: {"data": prepare(s)})
    g.add_node("train", lambda s: {"candidate": train(s)})
    g.add_node("compare", lambda s: {"comparison": compare(s)})
    g.add_node("check_gate", lambda s: {"gate": (gate_rule or gate)(*(s["comparison"][k] for k in ("active", "candidate", "baseline")))})
    g.add_node("approve", approve)
    g.add_node("deploy_model", lambda s: {"deploy": _safe(deploy)(s)})
    g.add_node("verify_board", lambda s: {"verify": _safe(verify)(s)})
    g.add_node("restore_old", lambda s: {"restore": _safe(restore)(s)})
    g.add_node("finish", finish)
    for a, b in ((START, "prepare"), ("prepare", "train"), ("train", "compare"), ("compare", "check_gate"),
                 ("restore_old", "finish"), ("finish", END)):
        g.add_edge(a, b)
    g.add_conditional_edges("check_gate", lambda s: "approve" if s["gate"]["ok"] else "finish", ["approve", "finish"])
    g.add_conditional_edges("approve", lambda s: "deploy_model" if s["approved"] else "finish", ["deploy_model", "finish"])
    g.add_conditional_edges("deploy_model", lambda s: "verify_board" if s["deploy"]["ok"] else "restore_old",
                            ["verify_board", "restore_old"])
    g.add_conditional_edges("verify_board", lambda s: "finish" if s["verify"]["ok"] else "restore_old",
                            ["finish", "restore_old"])
    return g.compile(checkpointer=checkpointer)
