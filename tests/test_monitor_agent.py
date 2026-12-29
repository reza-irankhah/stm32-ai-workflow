import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.assistant import monitor_agent as ma  # noqa: E402

pytestmark = pytest.mark.usefixtures("real_graph_libs")
REF = {"pwm": {"20": {"rpm_per_volt": 360, "vib_mg": 18}, "100": {"rpm_per_volt": 1110, "vib_mg": 30}},
       "volts": [3.8, 3.9], "tilts": [[0.0, 1.0]]}
OK = {"model": "normal", "confidence": 0.9, "pwm": 100, "rpm": 3600, "rpm_spread": 0.001, "volts": 3.85,
      "vib_mg": 9.0, "mean_g": [0.0, 0.0175, 1.0]}


def d(**k):
    return ma.diagnose({**OK, **k}, REF)


@pytest.mark.parametrize("change, kind, evidence, action", [
    ({}, "confirmed", "normal", "none"),
    ({"model": "outlet_blocked", "rpm": 5100}, "confirmed", "outlet_blocked", "alert"),
    ({"model": "outlet_blocked"}, "model_wrong", "normal", "ask"),
    ({"rpm": 5100}, "model_wrong", "outlet_blocked", "ask"),
    ({"vib_mg": 60}, "model_wrong", "unbalanced", "ask"),
    ({"model": "unbalanced", "rpm": 5100, "vib_mg": 60}, "partly_confirmed", "outlet_blocked+unbalanced", "alert"),
    ({"model": "outlet_blocked", "rpm": 5268, "vib_mg": 150}, "partly_confirmed", "outlet_blocked+unbalanced", "alert"),
    ({"model": "normal", "rpm": 5268, "vib_mg": 150}, "model_wrong", "outlet_blocked+unbalanced", "ask"),
    ({"rpm": 3.85 * 1110}, "unclear", "unclear", "ask"),
    ({"vib_mg": 30}, "unclear", "unclear", "ask"),
    ({"rpm": None}, "no_speed_data", "unclear", "check_sensor"),
    ({"rpm": 0}, "fan_stopped", "unclear", "alert"),
    ({"rpm_spread": 0.2}, "unstable", "unclear", "repeat"),
    ({"pwm": 10}, "no_reference", "unclear", "ask"),
    ({"volts": None}, "confirmed", "normal", "none"),
    ({"volts": None, "rpm": 4100}, "unclear", "unclear", "ask"),
])
def test_diagnosis(change, kind, evidence, action):
    r = d(**change)
    assert (r["kind"], r["evidence"], r["action"]) == (kind, evidence, action)
    assert ma.template(r)


def test_causes():
    assert d(model="outlet_blocked")["possible_causes"] == ["model_weak_here"]
    assert d(model="outlet_blocked", mean_g=[0.1, 0.0175, 1.0])["possible_causes"] == ["mounting_changed"]
    assert d(model="outlet_blocked", volts=3.4)["possible_causes"] == ["new_operating_point"]


def test_limits_between_steps():
    assert ma.limits_at(REF, 60)["rpm_per_volt"] == 735
    assert ma.limits_at(REF, 101) is None


def test_reference_refuses_overlap():
    r = {"pwm": 50, "volts": 4.0, "mean_g": [0, 0, 1]}
    with pytest.raises(ValueError):
        ma.build_reference([{**r, "state": "normal", "rpm": 3000, "vib_mg": 5}, {**r, "state": "unbalanced", "rpm": 3000, "vib_mg": 40},
                            {**r, "state": "outlet_blocked", "rpm": 2900, "vib_mg": 5}])


LEAK = ("Hmm, the user wants me to explain a cooling fan diagnosis to an operator in at most three short sentences. "
        "I need to be precise here.\n\nFor")          # real answer of qwen3:4b, 29 Dec


def test_llm_guard():
    x = d(model="outlet_blocked")
    say = lambda *answers: ma.explain(x, lambda p, a=list(answers): a.pop(0))
    assert say("The fan is fine at 3600 rpm.")["by"] == "llm"
    assert say("The fan runs at 3,600 rpm.")["by"] == "llm"
    for bad in ("The fan runs at 9999 rpm.", LEAK, "", "The fan is", "The fan is fine. " * 40):
        r = say(bad, bad)
        assert r["by"] == "template" and len(r["rejected"]) == 2 and r["text"] == ma.template(x)
    second = say("It runs at 3.600 rpm.", "It runs at 3600 rpm.")
    assert second["by"] == "llm" and second["rejected"][0]["text"] == "It runs at 3.600 rpm."

    def down(p):
        raise OSError("no server")
    assert ma.explain(x, down)["by"] == "template"


def test_llm_must_not_turn_a_comparison_around():
    """Real answer of qwen3:4b on 29 Dec: 963 rpm per volt does not reach the limit of 1109."""
    x = ma.diagnose({**OK, "rpm": 3648, "volts": 3.79, "vib_mg": 9.9},
                    {**REF, "pwm": {"100": {"rpm_per_volt": 1109, "vib_mg": 30.6}}})
    facts = ma.template(x)
    assert "963 rpm per volt is below the limit" in facts
    bad = ("The fan operates at 3648 rpm with a PWM of 100% and 3.79 V, showing 963 rpm per volt. Vibration at 9.9 mg is below "
           "the limit of 30.6 mg for an unbalanced rotor, and the speed meets the blocked outlet limit of 1109{}.")
    assert "wrong units" in ma.text_problem(bad.format(" rpm"), facts)
    assert "none is" in ma.text_problem(bad.format(" rpm per volt"), facts)
    assert ma.text_problem("At 963 rpm per volt the speed is below the limit of 1109 rpm per volt, so the outlet is open.", facts) is None


def test_ollama_request(monkeypatch):
    import threading
    from http.server import BaseHTTPRequestHandler, HTTPServer
    seen = []

    class H(BaseHTTPRequestHandler):
        def do_POST(self):
            seen.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            out = json.dumps({"message": {"content": json.dumps({"explanation": "All good."})}}).encode()
            self.send_response(200)
            self.end_headers()
            self.wfile.write(out)

        def log_message(self, *a):
            pass
    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_BASE_URL", f"http://127.0.0.1:{srv.server_port}/")
    assert ma.explain(d(), ma.ollama)["text"] == "All good."
    assert seen[0]["format"]["required"] == ["explanation"] and seen[0]["think"] is False
    srv.shutdown()


def run(reading, answers):
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command
    asked, acted = [], []

    def act(state, answer):
        acted.append(answer)
        return {"ok": True}
    calls = []
    g = ma.build_graph(lambda: calls.append(1) or {**OK, **reading}, REF, act, None, InMemorySaver())
    cfg = {"configurable": {"thread_id": "t"}}
    s = g.invoke({}, cfg)
    answers = list(answers)
    while s.get("__interrupt__"):
        assert not acted                      # nothing happens before the answer
        asked.append(s["__interrupt__"][0].value)
        json.dumps(asked[-1])
        s = g.invoke(Command(resume=answers.pop(0)), cfg)
    assert len(calls) == 1 and len(acted) == 1
    return asked, acted[0]


def test_graph():
    assert run({}, []) == ([], {})
    asked, answer = run({"model": "outlet_blocked"}, ["normal"])
    assert len(asked) == 1 and answer == {"label": "normal", "asked_twice": False}
    assert run({"model": "outlet_blocked"}, ["skip"])[1]["label"] is None


def test_wrong_label_is_asked_again():
    """28 Dec: the outlet was closed and the operator thought that it was open."""
    asked, answer = run({"model": "normal", "rpm": 5100}, ["normal", "outlet_blocked"])
    assert len(asked) == 2 and "You said normal" in asked[1]["question"]
    assert answer == {"label": "outlet_blocked", "asked_twice": True}
