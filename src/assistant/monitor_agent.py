"""
monitor_agent.py - first version of the monitoring agent (fan demonstrator).

The network on the board can be wrong without knowing it. The agent compares its
answer with evidence that does not come from the network:
  - fan speed, PWM and supply voltage (ESP32): the fan turns faster when the air
    outlet is blocked
  - vibration at the measured rotation frequency: high when the rotor is unbalanced
    (the same accelerometer as the network, but a direct measurement)
  - tilt of the board: shows that the board was mounted again

collect -> diagnose -> explain -> approve (person) -> act

The diagnosis is plain code. The local LLM only writes the explanation, and its
text is dropped if it contains a number that is not in the evidence. Nothing is
added to the training data without the answer of a person.
"""
from __future__ import annotations

import json
import math
import os
import re
import urllib.request
from typing import Callable, TypedDict

STATES = ("normal", "unbalanced", "outlet_blocked")
VOLT_RANGE = (3.4, 4.2)        # used when nobody measured the voltage (lithium cell)
RATIO_MARGIN = 0.03            # uncertainty of rpm per volt
VIB_MARGIN = 0.15              # uncertainty of the vibration
TILT_LIMIT_DEG = 2.0           # more than the changes seen inside one mounting


class MonitorState(TypedDict, total=False):
    reading: dict
    diagnosis: dict
    explanation: dict
    answer: dict
    action: dict


# --------------------------------------------------------------------------
# Reference: what the fan did in the training recordings
# --------------------------------------------------------------------------

def tilt(mean_g) -> tuple[float, float]:
    x, y, z = mean_g
    return math.degrees(math.atan2(x, z)), math.degrees(math.atan2(y, z))


def build_reference(recordings: list[dict]) -> dict:
    """recordings: state, pwm, rpm, volts, vib_mg, mean_g."""
    ref = {"pwm": {}, "volts": [min(r["volts"] for r in recordings), max(r["volts"] for r in recordings)],
           "tilts": sorted({tuple(round(2 * t) / 2 for t in tilt(r["mean_g"])) for r in recordings})}
    for p in sorted({r["pwm"] for r in recordings}):
        rows = [r for r in recordings if r["pwm"] == p]
        ratio = lambda blocked: [r["rpm"] / r["volts"] for r in rows if (r["state"] == "outlet_blocked") == blocked]
        vib = lambda unbalanced: [r["vib_mg"] for r in rows if (r["state"] == "unbalanced") == unbalanced]
        for name, low, high in (("speed", max(ratio(False)), min(ratio(True))), ("vibration", max(vib(False)), min(vib(True)))):
            if low >= high:
                raise ValueError(f"PWM {p} %: the {name} of the states overlaps in the reference recordings")
        ref["pwm"][str(p)] = {"rpm_per_volt": round((max(ratio(False)) + min(ratio(True))) / 2, 1),
                              "vib_mg": round(math.sqrt(max(vib(False)) * min(vib(True))), 1)}
    return ref


def limits_at(ref: dict, pwm: float) -> dict | None:
    """Limits at this PWM, linear between the recorded steps. None outside them."""
    steps = sorted(int(p) for p in ref["pwm"])
    if not steps or not steps[0] <= pwm <= steps[-1]:
        return None
    hi = next(p for p in steps if p >= pwm)
    lo = max(p for p in steps if p <= pwm)
    k = 0 if hi == lo else (pwm - lo) / (hi - lo)
    a, b = ref["pwm"][str(lo)], ref["pwm"][str(hi)]
    return {n: a[n] + k * (b[n] - a[n]) for n in a}


# --------------------------------------------------------------------------
# Diagnosis: plain code
# --------------------------------------------------------------------------

def _side(low: float, high: float, limit: float) -> str:
    return "low" if high < limit else "high" if low > limit else "unclear"


def diagnose(reading: dict, ref: dict) -> dict:
    """reading: model, confidence, pwm, rpm, rpm_spread, volts (or None), vib_mg, mean_g."""
    model, pwm, rpm, volts = reading["model"], reading["pwm"], reading.get("rpm"), reading.get("volts")
    d = {"model": model, "evidence": "unclear", "facts": []}
    facts = d["facts"]

    def result(kind: str, action: str, **more) -> dict:
        return {**d, "kind": kind, "action": action, **more}

    if rpm is None:
        facts.append("no valid speed reading from the ESP32")
        return result("no_speed_data", "check_sensor")
    if rpm < 100 and pwm >= 20:
        facts.append(f"the fan does not turn at PWM {pwm} %")
        return result("fan_stopped", "alert")
    if reading.get("rpm_spread", 0) > 0.03:
        facts.append(f"the speed changed by {100 * reading['rpm_spread']:.0f} % during the recording")
        return result("unstable", "repeat")
    limit = limits_at(ref, pwm)
    if limit is None:
        facts.append(f"there are no reference recordings at PWM {pwm} %")
        return result("no_reference", "ask")

    v = (volts, volts) if volts else VOLT_RANGE
    speed = _side(rpm / v[1] * (1 - RATIO_MARGIN), rpm / v[0] * (1 + RATIO_MARGIN), limit["rpm_per_volt"])
    vib = _side(reading["vib_mg"] / (1 + VIB_MARGIN), reading["vib_mg"] * (1 + VIB_MARGIN), limit["vib_mg"])
    words = {"low": "below", "high": "above", "unclear": "too close to"}
    if volts:
        facts.append(f"speed {rpm:.0f} rpm at PWM {pwm} % and {volts:.2f} V: {rpm / volts:.0f} rpm per volt is "
                     f"{words[speed]} the limit for a blocked outlet, {limit['rpm_per_volt']:.0f} rpm per volt")
    else:
        facts.append(f"speed {rpm:.0f} rpm at PWM {pwm} %, supply voltage not measured: "
                     f"{words[speed]} the limit for a blocked outlet")
    facts.append(f"vibration at the rotation frequency {reading['vib_mg']:.1f} mg: {words[vib]} "
                 f"the limit for an unbalanced rotor, {limit['vib_mg']:.1f} mg")

    if speed == "high" and vib == "high":
        d["evidence"] = "outlet_blocked+unbalanced"
    elif vib == "high":
        d["evidence"] = "unbalanced"             # the vibration is clear, whatever the speed says
    elif speed == "high":
        d["evidence"] = "outlet_blocked" if vib == "low" else "unclear"
    elif speed == "low" and vib == "low":
        d["evidence"] = "normal"
    if d["evidence"] == "unclear":
        facts.append("the measurements are too close to a limit to decide")
        return result("unclear", "ask")

    faults = d["evidence"].split("+")
    if len(faults) > 1 and model in faults:      # the network can only name one state
        other = next(f for f in faults if f != model)
        facts.append(f"the network does not report the second fault: {other.replace('_', ' ')}")
        return result("partly_confirmed", "alert", missed=other)
    if model in faults:
        return result("confirmed", "none" if d["evidence"] == "normal" else "alert")

    t = tilt(reading["mean_g"])
    away = min(math.dist(t, r) for r in ref["tilts"])
    causes = []                                  # hints for the person, not a proof
    if away > TILT_LIMIT_DEG:
        facts.append(f"the board is tilted {away:.1f} degrees away from every reference mounting")
        causes.append("mounting_changed")
    if volts and not 0.95 * ref["volts"][0] <= volts <= 1.05 * ref["volts"][1]:
        facts.append(f"the voltage {volts:.2f} V is outside the reference recordings")
        causes.append("new_operating_point")
    return result("model_wrong", "ask", possible_causes=causes or ["model_weak_here"])


# --------------------------------------------------------------------------
# Explanation
# --------------------------------------------------------------------------

CAUSES = {"mounting_changed": "Possible cause: the board was mounted in a new way, so the network sees a different vibration.",
          "new_operating_point": "Possible cause: the fan works at a voltage that was not in the reference recordings.",
          "model_weak_here": "The tilt of the board and the voltage look familiar, so the network itself may be weak here."}


def template(d: dict) -> str:
    say = lambda s: s.replace("_", " ").replace("+", " and ")
    head = {"confirmed": f"The network says {say(d['model'])} and the other measurements agree.",
            "partly_confirmed": f"The network says {say(d['model'])}, which is right, but there are two faults: {say(d['evidence'])}.",
            "model_wrong": f"The network says {say(d['model'])}, but the other measurements say {say(d['evidence'])}.",
            "unclear": f"The network says {say(d['model'])}, but it cannot be confirmed.",
            "no_speed_data": "The answer of the network cannot be checked without the fan speed.",
            "fan_stopped": "The fan does not turn. This is not something the network knows.",
            "unstable": "The fan speed was not stable, so this reading is not used.",
            "no_reference": "The answer of the network cannot be checked at this speed."}[d["kind"]]
    return " ".join([head, *(CAUSES[c] for c in d.get("possible_causes", [])), "Evidence: " + "; ".join(d["facts"]) + "."])


def numbers(text: str) -> set[float]:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)          # 5,059 is 5059
    return {float(n) for n in re.findall(r"\d+(?:\.\d+)?", text)}


UNIT = re.compile(r"(\d+(?:\.\d+)?)\s*(rpm per volt|rpm/V|rpm|mg|V|degrees|%)(?![a-z])")
UP = re.compile(r"\b(above|exceed\w*|over|higher|greater|more than|reach\w*|meets?|met)\b", re.I)
DOWN = re.compile(r"\b(below|under|lower|less than|within)\b", re.I)


def units(text: str) -> set[tuple[float, str]]:
    text = re.sub(r"(?<=\d),(?=\d{3}\b)", "", text)
    return {(float(n), u.replace("rpm/V", "rpm per volt")) for n, u in UNIT.findall(text)}


def ollama(prompt: str) -> str:
    """The JSON schema keeps qwen3 from writing its thoughts into the answer."""
    base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434").rstrip("/")
    schema = {"type": "object", "properties": {"explanation": {"type": "string"}}, "required": ["explanation"]}
    body = {"model": os.environ.get("MONITOR_MODEL", "qwen3:4b"), "stream": False, "think": False, "format": schema,
            "options": {"temperature": 0, "num_predict": 400}, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(base + "/api/chat", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=90) as r:
        return json.loads(json.load(r)["message"]["content"])["explanation"]


def text_problem(text: str, facts: str) -> str | None:
    """Why this text must not be shown, or None."""
    if not text:
        return "the answer is empty"
    invented = sorted(numbers(text) - numbers(facts))
    if invented:
        return f"these numbers are not in the evidence: {invented}"
    wrong_units = sorted(units(text) - units(facts))
    if wrong_units:
        return f"wrong units: {[f'{n:g} {u}' for n, u in wrong_units]}"
    for pattern, word in ((UP, "above"), (DOWN, "below")):
        if pattern.search(text) and not pattern.search(facts):
            return f"it says that a value is {word} a limit, and none is"
    if re.search(r"\b(the user|I need|I must|I should|let me|hmm)\b", text, re.I):
        return "it contains thoughts instead of an explanation"
    if len(text) > 500:
        return "it is too long"
    if text[-1] not in ".!":
        return "the last sentence is not finished"
    return None


def explain(d: dict, llm: Callable[[str], str] | None) -> dict:
    facts = template(d)
    if llm is None:
        return {"text": facts, "by": "template"}
    prompt = ("Explain this diagnosis of a cooling fan to the operator in at most three short sentences. "
              "Use only the facts below and add no advice. Copy every number exactly as it is written: "
              "do not round, convert or compare numbers, and do not number the sentences. "
              'Answer as JSON: {"explanation": "..."}\n\n' + facts)
    rejected = []
    for _ in range(2):
        try:
            text = llm(prompt).strip()
        except Exception as e:
            return {"text": facts, "by": "template", "rejected": rejected, "reason": f"no usable answer from the LLM ({type(e).__name__})"}
        problem = text_problem(text, facts)
        if problem is None:
            return {"text": text, "by": "llm", "rejected": rejected}
        rejected.append({"text": text, "problem": problem})
        prompt += f"\n\nYour last answer was refused: {problem}. Answer again."
    return {"text": facts, "by": "template", "rejected": rejected, "reason": f"the text of the LLM was refused: {problem}"}


# --------------------------------------------------------------------------
# Graph
# --------------------------------------------------------------------------

def label_conflict(label: str, d: dict) -> bool:
    """True if a clear measurement contradicts the label that the person gave."""
    return d["evidence"] not in ("unclear",) and label not in d["evidence"].split("+")


def build_graph(collect: Callable[[], dict], ref: dict, act: Callable[[dict, dict], dict],
                llm: Callable[[str], str] | None = None, checkpointer=None):
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import interrupt

    def ask(s: MonitorState) -> dict:
        d = s["diagnosis"]
        q = {"question": "What is the real state of the fan?", "choices": [*STATES, "skip"],
             "text": s["explanation"]["text"], "diagnosis": d}
        label = interrupt(q)
        if label in STATES and label_conflict(label, d):
            # wrong labels are easy to make: ask once more, with the reason
            label = interrupt({**q, "question": f"You said {label.replace('_', ' ')}, but the measurements say "
                               f"{d['evidence'].replace('_', ' ').replace('+', ' and ')}. Please look again. "
                               "What is the real state?"})
            return {"answer": {"label": label if label in STATES else None, "asked_twice": True}}
        return {"answer": {"label": label if label in STATES else None, "asked_twice": False}}

    g = StateGraph(MonitorState)
    g.add_node("collect", lambda s: {"reading": collect()})
    g.add_node("diagnose", lambda s: {"diagnosis": diagnose(s["reading"], ref)})
    g.add_node("explain", lambda s: {"explanation": explain(s["diagnosis"], llm)})
    g.add_node("approve", ask)
    g.add_node("act", lambda s: {"action": act(dict(s), s.get("answer") or {})})
    g.add_edge(START, "collect")
    g.add_edge("collect", "diagnose")
    g.add_edge("diagnose", "explain")
    g.add_conditional_edges("explain", lambda s: "approve" if s["diagnosis"]["action"] == "ask" else "act",
                            ["approve", "act"])
    g.add_edge("approve", "act")
    g.add_edge("act", END)
    return g.compile(checkpointer=checkpointer)
