"""
router_gate.py - a small encoder that stops vague requests from starting a workflow.

The router LLM reports confidence >= 0.9 on almost every request, including
"do it" (-> integration, 0.95), so the 0.4/0.6 threshold in route_request
almost never asks the user to clarify. This gate gives a second opinion:

  a multilingual MiniLM sentence encoder (BERT-like, ~7 ms per message on CPU)
  + logistic regression trained on the EXEMPLARS below
  (one class per route plus "clarify" for underspecified requests).

route_request applies it only when
  - the LLM picked a workflow (not "chat": "ok", "thanks" going to chat is harmless), and
  - there is no earlier conversation (with history, "fix it" can be meaningful).
It turns the route into "unknown" (-> clarify node) when P(clarify) >= tau.

The exemplars are separate from benchmarks/router/cases.jsonl; the benchmark
reports test cases that are near-copies of an exemplar.

Env:
  ROUTER_GATE=0                 turn the gate off
  ROUTER_GATE_MODEL             sentence-transformers model (default below)
  ROUTER_GATE_TAU               P(clarify) threshold (default 0.5)
If sentence-transformers or scikit-learn is missing, the gate turns itself off.
"""

from __future__ import annotations

import logging
import os
import threading

logger = logging.getLogger(__name__)

DEFAULT_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_TAU = 0.5

EXEMPLARS: dict[str, list[str]] = {
    "firmware": [
        "Generate a CubeMX project for the STM32F303 Nucleo",
        "Create an STM32 project with TIM2 PWM on PA5",
        "New firmware for the B-L475E-IOT01A board",
        "Set up the clock tree and UART for an STM32G0 project",
        "Make a CubeIDE project for the STM32WB55 with BLE enabled",
        "Build me a starter project for the H7 Nucleo with Ethernet",
        "Configure GPIO PC13 as input in a new STM32F411 project",
        "Generate the .ioc and code for a Black Pill F411",
        "Crea un nuovo progetto per la Nucleo-G474",
        "Firmware project for STM32U5 with low-power mode",
        "I need a fresh STM32CubeIDE project for the L053",
        "Produce a CubeMX configuration with SPI1 and DMA for the F429",
    ],
    "ai_analysis": [
        "Analyze this Keras model for an STM32F746: D:\\nets\\cnn.h5",
        "Check if my LSTM fits on an STM32L4 with 128 KB RAM",
        "Run validation of the TFLite model on the target",
        "Find a lightweight image classifier for a Cortex-M7",
        "Compute MACC and memory for model.onnx on stm32h7",
        "Analyze my int8 tflite for the G4 and report the footprint",
        "Pick a pretrained audio classification network suitable for an MCU",
        "Generate the network C files from human_activity.tflite",
        "Download MobileNet v1 0.25 and estimate its footprint on the F7",
        "Analizza la rete neurale per la scheda F746",
        "Compress my model with stedgeai and report the flash usage",
        "Search for a tiny face detection model and analyze it for STM32H747",
    ],
    "integration": [
        "Add the AI library to my CubeIDE project so it compiles",
        "Put the generated model C files into E:\\work\\Proj\\Core and call ai_run",
        "Link the NetworkRuntime library and add the include folder to my project",
        "Insert the inference call inside while(1) of main.c",
        "Integrate network.c into the firmware at C:\\stm\\Blinky",
        "Merge the X-CUBE-AI files with my existing STM32 project",
        "Make my project use the generated network and run it on the board",
        "Connect the model code to the firmware and flash it",
        "Integra la rete generata nel firmware della Nucleo",
        "Copy the AI output folder into the project and update the build settings",
        "Use the generated model in my project D:\\proj\\Sensor",
        "Embed the sine network into the existing firmware project",
    ],
    "web_research": [
        "What is the difference between float32 and int8 inference on Cortex-M?",
        "How do I enable the FPU on an STM32F4?",
        "Explain how DMA double buffering works",
        "Which microcontroller is better for TinyML, STM32H7 or ESP32-S3?",
        "Find a guide about CMSIS-DSP FFT on STM32",
        "Why does stedgeai report an unsupported operator?",
        "How much RAM does a typical keyword spotting model need?",
        "Look up the datasheet of the STM32L476",
        "What are the steps to deploy a model with TFLite Micro?",
        "Come funziona la quantizzazione post-training?",
        "Tips for debugging a HardFault on Cortex-M4",
        "Is ONNX supported by ST Edge AI?",
    ],
    "chat": [
        "hey there", "thank you so much", "bye", "who made you?", "how are you today?",
        "cool", "great job", "what's my name?", "what were we working on yesterday?",
        "do you know which MCU I prefer?", "buongiorno", "that's all, thanks", "nice!", "yes",
    ],
    "clarify": [
        "go", "start", "execute", "the project", "proceed", "that file", "make it work",
        "build", "flash", "the code", "deploy", "same as before", "fai tu", "the network",
        "configure it", "this one",
    ],
}


class AmbiguityGate:
    def __init__(self, model_name: str = DEFAULT_MODEL, tau: float = DEFAULT_TAU, encoder=None):
        self.model_name, self.tau = model_name, tau
        self._encoder = encoder           # tests can inject a fake encoder
        self._clf = None
        self._lock = threading.Lock()

    def _ensure(self):
        if self._clf is not None:
            return
        with self._lock:
            if self._clf is not None:
                return
            import numpy as np
            from sklearn.linear_model import LogisticRegression
            if self._encoder is None:
                from sentence_transformers import SentenceTransformer
                self._encoder = SentenceTransformer(self.model_name)
            texts, labels = [], []
            for label, items in EXEMPLARS.items():
                texts += items
                labels += [label] * len(items)
            X = self.embed(texts)
            clf = LogisticRegression(C=10.0, max_iter=5000, class_weight="balanced")
            clf.fit(X, np.array(labels))
            self._clf = clf

    def embed(self, texts: list[str]):
        return self._encoder.encode(texts, normalize_embeddings=True)

    def probabilities(self, message: str) -> dict[str, float]:
        self._ensure()
        p = self._clf.predict_proba(self.embed([message]))[0]
        return {str(c): float(v) for c, v in zip(self._clf.classes_, p)}

    def decide(self, probs: dict[str, float], llm_route: str, has_history: bool,
               tau: float | None = None) -> bool:
        """True = ask the user to clarify instead of starting llm_route."""
        tau = self.tau if tau is None else tau
        if has_history or llm_route in ("chat", "unknown", "clarify"):
            return False
        return probs.get("clarify", 0.0) >= tau

    def check(self, message: str, llm_route: str, has_history: bool) -> dict:
        if has_history or llm_route in ("chat", "unknown", "clarify"):
            return {"clarify": False, "skipped": True}
        probs = self.probabilities(message)
        return {"clarify": self.decide(probs, llm_route, has_history), "p_clarify": probs.get("clarify", 0.0),
                "top": max(probs, key=probs.get), "probs": probs}


_gate: AmbiguityGate | None = None
_disabled_reason: str | None = None


def get_gate() -> AmbiguityGate | None:
    """The process-wide gate, or None when it is turned off or cannot load."""
    global _gate, _disabled_reason
    if os.environ.get("ROUTER_GATE", "1") == "0":
        return None
    if _gate is None and _disabled_reason is None:
        try:
            g = AmbiguityGate(os.environ.get("ROUTER_GATE_MODEL", DEFAULT_MODEL),
                              float(os.environ.get("ROUTER_GATE_TAU", DEFAULT_TAU)))
            g._ensure()
            _gate = g
            logger.info(f"Router gate ready ({g.model_name}, tau={g.tau})")
        except Exception as e:  # missing package, no model download, ...
            _disabled_reason = f"{type(e).__name__}: {e}"
            logger.warning(f"Router gate disabled: {_disabled_reason}")
    return _gate


def check(message: str, llm_route: str, has_history: bool) -> dict | None:
    """None when the gate is off; otherwise the check() result. Never raises."""
    g = get_gate()
    if g is None:
        return None
    try:
        return g.check(message, llm_route, has_history)
    except Exception as e:
        logger.warning(f"Router gate failed on this message: {e}")
        return None
