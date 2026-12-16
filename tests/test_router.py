"""Tests for router.py (history + prompt) and router_gate.py (decision logic).
The gate tests use a fake encoder, so no model download is needed."""

import sys
import types
import unittest
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def _stub_langchain_core():
    try:
        import langchain_core.messages  # noqa: F401
        return
    except ImportError:
        pass
    lc = types.ModuleType("langchain_core")
    msgs = types.ModuleType("langchain_core.messages")

    class _Msg:
        def __init__(self, content):
            self.content = content
    msgs.SystemMessage = type("SystemMessage", (_Msg,), {})
    msgs.HumanMessage = type("HumanMessage", (_Msg,), {})
    lc.messages = msgs
    sys.modules["langchain_core"] = lc
    sys.modules["langchain_core.messages"] = msgs


_stub_langchain_core()

from src.assistant import router  # noqa: E402
from src.assistant.router_gate import AmbiguityGate, EXEMPLARS  # noqa: E402


class Msg:
    def __init__(self, role, content):
        self.role, self.content = role, content


class TestHistory(unittest.TestCase):
    def test_turns_before_last_user(self):
        msgs = [Msg("system", "be nice"), Msg("user", "integrate it"), Msg("assistant", "done, PASS"),
                Msg("user", "why?")]
        h = router.history_before_last_user(msgs)
        self.assertEqual([t["role"] for t in h], ["user", "assistant"])
        self.assertEqual(h[-1]["content"], "done, PASS")

    def test_single_message_has_no_history(self):
        self.assertEqual(router.history_before_last_user([{"role": "user", "content": "hi"}]), [])

    def test_empty_and_odd_entries(self):
        self.assertEqual(router.history_before_last_user(None), [])
        msgs = [{"role": "assistant", "content": ""}, {"role": "tool", "content": "x"},
                {"role": "user", "content": "a"}, {"role": "user", "content": "b"}]
        self.assertEqual(router.history_before_last_user(msgs), [{"role": "user", "content": "a"}])

    def test_format_truncates(self):
        txt = router.format_history([{"role": "assistant", "content": "x" * 1000}], max_chars=10)
        self.assertEqual(txt, "Assistant: " + "x" * 10 + "...")
        many = [{"role": "user", "content": str(i)} for i in range(10)]
        self.assertEqual(router.format_history(many, max_turns=2), "User: 8\nUser: 9")


class TestPrompt(unittest.TestCase):
    H = [{"role": "user", "content": "build it"}, {"role": "assistant", "content": "Build check failed"}]

    def test_production_prompt_has_rule_and_history(self):
        sys_m, hum = router.build_router_messages("why?", {"board_name": "F407"}, self.H)
        self.assertIn("CONVERSATION CONTEXT", sys_m.content)
        self.assertTrue(hum.content.startswith("CONVERSATION SO FAR:\nUser: build it\nAssistant: Build check failed"))
        self.assertIn("Request: why?", hum.content)
        self.assertIn("USER PROFILE", hum.content)

    def test_old_prompt_is_reproducible(self):
        sys_m, hum = router.build_router_messages("why?", None, self.H, with_history=False, with_rule=False)
        self.assertEqual(sys_m.content, router.router_instructions)
        self.assertEqual(hum.content, "Request: why?")

    def test_no_history_block_when_empty(self):
        _, hum = router.build_router_messages("hi", None, [])
        self.assertEqual(hum.content, "Request: hi")


class TestClarifyChoice(unittest.TestCase):
    def test_numbers_and_forms(self):
        for txt, want in [("1", "firmware"), ("2.", "ai_analysis"), (" 3 ", "integration"), ("option 4", "web_research"),
                          ("Opzione 5", "chat"), ("#2", "ai_analysis"), ("3)", "integration")]:
            self.assertEqual(router.parse_clarify_choice(txt), want, txt)

    def test_words(self):
        for txt, want in [("Integration", "integration"), ("firmware", "firmware"), ("cancel", "chat"),
                          ("ricerca", "web_research"), ("AI", "ai_analysis")]:
            self.assertEqual(router.parse_clarify_choice(txt), want, txt)

    def test_free_text_is_not_a_choice(self):
        for txt in ["", "6", "integrate sine.tflite into F407_Clean_Sine", "I meant the firmware for the F407", "12"]:
            self.assertIsNone(router.parse_clarify_choice(txt), txt)


class FakeEncoder:
    """Bag-of-words hashing: enough to separate one-word requests from full ones."""
    def encode(self, texts, normalize_embeddings=True):
        import numpy as np
        out = []
        for t in texts:
            v = np.zeros(512)
            words = t.lower().replace("?", " ").split()
            for w in words:
                v[zlib.crc32(w.encode()) % 512] += 1
            v[511] = 3.0 / max(1, len(words))          # short requests look alike
            out.append(v / (np.linalg.norm(v) or 1))
        return np.array(out)


class TestGate(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import sklearn  # noqa: F401
        except ImportError:
            raise unittest.SkipTest("scikit-learn not installed")
        cls.gate = AmbiguityGate(encoder=FakeEncoder(), tau=0.5)

    def test_rules_skip_chat_history_and_unknown(self):
        p = {"clarify": 0.99}
        self.assertFalse(self.gate.decide(p, "chat", False))
        self.assertFalse(self.gate.decide(p, "unknown", False))
        self.assertFalse(self.gate.decide(p, "integration", True))
        self.assertTrue(self.gate.decide(p, "integration", False))
        self.assertFalse(self.gate.decide({"clarify": 0.49}, "integration", False))
        self.assertTrue(self.gate.decide({"clarify": 0.3}, "integration", False, tau=0.3))

    def test_check_skips_without_encoding(self):
        self.assertEqual(self.gate.check("ok", "chat", False), {"clarify": False, "skipped": True})

    def test_vague_vs_specific(self):
        vague = self.gate.check("proceed", "integration", False)
        clear = self.gate.check("Integrate network.c into the firmware at C:\\stm\\Blinky", "integration", False)
        self.assertGreater(vague["p_clarify"], clear["p_clarify"])
        self.assertTrue(vague["clarify"])
        self.assertFalse(clear["clarify"])

    def test_exemplars_cover_all_labels(self):
        self.assertEqual(set(EXEMPLARS), {"firmware", "ai_analysis", "integration", "web_research", "chat", "clarify"})
        self.assertTrue(all(len(v) >= 12 for v in EXEMPLARS.values()))


class TestGateModule(unittest.TestCase):
    def test_disabled_by_env(self):
        import os
        from src.assistant import router_gate
        old = os.environ.get("ROUTER_GATE")
        os.environ["ROUTER_GATE"] = "0"
        try:
            self.assertIsNone(router_gate.check("do it", "integration", False))
        finally:
            if old is None:
                os.environ.pop("ROUTER_GATE")
            else:
                os.environ["ROUTER_GATE"] = old


if __name__ == "__main__":
    unittest.main()
