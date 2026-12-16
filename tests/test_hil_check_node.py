"""Tests for the hil_check node and the probe added by modify_main_c.
Run from the repo root: python -m unittest tests.test_hil_check_node -v
The board is simulated with a fake STM32_Programmer_CLI (POSIX only)."""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from tests.test_build_check_node import CUBEMX_MAIN, make_project  # also stubs langchain if missing
from tests.test_hil_runner import C_SRC, FAKE_CLI
from src.assistant.state import MasterState
from src.assistant import workflow3_integration as w3
from src.assistant.build_checker import check_loop
from src.assistant.hil_runner import PROBE_MAGIC

# Just enough of the X-CUBE-AI and HAL API to compile the generated main.c
STUB_H = """
#include <stdint.h>
#include <stddef.h>
typedef void* ai_handle; typedef uint8_t ai_u8; typedef float ai_float;
typedef struct { int type; int code; } ai_error;
typedef struct { void *data; } ai_buffer;
typedef struct { ai_buffer map_weights; ai_buffer map_activations; } ai_network_params;
#define AI_HANDLE_NULL ((ai_handle)0)
#define AI_HANDLE_PTR(p) ((ai_handle)(p))
#define AI_ERROR_NONE 0
#define AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(a, i, p) ((void)(a), (void)(i), (void)(p))
#define AI_NETWORK_DATA_ACTIVATIONS_SIZE 128
#define AI_NETWORK_IN_1_SIZE 1
#define AI_NETWORK_OUT_1_SIZE 1
#define AI_NETWORK_IN_NUM 1
#define AI_NETWORK_OUT_NUM 1
#define AI_NETWORK_DATA_CONFIG 0
int ai_network_data_params_get(ai_network_params *p);
ai_error ai_network_create(ai_handle *n, int cfg);
int ai_network_init(ai_handle n, ai_network_params *p);
ai_buffer *ai_network_inputs_get(ai_handle n, void *x);
ai_buffer *ai_network_outputs_get(ai_handle n, void *x);
int ai_network_run(ai_handle n, ai_buffer *in, ai_buffer *out);
void Error_Handler(void); void HAL_Init(void); void HAL_Delay(uint32_t ms);
"""


class ModifyMainCProbe(unittest.TestCase):
    def setUp(self):
        self.proj = make_project(Path(tempfile.mkdtemp()), "proj")
        st = w3.modify_main_c(MasterState(main_c_path=str(self.proj / "Core/Src/main.c")))
        self.assertTrue(st.main_modification_success)
        self.code = (self.proj / "Core/Src/main.c").read_text()

    def test_probe_and_activations_are_added(self):
        self.assertIn("volatile ai_probe_t ai_probe;", self.code)
        self.assertIn(f"ai_probe.magic = 0x{PROBE_MAGIC:08X}u;", self.code)
        self.assertIn("ai_probe.step++;", self.code)
        self.assertIn("AI_BUFFER_ARRAY_ITEM_SET_ADDRESS(&params.map_activations, 0, activations);", self.code)
        self.assertNotIn("params.activations =", self.code)
        self.assertEqual(check_loop(self.proj).status, "ok")

    @unittest.skipIf(not shutil.which("gcc"), "needs gcc")
    def test_generated_main_c_compiles(self):
        inc = self.proj / "Core/Inc"
        (inc / "main.h").write_text(STUB_H)
        (inc / "network.h").write_text("")
        (inc / "network_data.h").write_text("")
        r = subprocess.run(["gcc", "-fsyntax-only", "-Wall", "-Werror=implicit-function-declaration",
                            "-I", str(inc), str(self.proj / "Core/Src/main.c")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)


@unittest.skipIf(os.name == "nt" or not shutil.which("gcc"), "needs a POSIX shell and gcc")
class HilCheckNode(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        (cls.dir / "probe.c").write_text(C_SRC)
        cls.elf = cls.dir / "fw.elf"
        subprocess.run(["gcc", "-O0", "-o", str(cls.elf), str(cls.dir / "probe.c")], check=True)
        (cls.dir / "noprobe.c").write_text("int main(void){return 0;}")
        cls.elf_noprobe = cls.dir / "noprobe.elf"
        subprocess.run(["gcc", "-o", str(cls.elf_noprobe), str(cls.dir / "noprobe.c")], check=True)
        cls.cli = cls.dir / "STM32_Programmer_CLI"
        cls.cli.write_text(FAKE_CLI.replace("#!/usr/bin/env python3", "#!" + sys.executable))
        cls.cli.chmod(cls.cli.stat().st_mode | stat.S_IEXEC)

    def setUp(self):
        os.environ["STM32_PROGRAMMER_CLI"] = str(self.cli)
        import src.assistant.hil_runner as hr
        self._sleep, hr.time.sleep = hr.time.sleep, lambda s: None   # no real waiting in tests

    def tearDown(self):
        os.environ.pop("STM32_PROGRAMMER_CLI", None)
        import src.assistant.hil_runner as hr
        hr.time.sleep = self._sleep

    def _state(self, mode, elf=None, **kw):
        Path(str(self.cli) + ".json").write_text(json.dumps({"mode": mode, "step": 0, "magic": PROBE_MAGIC}))
        st = MasterState(hil_enabled=True, integration_success=True, build_check_status="PASS", **kw)
        st.build_check_report = {"precheck": [], "build": {"elf": str(elf or self.elf), "exit_code": 0, "elf_fresh": True, "seconds": 1.0, "causes": []}}
        return st

    def test_running_passes(self):
        st = w3.hil_check(self._state("running", hil_expect="sine"))
        self.assertEqual(st.hil_status, "PASS")
        self.assertTrue(st.integration_success)
        resp = w3.finalize_integration(st).response
        self.assertIn("Board test ✓ RUNNING", resp)
        self.assertIn("flashed and runs on the board", resp)

    def test_loop_bug_fails_integration(self):
        st = w3.hil_check(self._state("once"))
        self.assertEqual(st.hil_status, "FAIL")
        self.assertFalse(st.integration_success)
        self.assertIn("RAN_ONCE", st.integration_error_message)
        self.assertIn("Integration failed", w3.finalize_integration(st).response)

    def test_no_board_does_not_fail_integration(self):
        st = w3.hil_check(self._state("noboard"))
        self.assertEqual(st.hil_status, "NO_BOARD")
        self.assertTrue(st.integration_success)
        self.assertIn("not verified on hardware", w3.finalize_integration(st).response)

    def test_elf_without_probe(self):
        st = w3.hil_check(self._state("running", elf=self.elf_noprobe))
        self.assertEqual(st.hil_status, "NO_PROBE")

    def test_disabled(self):
        st = self._state("running")
        st.hil_enabled = False
        self.assertEqual(w3.hil_check(st).hil_status, "SKIPPED")


if __name__ == "__main__":
    unittest.main()
