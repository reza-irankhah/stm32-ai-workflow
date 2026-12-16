"""Tests for the integration changes: modify_main_c loop fix, build_check node and
finalize_integration report. Run from the repo root:
    python -m unittest tests.test_build_check_node -v
The build is simulated with a fake headless script (POSIX only); on Windows those
tests are skipped and the pre-check-only path is still tested."""
import os
import sys
import stat
import tempfile
import types
import unittest
from pathlib import Path


def _stub_missing_deps():
    """Let the tests run where langchain/langgraph are not installed."""
    try:
        import langchain_core  # noqa: F401
        import langgraph  # noqa: F401
        import langchain_ollama  # noqa: F401
        return
    except ImportError:
        pass
    lc = types.ModuleType("langchain_core")
    msgs = types.ModuleType("langchain_core.messages")
    msgs.SystemMessage = msgs.HumanMessage = msgs.AIMessage = type("Msg", (), {"__init__": lambda s, *a, **k: None})
    run = types.ModuleType("langchain_core.runnables")
    run.RunnableConfig = dict
    lg = types.ModuleType("langgraph")
    lgt = types.ModuleType("langgraph.types")
    lgt.interrupt = lambda *a, **k: None
    lo = types.ModuleType("langchain_ollama")
    lo.ChatOllama = type("ChatOllama", (), {"__init__": lambda s, *a, **k: None})
    sys.modules.update({"langchain_core": lc, "langchain_core.messages": msgs,
                        "langchain_core.runnables": run, "langgraph": lg, "langgraph.types": lgt,
                        "langchain_ollama": lo})


_stub_missing_deps()
from src.assistant.state import MasterState  # noqa: E402
from src.assistant import workflow3_integration as w3  # noqa: E402
from src.assistant.build_checker import check_loop  # noqa: E402

CUBEMX_MAIN = """#include "main.h"
/* USER CODE BEGIN Includes */
/* USER CODE END Includes */
/* USER CODE BEGIN PV */
/* USER CODE END PV */
int main(void)
{
  HAL_Init();
  /* USER CODE BEGIN 2 */
  /* USER CODE END 2 */

  /* Infinite loop */
  /* USER CODE BEGIN WHILE */
  while (1)
  {
    /* USER CODE END WHILE */

    /* USER CODE BEGIN 3 */
  }
  /* USER CODE END 3 */
}
"""

CPROJECT = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<cproject><storageModule moduleId="org.eclipse.cdt.core.settings"><cconfiguration id="d">
<storageModule moduleId="cdtBuildSystem" version="4.0.0">
<configuration artifactName="${{ProjName}}" id="d.1" name="Debug"><folderInfo id="f" name="/" resourcePath="">
<toolChain id="tc" name="MCU ARM GCC">
<option id="o1" superClass="com.st.stm32cube.ide.mcu.gnu.managedbuild.option.target_mcu" value="STM32F401RETx"/>
<tool id="c" superClass="com.st.stm32cube.ide.mcu.gnu.managedbuild.tool.c.compiler">
<option id="o2" superClass="com.st.stm32cube.ide.mcu.gnu.managedbuild.tool.c.compiler.option.includepaths">
<listOptionValue builtIn="false" value="../Core/Inc"/>{inc}</option></tool>
<tool id="l" superClass="com.st.stm32cube.ide.mcu.gnu.managedbuild.tool.c.linker">
<option id="o3" superClass="com.st.stm32cube.ide.mcu.gnu.managedbuild.tool.c.linker.option.libraries">{lib}</option>
<option id="o4" superClass="com.st.stm32cube.ide.mcu.gnu.managedbuild.tool.c.linker.option.directories">
<listOptionValue builtIn="false" value="../Middlewares/ST/AI/Lib"/></option>
</tool></toolChain></folderInfo></configuration></storageModule></cconfiguration></storageModule></cproject>
"""

FAKE_HEADLESS = """#!/bin/sh
# fake headless-build: $2 = workspace, last argument = project/config
for a; do last=$a; done
P=${last%/*}; C=${last#*/}
if [ -f "$2/$P/FAIL_BUILD" ]; then
  echo "../Core/Inc/network.h:22:10: fatal error: ai_platform.h: No such file or directory"
  exit 1
fi
touch "$2/$P/$C/$P.elf"; echo "Finished building target: $P.elf"; exit 0
"""


def make_project(root: Path, name: str, header=True, lib=True, main=CUBEMX_MAIN) -> Path:
    p = root / name
    for d in ("Core/Src", "Core/Inc", "Debug", "Middlewares/ST/AI/Inc", "Middlewares/ST/AI/Lib"):
        (p / d).mkdir(parents=True, exist_ok=True)
    (p / "Middlewares/ST/AI/Inc/ai_platform.h").write_text("")
    (p / "Middlewares/ST/AI/Lib/NetworkRuntime1020_CM4_GCC.a").write_text("")
    inc = '<listOptionValue builtIn="false" value="../Middlewares/ST/AI/Inc"/>' if header else ""
    libv = '<listOptionValue builtIn="false" value=":NetworkRuntime1020_CM4_GCC.a"/>' if lib else ""
    (p / ".cproject").write_text(CPROJECT.format(inc=inc, lib=libv))
    (p / ".project").write_text(f"<projectDescription><name>{name}</name></projectDescription>")
    (p / "Core/Src/main.c").write_text(main)
    return p


class ModifyMainC(unittest.TestCase):
    def test_inference_call_goes_inside_the_loop(self):
        p = make_project(Path(tempfile.mkdtemp()), "proj")
        st = MasterState(main_c_path=str(p / "Core/Src/main.c"))
        st = w3.modify_main_c(st)
        self.assertTrue(st.main_modification_success)
        self.assertEqual(check_loop(p).status, "ok")
        code = (p / "Core/Src/main.c").read_text()
        self.assertIn("#if defined(LED_ERROR_Pin)", code)
        self.assertIn("#elif defined(LD2_Pin)", code)


class BuildCheckNode(unittest.TestCase):
    def setUp(self):
        self.ws = Path(tempfile.mkdtemp())
        self.fake = self.ws.parent / f"fake_headless_{self.ws.name}.sh"
        self.fake.write_text(FAKE_HEADLESS)
        self.fake.chmod(self.fake.stat().st_mode | stat.S_IEXEC)
        os.environ["STM32CUBEIDE_HEADLESS"] = str(self.fake)

    def tearDown(self):
        os.environ.pop("STM32CUBEIDE_HEADLESS", None)

    def _state(self, proj: Path) -> MasterState:
        st = MasterState(firmware_project_dir=str(proj), main_c_path=str(proj / "Core/Src/main.c"))
        st.integration_success = True  # what verify_integration reports today
        return w3.modify_main_c(st)

    @unittest.skipIf(os.name == "nt", "fake headless script is POSIX sh")
    def test_healthy_project_passes(self):
        st = w3.build_check(self._state(make_project(self.ws, "case_A")))
        self.assertEqual(st.build_check_status, "PASS")
        self.assertTrue(st.integration_success)
        resp = w3.finalize_integration(st).response
        self.assertIn("Build check (PASS)", resp)
        self.assertIn("built and verified", resp)

    @unittest.skipIf(os.name == "nt", "fake headless script is POSIX sh")
    def test_missing_header_fails_and_explains(self):
        proj = make_project(self.ws, "case_B", header=False)
        (proj / "FAIL_BUILD").write_text("")
        st = w3.build_check(self._state(proj))
        self.assertEqual(st.build_check_status, "FAIL")
        self.assertFalse(st.integration_success)
        self.assertIn("ai_platform.h", st.integration_error_message)
        self.assertIn("Integration failed", w3.finalize_integration(st).response)

    @unittest.skipIf(os.name == "nt", "fake headless script is POSIX sh")
    def test_call_before_loop_fails_although_build_passes(self):
        bad = CUBEMX_MAIN.replace("  /* USER CODE BEGIN WHILE */",
                                  "  /* USER CODE BEGIN WHILE */\n  ai_network_run(network, in, out);")
        proj = make_project(self.ws, "case_D", main=bad)
        st = MasterState(firmware_project_dir=str(proj), integration_success=True)
        st = w3.build_check(st)
        self.assertEqual(st.build_check_report["build"]["exit_code"], 0)
        self.assertEqual(st.build_check_status, "FAIL")
        self.assertIn("outside while (1)", st.integration_error_message)

    def test_precheck_only_when_headless_script_missing(self):
        os.environ["STM32CUBEIDE_HEADLESS"] = str(self.ws / "missing.bat")
        st = w3.build_check(self._state(make_project(self.ws, "case_A2")))
        self.assertEqual(st.build_check_status, "PRECHECK_ONLY")
        self.assertTrue(st.integration_success)

    def test_disabled(self):
        st = MasterState(build_check_enabled=False)
        self.assertEqual(w3.build_check(st).build_check_status, "SKIPPED")


if __name__ == "__main__":
    unittest.main()
