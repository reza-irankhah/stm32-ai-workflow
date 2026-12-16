"""Tests for the self-repair loop: .cproject edits, moving the inference call into
the loop, and build_check -> repair_integration -> build_check.
Run from the repo root: python -m unittest tests.test_self_repair -v"""
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path
from unittest import mock

from tests.test_build_check_node import CUBEMX_MAIN, FAKE_HEADLESS, make_project
from tests.test_hil_check_node import STUB_H
from src.assistant import self_repair as sr
from src.assistant import workflow3_integration as w3
from src.assistant.build_checker import check_loop, precheck, read_cproject
from src.assistant.state import MasterState

CLEAN_CPROJECT = """<?xml version="1.0" encoding="UTF-8" standalone="no"?>
<?fileVersion 4.0.0?><cproject storage_type_id="org.eclipse.cdt.core.XmlProjectDescriptionStorage">
\t<storageModule moduleId="org.eclipse.cdt.core.settings">
\t\t<cconfiguration id="d">
\t\t\t<storageModule moduleId="cdtBuildSystem" version="4.0.0">
\t\t\t\t<configuration artifactName="${ProjName}" id="d.1" name="Debug">
\t\t\t\t\t<folderInfo id="f" name="/" resourcePath=""><toolChain id="tc" name="MCU ARM GCC">
\t\t\t\t\t\t<option id="o1" superClass="com.st.stm32cube.ide.mcu.gnu.managedbuild.option.target_mcu" value="STM32F407VGTx" valueType="string"/>
\t\t\t\t\t\t<tool id="c" superClass="com.st.stm32cube.ide.mcu.gnu.managedbuild.tool.c.compiler">
\t\t\t\t\t\t\t<option id="o2" superClass="com.st.stm32cube.ide.mcu.gnu.managedbuild.tool.c.compiler.option.includepaths" valueType="includePath">
\t\t\t\t\t\t\t\t<listOptionValue builtIn="false" value="../Core/Inc"/>
\t\t\t\t\t\t\t</option>
\t\t\t\t\t\t</tool>
\t\t\t\t\t\t<tool id="l" superClass="com.st.stm32cube.ide.mcu.gnu.managedbuild.tool.c.linker"/>
\t\t\t\t\t</toolChain></folderInfo>
\t\t\t\t</configuration>
\t\t\t</storageModule>
\t\t</cconfiguration>
\t\t<cconfiguration id="r"><storageModule moduleId="cdtBuildSystem" version="4.0.0">
\t\t\t<configuration artifactName="${ProjName}" id="r.1" name="Release"><folderInfo id="g" name="/" resourcePath="">
\t\t\t<toolChain id="tr" name="MCU ARM GCC">
\t\t\t\t<tool id="cr" superClass="com.st.stm32cube.ide.mcu.gnu.managedbuild.tool.c.compiler"/>
\t\t\t\t<tool id="lr" superClass="com.st.stm32cube.ide.mcu.gnu.managedbuild.tool.c.linker"/>
\t\t\t</toolChain></folderInfo></configuration></storageModule></cconfiguration>
\t</storageModule>
</cproject>
"""

TEMPLATE_BEFORE_LOOP = CUBEMX_MAIN.replace(
    "  /* USER CODE BEGIN WHILE */",
    """  /* USER CODE BEGIN WHILE */
    /* AI Inference */
    if (ai_network_run(network, &ai_input[0], &ai_output[0]) != 1) {
        HAL_Delay(100);
    } else {
        ai_probe.step++;
    }""")


MAIN_OK = CUBEMX_MAIN.replace("    /* USER CODE BEGIN 3 */",
                              "    /* USER CODE BEGIN 3 */\n    ai_network_run(network, in, out);")


def clean_project(root: Path, name="F407_Clean_Sine", with_ai_files=True) -> Path:
    """A CubeIDE project, model already copied in, whose .cproject has no AI settings yet."""
    p = make_project(root, name, main=MAIN_OK)
    (p / ".cproject").write_text(CLEAN_CPROJECT, encoding="utf-8")
    if not with_ai_files:
        shutil.rmtree(p / "Middlewares")
    return p


def fake_stedgeai(root: Path) -> Path:
    base = root / "ST" / "STEdgeAI"
    for ver in ("2.1", "2.2"):
        ai = base / ver / "Middlewares" / "ST" / "AI"
        (ai / "Inc").mkdir(parents=True)
        (ai / "Inc" / "ai_platform.h").write_text(f"/* {ver} */")
        for core in ("CM4", "CM7"):
            d = ai / "Lib" / "GCC" / f"ARMCortexM{core[2:]}"
            d.mkdir(parents=True, exist_ok=True)
            (d / f"NetworkRuntime10{ver[-1]}0_{core}_GCC.a").write_text("")
    return base


class CprojectEdits(unittest.TestCase):
    def test_adds_options_to_self_closing_linker_tool_only_in_debug(self):
        t = sr.cproject_set_values(CLEAN_CPROJECT, "Debug", "c.linker", "libraries", "libs", [":X_CM4_GCC.a"])
        t = sr.cproject_set_values(t, "Debug", "c.linker", "directories", "libPaths", ["../Lib"])
        t = sr.cproject_set_values(t, "Debug", "c.compiler", "includepaths", "includePath", ["../AI/Inc"])
        self.assertEqual(sr.cproject_values(t, "Debug", "c.linker", "libraries"), [":X_CM4_GCC.a"])
        self.assertEqual(sr.cproject_values(t, "Debug", "c.compiler", "includepaths"), ["../Core/Inc", "../AI/Inc"])
        self.assertEqual(sr.cproject_values(t, "Release", "c.linker", "libraries"), [])
        self.assertTrue(t.startswith('<?xml version="1.0" encoding="UTF-8" standalone="no"?>\n<?fileVersion 4.0.0?>'))
        ET.fromstring(t.split("?>", 2)[2])  # still well-formed

    def test_idempotent_and_replaces_wrong_core(self):
        t = sr.cproject_set_values(CLEAN_CPROJECT, "Debug", "c.linker", "libraries", "libs", [":NetworkRuntime1020_CM7_GCC.a"])
        is_rt = lambda v: "networkruntime" in v.lower()
        t = sr.cproject_set_values(t, "Debug", "c.linker", "libraries", "libs", [":NetworkRuntime1020_CM4_GCC.a"], remove=is_rt)
        t2 = sr.cproject_set_values(t, "Debug", "c.linker", "libraries", "libs", [":NetworkRuntime1020_CM4_GCC.a"], remove=is_rt)
        self.assertEqual(sr.cproject_values(t2, "Debug", "c.linker", "libraries"), [":NetworkRuntime1020_CM4_GCC.a"])
        self.assertEqual(t, t2)


class MoveIntoLoop(unittest.TestCase):
    def test_if_else_block_moves_into_loop_and_still_compiles(self):
        p = make_project(Path(tempfile.mkdtemp()), "p", main=TEMPLATE_BEFORE_LOOP)
        self.assertEqual(check_loop(p).status, "fail")
        msg = sr.move_run_into_loop(p / "Core/Src/main.c")
        self.assertIn("moved", msg)
        self.assertEqual(check_loop(p).status, "ok")
        code = (p / "Core/Src/main.c").read_text()
        self.assertEqual(code.count("ai_network_run"), 1)
        self.assertIn("ai_probe.step++", code[code.index("USER CODE BEGIN 3"):])
        if shutil.which("gcc"):
            (p / "Core/Inc/main.h").write_text(STUB_H + "\ntypedef struct { unsigned step; } P; extern P ai_probe;"
                                               "\nextern ai_handle network; extern ai_buffer ai_input[1], ai_output[1];")
            src = '#include "main.h"\n' + code.replace('#include "main.h"', "")
            (p / "Core/Src/main.c").write_text(src)
            r = subprocess.run(["gcc", "-fsyntax-only", "-I", str(p / "Core/Inc"), str(p / "Core/Src/main.c")],
                               capture_output=True, text=True)
            self.assertEqual(r.returncode, 0, r.stderr)

    def test_plain_call_statement(self):
        main = CUBEMX_MAIN.replace("  /* USER CODE BEGIN WHILE */",
                                   "  /* USER CODE BEGIN WHILE */\n  ai_network_run(network, in, out);")
        p = make_project(Path(tempfile.mkdtemp()), "p", main=main)
        self.assertTrue(sr.move_run_into_loop(p / "Core/Src/main.c"))
        self.assertEqual(check_loop(p).status, "ok")

    def test_nothing_to_move(self):
        p = make_project(Path(tempfile.mkdtemp()), "p")
        self.assertIsNone(sr.move_run_into_loop(p / "Core/Src/main.c"))


class FindRuntime(unittest.TestCase):
    def test_prefers_generated_version_and_right_core(self):
        root = Path(tempfile.mkdtemp())
        with mock.patch.dict(os.environ, {"STEDGEAI_ROOT": str(fake_stedgeai(Path(tempfile.mkdtemp())))}):
            ai = root / "gen"
            ai.mkdir()
            (ai / "network.c").write_text("/* Generated by ST Edge AI Core v2.1.0-20194 */")
            proj = clean_project(root / "ws", with_ai_files=False)
            lib = sr.find_runtime_lib(proj, str(ai), "CM4")
            self.assertEqual(lib.name, "NetworkRuntime1010_CM4_GCC.a")
            self.assertIn("2.1", str(sr.find_runtime_include(proj, str(ai))))

    def test_headers_next_to_the_ai_code_win(self):
        root = Path(tempfile.mkdtemp())
        inc = root / "russo_sine_demo" / "st_ai_ws" / "inspector_network" / "workspace" / "include"
        inc.mkdir(parents=True)
        (inc / "ai_platform.h").write_text("")
        (root / "russo_sine_demo" / "generated").mkdir()
        proj = clean_project(root / "ws", with_ai_files=False)
        self.assertEqual(sr.find_runtime_include(proj, str(root / "russo_sine_demo" / "generated")), inc)


@unittest.skipIf(os.name == "nt", "fake headless script is POSIX sh")
class RepairLoop(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.fake = self.root / "fake_headless.sh"
        self.fake.write_text(FAKE_HEADLESS)
        self.fake.chmod(self.fake.stat().st_mode | stat.S_IEXEC)
        self.env = mock.patch.dict(os.environ, {"STM32CUBEIDE_HEADLESS": str(self.fake),
                                                "STEDGEAI_ROOT": str(fake_stedgeai(Path(tempfile.mkdtemp())))})
        self.env.start()

    def tearDown(self):
        self.env.stop()

    def run_graph_part(self, st: MasterState) -> MasterState:
        """The build_check -> repair_integration -> build_check part of the graph."""
        st = w3.build_check(st)
        route = w3.route_after_build_check(st)
        while route == "repair_integration":
            st = w3.repair_integration(st)
            if w3.route_after_repair(st) != "build_check":
                break
            st = w3.build_check(st)
            route = w3.route_after_build_check(st)
        return st

    def test_files_copied_but_cproject_not_updated(self):
        proj = clean_project(self.root / "ws")
        st = MasterState(firmware_project_dir=str(proj), integration_success=True)
        st = self.run_graph_part(st)
        self.assertEqual(st.build_check_status, "PASS")
        self.assertTrue(st.integration_success)
        self.assertEqual(st.repair_attempts, 1)
        self.assertEqual(sorted(a["check"] for a in st.repair_log if a["ok"]), ["header", "runtime_lib"])
        self.assertIn("Repair 1 ✓ header", w3.finalize_integration(st).response)
        self.assertEqual([f.status for f in precheck(proj, proj.parent, "Debug")][:3], ["ok", "ok", "ok"])

    def test_runtime_from_stedgeai_install_and_loop_bug(self):
        proj = clean_project(self.root / "ws", with_ai_files=False)
        (proj / "Core/Src/main.c").write_text(TEMPLATE_BEFORE_LOOP)
        st = self.run_graph_part(MasterState(firmware_project_dir=str(proj), integration_success=True))
        self.assertEqual(st.build_check_status, "PASS")
        self.assertEqual(sorted(a["check"] for a in st.repair_log), ["header", "loop", "runtime_lib"])
        self.assertEqual(read_cproject(proj, "Debug")["libs"], [":NetworkRuntime1020_CM4_GCC.a"])
        self.assertTrue((proj / "Middlewares/ST/AI/Lib/NetworkRuntime1020_CM4_GCC.a").is_file())

    def test_stops_when_nothing_can_be_repaired(self):
        os.environ["STEDGEAI_ROOT"] = str(self.root / "missing")
        with mock.patch.object(sr, "stedgeai_roots", return_value=[]):
            proj = clean_project(self.root / "ws", with_ai_files=False)
            st = self.run_graph_part(MasterState(firmware_project_dir=str(proj), integration_success=True))
        self.assertEqual(st.build_check_status, "FAIL")
        self.assertEqual(st.repair_attempts, 1)
        self.assertFalse(st.integration_success)
        self.assertIn("Repair 1 ✗", w3.finalize_integration(st).response)

    def test_cause_from_build_log_and_attempt_limit(self):
        proj = make_project(self.root / "ws", "case_X", main=MAIN_OK)
        (proj / "FAIL_BUILD").write_text("")      # pre-check passes, the build log reports the header
        st = w3.build_check(MasterState(firmware_project_dir=str(proj), integration_success=True))
        self.assertEqual(sr.failing_causes(st.build_check_report), ["header"])
        self.assertEqual(w3.route_after_build_check(st), "repair_integration")
        st.repair_attempts = st.repair_max
        self.assertEqual(w3.route_after_build_check(st), "finalize_integration")

    def test_missing_call_is_not_sent_to_repair(self):
        proj = clean_project(self.root / "ws")
        (proj / "Core/Src/main.c").write_text(CUBEMX_MAIN)   # no inference call at all
        st = w3.build_check(MasterState(firmware_project_dir=str(proj), integration_success=True))
        self.assertNotIn("loop", sr.failing_causes(st.build_check_report))


if __name__ == "__main__":
    unittest.main()
