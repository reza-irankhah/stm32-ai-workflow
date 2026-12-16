"""Tests for deterministic path extraction in collect_integration_info, the LLM
time limit, and the headless command for stm32cubeidec.exe.
Run from the repo root: python -m unittest tests.test_path_extraction -v"""
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from tests.test_build_check_node import CUBEMX_MAIN, make_project  # also stubs langchain if missing
from src.assistant import workflow3_integration as w3
from src.assistant.path_extraction import (
    extract_integration_paths, find_paths, find_project_root,
)
from src.assistant.state import MasterState


def make_ai_code(root: Path) -> Path:
    d = root / "russo_sine_demo" / "generated"
    d.mkdir(parents=True)
    for f in ("network.c", "network_data.c", "network_data_params.c", "network.h", "network_data.h"):
        (d / f).write_text('#include "ai_platform.h"\n' if f.endswith(".h") else "")
    return d


class FindPaths(unittest.TestCase):
    def test_windows_posix_quoted_and_trailing_punctuation(self):
        text = ('Integrate E:\\LandGraph_Lab\\russo_sine_demo\\generated into '
                '"C:\\My Projects\\F407 Clean" and /home/u/proj. Also ~/x/y, ok?')
        self.assertEqual(find_paths(text), [
            "C:\\My Projects\\F407 Clean",
            "E:\\LandGraph_Lab\\russo_sine_demo\\generated",
            "/home/u/proj",
            "~/x/y",
        ])

    def test_no_paths(self):
        self.assertEqual(find_paths("integrate the sine model into my project"), [])


class ExtractPaths(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.ai = make_ai_code(self.root)
        # CubeIDE project nested one level below the folder the user names
        self.wrapper = self.root / "clean_f407_ws" / "F407_Clean_Sine"
        self.proj = make_project(self.wrapper, "F407_Clean_Sine")

    def test_both_paths_found_and_nested_project_resolved(self):
        text = f"Code path: {self.ai} and Project path: {self.wrapper}"
        fw, ai = extract_integration_paths(text)
        self.assertEqual(fw, str(self.proj))
        self.assertEqual(ai, str(self.ai))

    def test_order_does_not_matter_and_parent_of_ai_code_works(self):
        fw, ai = extract_integration_paths(f"project {self.wrapper} code {self.root / 'russo_sine_demo'}")
        self.assertEqual((fw, ai), (str(self.proj), str(self.ai)))

    def test_missing_folder_is_ignored(self):
        self.assertEqual(extract_integration_paths(f"code {self.root / 'nope'}"), (None, None))

    def test_find_project_root_prefers_cproject(self):
        self.assertEqual(find_project_root(self.wrapper), self.proj)


class CollectIntegrationInfo(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.ai = make_ai_code(self.root)
        self.wrapper = self.root / "clean_f407_ws" / "F407_Clean_Sine"
        self.proj = make_project(self.wrapper, "F407_Clean_Sine")

    def test_explicit_paths_skip_the_llm(self):
        st = MasterState(message=f"Integrate {self.ai} into the project at {self.wrapper} for stm32f407")
        with mock.patch.object(w3, "_llm_extract_paths", side_effect=AssertionError("LLM called")):
            st = w3.collect_integration_info(st)
        self.assertEqual(st.firmware_project_dir, str(self.proj))
        self.assertEqual(st.ai_code_dir, str(self.ai))
        self.assertEqual(st.main_c_path, str(self.proj / "Core" / "Src" / "main.c"))

    def test_resume_with_sine_in_path_does_not_use_profile(self):
        st = MasterState(message="integrate my model")
        st.persistent_context = {"last_project_path": "/old/project"}
        reply = f"Code path: {self.ai} and Project path: {self.wrapper}"
        with mock.patch.object(w3, "_llm_extract_paths", return_value=None), \
             mock.patch.object(w3, "interrupt", return_value=reply):
            st = w3.collect_integration_info(st)
        self.assertEqual(st.firmware_project_dir, str(self.proj))

    def test_llm_fallback_is_time_limited(self):
        class Slow:
            def with_structured_output(self, schema):
                return self

            def invoke(self, msgs):
                time.sleep(5)

        with mock.patch.dict(os.environ, {"INTEGRATION_LLM_TIMEOUT_S": "0.3"}), \
             mock.patch("src.assistant.utils.get_llm", return_value=Slow(), create=True):
            t0 = time.time()
            res = w3._llm_extract_paths(None, "Message: no paths here")
        self.assertIsNone(res)
        self.assertLess(time.time() - t0, 2)


class HeadlessCommand(unittest.TestCase):
    def _cmd(self, headless):
        from src.assistant import build_checker as bc
        with mock.patch.object(bc.subprocess, "run") as run:
            run.return_value = mock.Mock(returncode=0, stdout="", stderr="")
            d = Path(tempfile.mkdtemp())
            bc.run_build(headless, d, "p", "Debug", d / "p.elf", 10, d / "log.txt")
            return run.call_args[0][0]

    def test_ide_executable_gets_headless_application(self):
        cmd = self._cmd(r"C:\ST\STM32CubeIDE_2.3.0\STM32CubeIDE\stm32cubeidec.exe")
        self.assertIn("org.eclipse.cdt.managedbuilder.core.headlessbuild", cmd)
        self.assertLess(cmd.index("-application"), cmd.index("-data"))

    def test_headless_bat_unchanged(self):
        cmd = self._cmd(r"C:\ST\STM32CubeIDE_2.3.0\STM32CubeIDE\headless-build.bat")
        self.assertNotIn("-application", cmd)
        self.assertEqual(cmd[1], "-data")


if __name__ == "__main__":
    unittest.main()
