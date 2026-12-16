"""Unit tests for build_checker.py. Run: python -m unittest test_build_checker.py"""
import tempfile
import unittest
from pathlib import Path

from src.assistant.build_checker import check_loop, family_of, parse_log

LOG_B = """\
In file included from ../Core/Src/main.c:25:
../Core/Inc/network.h:22:10: fatal error: ai_platform.h: No such file or directory
make: *** [Core/Src/subdir.mk:43: Core/Src/main.o] Error 1
../Core/Inc/network_data_params.h:20:10: fatal error: ai_platform.h: No such file or directory
"make -j16 all" terminated with exit code 2. Build might be incomplete.
"""

LOG_C = """\
E:/ws/case_C/Debug/../Core/Src/network.c:337:(.text+0x10): undefined reference to `ai_platform_get_activations_map'
E:/ws/case_C/Debug/../Core/Src/network.c:337:(.text+0x10): dangerous relocation: unsupported relocation
E:/ws/case_C/Debug/../Core/Src/network.c:581:(.text+0xe): undefined reference to `ai_platform_network_init'
collect2.exe: error: ld returned 1 exit status
"""

# Lines from the real case_C run (26 Nov 2026, CubeIDE 2.3.0), paths shortened.
LOG_C_REAL = """\
E:/ws/case_C/Debug/../Core/Src/main.c:117:(.text.main+0x38): undefined reference to `ai_buffer_array_item_set_address'
C:/ST/tools/bin/ld.exe: ./Core/Src/network.o:(.data.gemm_2_layer+0x14): undefined reference to `forward_dense'
C:/ST/tools/bin/ld.exe: ./Core/Src/network.o:(.data.nl_1_nl_layer+0x14): undefined reference to `forward_relu'
E:/ws/case_C/Debug/../Core/Src/network_data.c:101:(.text.ai_network_data_params_get+0x3a): undefined reference to `ai_platform_bind_network_params'
collect2.exe: error: ld returned 1 exit status
"""

LOG_LED = """\
../Core/Src/main.c:150:26: error: \u2018LED_ERROR_GPIO_Port\u2019 undeclared (first use in this function)
../Core/Src/main.c:150:47: error: 'LED_ERROR_Pin' undeclared (first use in this function)
"""

LOG_RAM = "ld.exe: region `RAM' overflowed by 2048 bytes\n"


class ParseLog(unittest.TestCase):
    def test_missing_header_is_one_cause(self):
        r = parse_log(LOG_B)
        self.assertEqual(len(r["causes"]), 1)
        self.assertEqual(r["causes"][0]["kind"], "missing_header")
        self.assertEqual(r["causes"][0]["lines"], 2)
        self.assertIn("ai_platform.h", r["first_error"])

    def test_runtime_refs_are_one_cause_and_noise_is_ignored(self):
        r = parse_log(LOG_C)
        self.assertEqual([c["kind"] for c in r["causes"]], ["ai_runtime"])
        self.assertEqual(r["error_lines"], 2)

    def test_layer_kernels_from_network_o_are_runtime_too(self):
        r = parse_log(LOG_C_REAL)
        self.assertEqual([c["kind"] for c in r["causes"]], ["ai_runtime"])
        self.assertEqual(r["causes"][0]["lines"], 4)

    def test_unrelated_undefined_reference_stays_separate(self):
        r = parse_log("main.o: in function `main': main.c:(.text+0x8): undefined reference to `my_helper'\n")
        self.assertEqual(r["causes"][0]["kind"], "undefined_reference")

    def test_undeclared_names_both_quote_styles(self):
        r = parse_log(LOG_LED)
        self.assertEqual(sorted(c["key"] for c in r["causes"]), ["LED_ERROR_GPIO_Port", "LED_ERROR_Pin"])

    def test_memory_overflow(self):
        self.assertEqual(parse_log(LOG_RAM)["causes"][0]["kind"], "memory_overflow")

    def test_clean_log(self):
        r = parse_log("Finished building target: case_A.elf\n")
        self.assertIsNone(r["first_error"])
        self.assertEqual(r["causes"], [])


class Loop(unittest.TestCase):
    def _check(self, body):
        d = Path(tempfile.mkdtemp())
        (d / "Core/Src").mkdir(parents=True)
        (d / "Core/Src/main.c").write_text(body)
        return check_loop(d)

    def test_inside_loop(self):
        f = self._check("int main(void){\n while (1)\n {\n  ai_network_run(n,i,o);\n }\n}\n")
        self.assertEqual(f.status, "ok")

    def test_before_loop(self):
        f = self._check("int main(void){\n ai_network_run(n,i,o);\n while (1)\n {\n }\n}\n")
        self.assertEqual(f.status, "fail")
        self.assertEqual(f.detail["lines"], [2])

    def test_call_only_in_comment_counts_as_missing(self):
        f = self._check("int main(void){\n /* ai_network_run(n,i,o); */\n while (1) { }\n}\n")
        self.assertEqual(f.status, "fail")
        self.assertIn("no ai_", f.message)


class Family(unittest.TestCase):
    def test_families(self):
        self.assertEqual(family_of("STM32F401RETx"), "F4")
        self.assertEqual(family_of("STM32H743ZITx"), "H7")
        self.assertEqual(family_of("STM32WB55RGVx"), "WB")
        self.assertIsNone(family_of(None))


if __name__ == "__main__":
    unittest.main()
