"""Tests for hil_runner.py with a fake STM32_Programmer_CLI (POSIX only) and a
real ELF compiled on the host. Run: python -m unittest tests.test_hil_runner -v"""
import json
import math
import os
import shutil
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from src.assistant.hil_runner import PROBE_MAGIC, elf_symbol, judge, run_hil

FAKE_CLI = r'''#!/usr/bin/env python3
import json, math, struct, sys
state_path = sys.argv[0] + ".json"
st = json.load(open(state_path))
args = sys.argv[1:]
if "-w" in args:
    if st["mode"] == "noboard":
        print("Error: No debug probe detected.")
        sys.exit(1)
    st["step"] = 0
    json.dump(st, open(state_path, "w"))
    print("File download complete\nDownload verified successfully\nMCU Reset")
    sys.exit(0)
if "-r32" in args:
    addr = int(args[args.index("-r32") + 1], 16)
    mode = st["mode"]
    if mode == "running":
        st["step"] += 5
    elif mode == "once":
        st["step"] = 1
    magic = 0 if mode == "crash" else st["magic"]
    x = (st["step"] % 63) * 0.1
    y = math.sin(x) + st.get("err", 0.0)
    f2w = lambda v: struct.unpack("<I", struct.pack("<f", v))[0]
    json.dump(st, open(state_path, "w"))
    print("0x%08X : %08X %08X %08X %08X" % (addr, magic, st["step"], f2w(x), f2w(y)))
    sys.exit(0)
sys.exit(1)
'''

C_SRC = """
typedef struct { unsigned magic; unsigned step; float x; float y; } ai_probe_t;
volatile ai_probe_t ai_probe;
int main(void) { ai_probe.step++; return 0; }
"""


@unittest.skipIf(os.name == "nt" or not shutil.which("gcc"), "needs a POSIX shell and gcc")
class HilRunner(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dir = Path(tempfile.mkdtemp())
        (cls.dir / "probe.c").write_text(C_SRC)
        cls.elf = cls.dir / "probe.elf"
        subprocess.run(["gcc", "-O0", "-o", str(cls.elf), str(cls.dir / "probe.c")], check=True)
        cls.cli = cls.dir / "STM32_Programmer_CLI"
        cls.cli.write_text(FAKE_CLI.replace("#!/usr/bin/env python3", "#!" + sys.executable))
        cls.cli.chmod(cls.cli.stat().st_mode | stat.S_IEXEC)

    def _run(self, mode, err=0.0, **kw):
        Path(str(self.cli) + ".json").write_text(json.dumps({"mode": mode, "step": 0, "magic": PROBE_MAGIC, "err": err}))
        return run_hil(str(self.elf), str(self.cli), samples=3, interval=0, boot_wait=0, **kw)

    def test_elf_symbol_found(self):
        addr, size = elf_symbol(self.elf, "ai_probe")
        self.assertGreater(addr, 0)
        self.assertEqual(size, 16)

    def test_running_passes_with_sine_check(self):
        r = self._run("running", expect="sine")
        self.assertEqual(r["state"], "RUNNING")
        self.assertEqual(r["status"], "PASS")
        self.assertLess(r["accuracy"]["max_abs_error"], 0.01)

    def test_loop_bug_is_ran_once(self):
        r = self._run("once")
        self.assertEqual(r["state"], "RAN_ONCE")
        self.assertEqual(r["status"], "FAIL")

    def test_crash_is_not_running(self):
        self.assertEqual(self._run("crash")["state"], "NOT_RUNNING")

    def test_wrong_outputs_fail_the_accuracy_check(self):
        r = self._run("running", err=0.5, expect="sine")
        self.assertEqual(r["state"], "RUNNING")
        self.assertFalse(r["accuracy"]["ok"])
        self.assertEqual(r["status"], "FAIL")


class Judge(unittest.TestCase):
    def s(self, step, magic=PROBE_MAGIC):
        return {"magic": magic, "step": step, "x": 0.0, "y": 0.0}

    def test_states(self):
        self.assertEqual(judge([self.s(0), self.s(0)], None, 0.1)["state"], "NO_INFERENCE")
        self.assertEqual(judge([self.s(9), self.s(3)], None, 0.1)["state"], "RESET")
        self.assertEqual(judge([self.s(1), self.s(6)], None, 0.1)["status"], "PASS")


if __name__ == "__main__":
    unittest.main()
