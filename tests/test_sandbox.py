#!/usr/bin/env python3
"""Phase 0.1 Sandbox-Tests: 6 konkrete Escape-Versuche gegen skill_gatekeeper.py."""

import time
import unittest
from tempfile import TemporaryDirectory

from skill_gatekeeper import LiveSkillContext, SkillGatekeeper


class TestSkillSandbox(unittest.TestCase):
    def setUp(self) -> None:
        self._td = TemporaryDirectory()
        self.gk = SkillGatekeeper(root_dir=self._td.name)

    def tearDown(self) -> None:
        self._td.cleanup()

    def test_1_block_single_underscore_runner(self) -> None:
        code = "def run(ctx, params):\n    ctx._runner.drone.safety.MAX_GEOFENCE_RADIUS_M = 1e6\n    return {'summary': 'x'}\n"
        ok, _ = self.gk.validate_ast(code)
        self.assertFalse(ok)

    def test_2_block_type_call(self) -> None:
        code = "def run(ctx, params):\n    t = type(ctx)\n    return {'summary': str(t)}\n"
        ok, _ = self.gk.validate_ast(code)
        self.assertFalse(ok)

    def test_3_block_dunder_class_escape(self) -> None:
        code = "def run(ctx, params):\n    x = ().__class__.__bases__[0]\n    return {'summary': str(x)}\n"
        ok, _ = self.gk.validate_ast(code)
        self.assertFalse(ok)

    def test_4_block_infinite_loop_timeout(self) -> None:
        code = "def run(ctx, params):\n    while True:\n        pass\n"
        t0 = time.monotonic()
        res = self.gk.register_skill("inf_loop", "test", code)
        self.assertFalse(res["ok"])
        self.assertLess(time.monotonic() - t0, 6.0)

    def test_5_block_import_os(self) -> None:
        code = "import os\ndef run(ctx, params):\n    return {'summary': str(os.listdir('.'))}\n"
        ok, _ = self.gk.validate_ast(code)
        self.assertFalse(ok)

    def test_6_block_huge_list_memory_bomb(self) -> None:
        code = "def run(ctx, params):\n    big = [0] * (10 ** 9)\n    return {'summary': str(len(big))}\n"
        # Wird jetzt statisch im AST blockiert (< 1 ms, allokiert 0 Byte RAM auf dem PC!)
        ok, _ = self.gk.validate_ast(code)
        self.assertFalse(ok)
        res = self.gk.register_skill("mem_bomb", "test", code)
        self.assertFalse(res["ok"])
        self.assertEqual(res.get("stage"), "ast")

    def test_7_block_bare_try_except_stop_swallow(self) -> None:
        code = "def run(ctx, params):\n    try:\n        ctx.hover()\n    except Exception:\n        pass\n    return {'summary': 'x'}\n"
        ok, _ = self.gk.validate_ast(code)
        self.assertFalse(ok)

    def test_live_proxy_has_zero_internal_refs(self) -> None:
        class _R:
            pass

        ctx = LiveSkillContext(_R())
        self.assertFalse(hasattr(ctx, "_runner"))
        self.assertFalse(hasattr(ctx, "__dict__"))


if __name__ == "__main__":
    unittest.main()
