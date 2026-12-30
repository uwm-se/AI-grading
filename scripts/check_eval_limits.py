"""Exercise the two evaluation CLIs offline. No model, judge or GPU is used."""
import contextlib
import importlib.util
import io
import json
import sys
import time
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]


def load_module(name):
    path = ROOT / "src" / "evaluation" / (name + ".py")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    deps = {k: MagicMock() for k in ("openai", "pandas", "peft", "torch", "transformers")}
    with patch.dict(sys.modules, deps):
        spec.loader.exec_module(module)
    return module


class EvaluationLimits(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.rows = [dict(system_prompt="test", user_prompt=str(i), feedback="ok") for i in range(129)]
        self.fl = load_module("evaluate_with_gpt")
        self.few = load_module("evaluate_fewshot")
        fl = self.fl.GPTScoreEvaluator
        few = self.few.FewShotEvaluator
        fl.load_merged_model = MagicMock()
        few.load_model = MagicMock(return_value=(MagicMock(), MagicMock()))
        for cls in (fl, few):
            cls.load_test_data = MagicMock(return_value=self.rows)
            cls.generate_response = MagicMock(return_value="mock output")
            cls.gpt_score = MagicMock(return_value=dict(type_score=0, count_score=0,
                                                       content_score=0, total_score=0, reasoning="mock"))

    def run_cli(self, module, limit=None):
        argv = [module.__name__, "--output_dir", str(self.folder)]
        if limit is not None:
            argv.extend(["--max_samples", str(limit)])
        with patch.object(sys, "argv", argv), patch.object(time, "sleep"), \
                contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            module.main()

    def test_order_and_limits(self):
        for limit, n in ((None, 101), (1, 1), (129, 129), (200, 129)):
            for module, prefix in ((self.fl, "fedadam_flower"), (self.few, "fewshot_4shot")):
                with self.subTest(module=prefix, limit=limit):
                    path = self.folder / (prefix + "_gpt_scores.json")
                    if path.exists():
                        path.unlink()
                    self.run_cli(module, limit)
                    result = json.loads(path.read_text(encoding="utf-8"))
                    self.assertEqual([r["user_prompt"] for r in result], [str(i) for i in range(n)])

    def test_invalid_limits(self):
        for module in (self.fl, self.few):
            for limit in (-1, 0):
                with self.assertRaises(SystemExit) as exc:
                    self.run_cli(module, limit)
                self.assertEqual(exc.exception.code, 2)

    def test_different_cases_skip_summary(self):
        self.run_cli(self.fl, 1)
        self.run_cli(self.few, 2)
        self.few.pd.DataFrame.assert_not_called()
        self.run_cli(self.fl, 2)
        self.run_cli(self.few, 2)
        self.few.pd.DataFrame.assert_called_once()


if __name__ == "__main__":
    unittest.main()
