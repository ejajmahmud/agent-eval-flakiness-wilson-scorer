import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

from agent_eval_flakiness_wilson_scorer import (
    EvalScorerError,
    compute_pass_at_k,
    compute_pass_pow_k,
    evaluate_ci_gate,
    two_proportion_z_test,
    wilson_confidence_interval,
)
from agent_eval_flakiness_wilson_scorer.cli import main


class TestAgentEvalFlakinessWilsonScorer(unittest.TestCase):
    def test_pass_at_k_and_pass_pow_k_math(self):
        self.assertAlmostEqual(compute_pass_at_k(10, 5, 1), 0.5)
        self.assertAlmostEqual(compute_pass_at_k(10, 9, 2), 1.0)
        self.assertAlmostEqual(compute_pass_pow_k(10, 8, 3), 0.512)
        self.assertAlmostEqual(compute_pass_at_k(10, 0, 3), 0.0)

    def test_wilson_ci_avoids_zero_width_at_extremes(self):
        ci_full = wilson_confidence_interval(20, 20)
        self.assertEqual(ci_full.upper, 1.0)
        self.assertLess(ci_full.lower, 1.0)
        self.assertGreater(ci_full.lower, 0.8)

        ci_zero = wilson_confidence_interval(0, 20)
        self.assertEqual(ci_zero.lower, 0.0)
        self.assertGreater(ci_zero.upper, 0.0)

    def test_two_proportion_z_test_detects_significant_drop(self):
        res = two_proportion_z_test(28, 30, 15, 30, alpha=0.05)
        self.assertTrue(res.significant_at_alpha)
        self.assertLess(res.z_score, 0.0)
        self.assertLess(res.p_value, 0.01)

    def test_ci_gate_verdicts_pass_flaky_regression_and_inconclusive(self):
        r_pass = evaluate_ci_gate((27, 30), (27, 30), k=3, min_pass_pow_k=0.70)
        self.assertEqual(r_pass.verdict, "PASS")

        r_flaky = evaluate_ci_gate((24, 30), (23, 30), k=3, min_pass_pow_k=0.70)
        self.assertEqual(r_flaky.verdict, "FAIL_FLAKY")

        r_reg = evaluate_ci_gate((28, 30), (14, 30), k=3)
        self.assertEqual(r_reg.verdict, "FAIL_REGRESSION")

        r_inc = evaluate_ci_gate((4, 5), (3, 5), k=3, min_pass_pow_k=0.10, max_regression=0.05)
        self.assertEqual(r_inc.verdict, "INCONCLUSIVE")

    def test_invalid_inputs_raise_eval_scorer_error(self):
        with self.assertRaises(EvalScorerError):
            compute_pass_at_k(5, 6, 1)
        with self.assertRaises(EvalScorerError):
            wilson_confidence_interval(1, 0)
        with self.assertRaises(EvalScorerError):
            two_proportion_z_test(5, 10, 5, 10, alpha=1.2)

    def test_cli_demo_and_input_file(self):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = main(["--demo", "--json"])
        self.assertEqual(rc, 0)
        out = json.loads(buf.getvalue())
        self.assertTrue(out["demo"])
        self.assertEqual(out["report"]["verdict"], "FAIL_REGRESSION")

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "eval.json"
            p.write_text(
                json.dumps({"k": 2, "min_pass_pow_k": 0.75, "baseline": {"successes": 18, "total": 20}, "candidate": {"successes": 19, "total": 20}}),
                encoding="utf-8",
            )
            out2 = io.StringIO()
            with redirect_stdout(out2):
                rc2 = main(["--input", str(p), "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(out2.getvalue())["verdict"], "PASS")


if __name__ == "__main__":
    unittest.main()
