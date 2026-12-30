"""CLI entrypoint for agent-eval-flakiness-wilson-scorer."""
import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from .core import EvalScorerError, evaluate_from_payload


def _demo_payload() -> Dict[str, Any]:
    return {
        "k": 3,
        "alpha": 0.05,
        "min_pass_pow_k": 0.55,
        "max_regression": 0.05,
        "baseline": {"successes": 27, "total": 30},
        "candidate": {"successes": 18, "total": 30},
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        prog="agent-eval-flakiness-wilson-scorer",
        description="Compute pass@k, pass^k, Wilson 95% CI, and z-test CI gate verdicts.",
    )
    parser.add_argument("--demo", action="store_true", help="Run built-in baseline vs candidate regression demo")
    parser.add_argument("--input", type=str, help="Path to JSON payload with baseline/candidate trial counts")
    parser.add_argument("--json", action="store_true", help="Emit JSON output")
    args = parser.parse_args(argv)

    if args.demo:
        report = evaluate_from_payload(_demo_payload())
        if args.json:
            print(json.dumps({"demo": True, "report": report.to_dict()}, indent=2))
        else:
            print(
                f"verdict={report.verdict} pass@{report.k}={report.candidate_pass_at_k:.3f} "
                f"pass^{report.k}={report.candidate_pass_pow_k:.3f} p={report.z_test.p_value:.4f}"
            )
        return 0

    if not args.input:
        parser.error("Provide --input <path> or --demo")

    try:
        payload = json.loads(Path(args.input).read_text(encoding="utf-8"))
        report = evaluate_from_payload(payload)
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError, EvalScorerError) as exc:
        print(json.dumps({"error": str(exc)}), file=sys.stderr)
        return 2

    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    else:
        print(
            f"verdict={report.verdict} pass@{report.k}={report.candidate_pass_at_k:.3f} "
            f"pass^{report.k}={report.candidate_pass_pow_k:.3f} p={report.z_test.p_value:.4f}"
        )
    return 0 if report.verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
