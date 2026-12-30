"""Agent Eval Flakiness Wilson Scorer for statistical agent CI regression gating."""
from .core import (
    EvalGateReport,
    EvalScorerError,
    WilsonInterval,
    ZTestResult,
    compute_pass_at_k,
    compute_pass_pow_k,
    evaluate_ci_gate,
    evaluate_from_payload,
    two_proportion_z_test,
    wilson_confidence_interval,
)

__version__ = "0.1.0"
__all__ = [
    "EvalGateReport",
    "EvalScorerError",
    "WilsonInterval",
    "ZTestResult",
    "compute_pass_at_k",
    "compute_pass_pow_k",
    "evaluate_ci_gate",
    "evaluate_from_payload",
    "two_proportion_z_test",
    "wilson_confidence_interval",
]
