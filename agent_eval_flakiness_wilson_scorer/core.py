"""Statistical pass@k, pass^k, Wilson score CI, and z-test evaluator for agent CI."""
import math
from dataclasses import dataclass
from typing import Any, Dict, Tuple


Z_90 = 1.6448536269514722
Z_95 = 1.959963984540054
Z_99 = 2.5758293035489004


class EvalScorerError(ValueError):
    """Raised when evaluation trial counts or statistical parameters are invalid."""


@dataclass(frozen=True)
class WilsonInterval:
    """Wilson score confidence interval for a binomial proportion."""

    successes: int
    total: int
    proportion: float
    lower: float
    upper: float
    z: float

    def to_dict(self) -> Dict[str, Any]:
        return {
            "successes": self.successes,
            "total": self.total,
            "proportion": round(self.proportion, 6),
            "lower": round(self.lower, 6),
            "upper": round(self.upper, 6),
            "z": round(self.z, 6),
        }


@dataclass(frozen=True)
class ZTestResult:
    """Two-proportion pooled z-test comparing candidate vs baseline pass rate."""

    baseline_rate: float
    candidate_rate: float
    delta: float
    z_score: float
    p_value: float
    significant_at_alpha: bool

    def to_dict(self) -> Dict[str, Any]:
        return {
            "baseline_rate": round(self.baseline_rate, 6),
            "candidate_rate": round(self.candidate_rate, 6),
            "delta": round(self.delta, 6),
            "z_score": round(self.z_score, 6),
            "p_value": round(self.p_value, 6),
            "significant_at_alpha": self.significant_at_alpha,
        }


@dataclass(frozen=True)
class EvalGateReport:
    """Full statistical regression and flakiness gate report."""

    verdict: str
    k: int
    baseline_pass_at_k: float
    candidate_pass_at_k: float
    baseline_pass_pow_k: float
    candidate_pass_pow_k: float
    flakiness_gap: float
    baseline_ci: WilsonInterval
    candidate_ci: WilsonInterval
    z_test: ZTestResult
    reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "verdict": self.verdict,
            "k": self.k,
            "baseline_pass_at_k": round(self.baseline_pass_at_k, 6),
            "candidate_pass_at_k": round(self.candidate_pass_at_k, 6),
            "baseline_pass_pow_k": round(self.baseline_pass_pow_k, 6),
            "candidate_pass_pow_k": round(self.candidate_pass_pow_k, 6),
            "flakiness_gap": round(self.flakiness_gap, 6),
            "baseline_ci": self.baseline_ci.to_dict(),
            "candidate_ci": self.candidate_ci.to_dict(),
            "z_test": self.z_test.to_dict(),
            "reasons": list(self.reasons),
        }


def _validate_counts(successes: int, total: int, label: str = "trials") -> None:
    if total < 1:
        raise EvalScorerError(f"{label} total must be >= 1")
    if successes < 0 or successes > total:
        raise EvalScorerError(f"{label} successes ({successes}) must be in [0, {total}]")


def compute_pass_at_k(n: int, c: int, k: int) -> float:
    """Unbiased pass@k estimator: 1 - C(n - c, k) / C(n, k)."""
    _validate_counts(c, n, "pass@k")
    if k < 1 or k > n:
        raise EvalScorerError(f"k ({k}) must be in [1, n={n}]")
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / float(math.comb(n, k)))


def compute_pass_pow_k(n: int, c: int, k: int) -> float:
    """Consistency pass^k metric: probability all k independent trials pass."""
    _validate_counts(c, n, "pass^k")
    if k < 1:
        raise EvalScorerError("k must be >= 1")
    p = c / float(n)
    return p ** k


def wilson_confidence_interval(successes: int, total: int, z: float = Z_95) -> WilsonInterval:
    """Compute exact Wilson score confidence interval for binomial success rate."""
    _validate_counts(successes, total, "Wilson CI")
    if z <= 0:
        raise EvalScorerError("z must be > 0")
    n = float(total)
    p = successes / n
    z2 = z * z
    denom = 1.0 + z2 / n
    center = (p + z2 / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * n)) / n)) / denom
    return WilsonInterval(
        successes=successes,
        total=total,
        proportion=p,
        lower=max(0.0, center - half),
        upper=min(1.0, center + half),
        z=z,
    )


def two_proportion_z_test(
    succ_baseline: int,
    n_baseline: int,
    succ_candidate: int,
    n_candidate: int,
    alpha: float = 0.05,
) -> ZTestResult:
    """Two-proportion pooled z-test with exact two-sided erfc p-value."""
    _validate_counts(succ_baseline, n_baseline, "baseline")
    _validate_counts(succ_candidate, n_candidate, "candidate")
    if not (0.0 < alpha < 1.0):
        raise EvalScorerError("alpha must be in (0.0, 1.0)")

    p1 = succ_baseline / float(n_baseline)
    p2 = succ_candidate / float(n_candidate)
    pooled = (succ_baseline + succ_candidate) / float(n_baseline + n_candidate)
    se = math.sqrt(pooled * (1.0 - pooled) * (1.0 / n_baseline + 1.0 / n_candidate))
    if se == 0.0:
        z_score = 0.0
        p_val = 1.0
    else:
        z_score = (p2 - p1) / se
        p_val = math.erfc(abs(z_score) / math.sqrt(2.0))

    return ZTestResult(
        baseline_rate=p1,
        candidate_rate=p2,
        delta=p2 - p1,
        z_score=z_score,
        p_value=p_val,
        significant_at_alpha=p_val < alpha,
    )


def evaluate_ci_gate(
    baseline: Tuple[int, int],
    candidate: Tuple[int, int],
    k: int = 3,
    alpha: float = 0.05,
    min_pass_pow_k: float = 0.50,
    max_regression: float = 0.05,
) -> EvalGateReport:
    """Evaluate candidate vs baseline agent eval trials for regression and flakiness."""
    b_succ, b_n = baseline
    c_succ, c_n = candidate
    _validate_counts(b_succ, b_n, "baseline")
    _validate_counts(c_succ, c_n, "candidate")
    if not (0.0 <= min_pass_pow_k <= 1.0):
        raise EvalScorerError("min_pass_pow_k must be in [0.0, 1.0]")
    if not (0.0 <= max_regression <= 1.0):
        raise EvalScorerError("max_regression must be in [0.0, 1.0]")

    b_pak = compute_pass_at_k(b_n, b_succ, k)
    c_pak = compute_pass_at_k(c_n, c_succ, k)
    b_pow = compute_pass_pow_k(b_n, b_succ, k)
    c_pow = compute_pass_pow_k(c_n, c_succ, k)
    flakiness_gap = c_pak - c_pow

    b_ci = wilson_confidence_interval(b_succ, b_n, z=Z_95)
    c_ci = wilson_confidence_interval(c_succ, c_n, z=Z_95)
    z_res = two_proportion_z_test(b_succ, b_n, c_succ, c_n, alpha=alpha)

    reasons = []
    verdict = "PASS"
    drop = b_ci.proportion - c_ci.proportion
    if drop > max_regression and z_res.significant_at_alpha:
        verdict = "FAIL_REGRESSION"
        reasons.append(
            f"Statistically significant regression: candidate={c_ci.proportion:.1%} vs baseline={b_ci.proportion:.1%} (p={z_res.p_value:.4f})"
        )
    elif c_pow < min_pass_pow_k:
        verdict = "FAIL_FLAKY"
        reasons.append(
            f"Candidate pass^{k}={c_pow:.3f} below consistency floor {min_pass_pow_k:.3f}"
        )
    elif drop > max_regression and not z_res.significant_at_alpha:
        verdict = "INCONCLUSIVE"
        reasons.append(
            f"Observed drop ({drop:.1%}) exceeds threshold but p={z_res.p_value:.4f} >= alpha={alpha}; increase trial count"
        )
    else:
        reasons.append("Candidate meets consistency floor with no significant regression")

    return EvalGateReport(
        verdict=verdict,
        k=k,
        baseline_pass_at_k=b_pak,
        candidate_pass_at_k=c_pak,
        baseline_pass_pow_k=b_pow,
        candidate_pass_pow_k=c_pow,
        flakiness_gap=flakiness_gap,
        baseline_ci=b_ci,
        candidate_ci=c_ci,
        z_test=z_res,
        reasons=tuple(reasons),
    )


def evaluate_from_payload(payload: Dict[str, Any]) -> EvalGateReport:
    """Evaluate a CI gate report from a JSON-serializable payload dict."""
    if not isinstance(payload, dict):
        raise EvalScorerError("Payload must be a JSON object")
    b = payload.get("baseline")
    c = payload.get("candidate")
    if not isinstance(b, dict) or not isinstance(c, dict):
        raise EvalScorerError("Payload requires 'baseline' and 'candidate' objects with 'successes' and 'total'")
    return evaluate_ci_gate(
        baseline=(int(b["successes"]), int(b["total"])),
        candidate=(int(c["successes"]), int(c["total"])),
        k=int(payload.get("k", 3)),
        alpha=float(payload.get("alpha", 0.05)),
        min_pass_pow_k=float(payload.get("min_pass_pow_k", 0.50)),
        max_regression=float(payload.get("max_regression", 0.05)),
    )
