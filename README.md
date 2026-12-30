# Agent Eval Flakiness Wilson Scorer ⚡

<p align="center">
  <img src="assets/architecture.svg" alt="Agent Eval Flakiness Wilson Scorer Architecture" width="100%">
</p>

<p align="center">
  <a href="https://github.com/ejajmahmud/agent-eval-flakiness-wilson-scorer/releases"><img src="https://img.shields.io/github/v/release/ejajmahmud/agent-eval-flakiness-wilson-scorer?color=blue&label=version" alt="GitHub release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-blue.svg" alt="License: MIT"></a>
  <a href="https://www.python.org/"><img src="https://img.shields.io/badge/python-3.9+-3776AB.svg?style=flat&logo=python&logoColor=white" alt="Python 3.9+"></a>
  <a href="https://github.com/ejajmahmud/agent-eval-flakiness-wilson-scorer/actions"><img src="https://img.shields.io/badge/tests-passing-brightgreen.svg" alt="Tests"></a>
</p>

**Agent Eval Flakiness Wilson Scorer** is a production-ready developer tool and connector: Computes pass@k, pass^k consistency, 95% Wilson score confidence intervals, and two-proportion z-tests for agent CI gating.

---

## 🚀 Problem Statement

Single-run agent benchmarks hide stochastic flakiness and ship regressions whenever sample sizes are small or pass@k optimism masks low pass^k reliability.

---

## ⚡ Architecture Flow

```mermaid
flowchart LR
    Trials["Baseline & Candidate Trial Counts"] --> Pass["pass@k & pass^k Metrics"]
    Trials --> Wilson["Wilson 95% Score CI"]
    Trials --> ZTest["Two-Proportion Z-Test (p-value)"]
    Pass --> Gate["CI Regression Gate Verdict"]
    Wilson --> Gate
    ZTest --> Gate
```

---

## 📊 Performance Benchmarks

| Metric | Naive Single-Run % | Wald Normal CI | Flakiness Wilson Scorer | Improvement |
|---|---|---|---|---|
| Boundary Stability (p=1.0) | Zero variance illusion | Collapses to `[1.0, 1.0]` | Non-zero Wilson lower bound | **Accurate small-N bounds** |
| Stochastic Reliability | Masks 60% flaky pass | Ignores multi-attempt gap | Pairs `pass@k` with `pass^k` | **Exposes flaky prompts** |
| Regression Gate Precision | High false-positive churn | Uncalibrated | Statistically gated via z-test | **Noise-resistant CI gate** |

---

## 🛠️ Installation & Quickstart

```bash
pip install agent_eval_flakiness_wilson_scorer
```

### Python API

```python
from agent_eval_flakiness_wilson_scorer import (
    compute_pass_at_k,
    compute_pass_pow_k,
    evaluate_ci_gate,
    wilson_confidence_interval,
)

print(round(compute_pass_at_k(n=10, c=8, k=3), 4), round(compute_pass_pow_k(n=10, c=8, k=3), 4))
ci = wilson_confidence_interval(successes=18, total=20)
report = evaluate_ci_gate(baseline=(18, 20), candidate=(11, 20), k=3)
print(ci.lower, ci.upper, report.verdict, round(report.z_test.p_value, 4))
```

### CLI Usage

```bash
agent-eval-flakiness-wilson-scorer --help
```

---

## 📄 License

MIT License © 2026 Ejaj Mahmud
