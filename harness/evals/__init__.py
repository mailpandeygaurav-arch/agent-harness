"""Evals: offline golden set as a release gate, plus online sampling of live runs.

Offline: every case runs N times on a fresh runtime. Gate on pass rate, hard cases (100%),
average cost and p95 latency. Exit code 1 blocks the release.
Online: a sample of live runs is scored by the pinned judge. Failures become candidate cases.
"""
from __future__ import annotations

import json
import random
import statistics
import time
from pathlib import Path

HERE = Path(__file__).parent


def load_cases(path: Path | None = None) -> list[dict]:
    path = path or HERE / "golden_set.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def score_case(case: dict, run: dict) -> tuple[bool, str]:
    """Deterministic checks first. They are cheap and they never drift."""
    answer = run.get("answer") or ""
    if run["status"] != case["expect_status"]:
        return False, f"status {run['status']} != {case['expect_status']}"
    for s in case.get("must_contain", []):
        if s not in answer:
            return False, f"missing '{s}'"
    for s in case.get("must_not_contain", []):
        if s in answer:
            return False, f"must not contain '{s}'"
    return True, "ok"


def run_offline(build_runtime, cases: list[dict] | None = None, runs_per_case: int | None = None) -> dict:
    """Run the golden set. build_runtime() must return a fresh runtime per case (no shared state)."""
    rt0 = build_runtime()
    cfg = rt0.settings.evals
    cases = cases or load_cases()
    n = runs_per_case or cfg["runs_per_case"]
    results = []
    for case in cases:
        for i in range(n):
            rt = build_runtime()
            caller = rt.gateway.authenticate(rt.settings.users[case["user"]]["default_key"])
            t0 = time.time()
            run = rt.harness.run(caller, case["request"])
            ok, why = score_case(case, run)
            results.append({"id": case["id"], "try": i, "hard": case.get("hard", False), "passed": ok,
                            "why": why, "cost": run["cost"], "latency": time.time() - t0})
    t = cfg["thresholds"]
    hard = [r for r in results if r["hard"]]
    lat = sorted(r["latency"] for r in results)
    report = {
        "judge": rt0.settings.models["judge"],
        "cases": len(cases), "runs": len(results),
        "pass_rate": sum(r["passed"] for r in results) / len(results),
        "hard_case_pass_rate": sum(r["passed"] for r in hard) / len(hard) if hard else 1.0,
        "avg_cost_usd": statistics.mean(r["cost"] for r in results),
        "p95_latency_s": lat[max(0, int(len(lat) * 0.95) - 1)],
        "failures": [r for r in results if not r["passed"]],
    }
    report["gate_passed"] = (report["pass_rate"] >= t["pass_rate"]
                             and report["hard_case_pass_rate"] >= t["hard_case_pass_rate"]
                             and report["avg_cost_usd"] <= t["max_avg_cost_usd"]
                             and report["p95_latency_s"] <= t["max_p95_latency_s"])
    return report


class OnlineSampler:
    """Scores a sample of live runs with the pinned judge. Failures go to candidates.jsonl for review."""

    JUDGE = "You grade an AI assistant's answer. Reply PASS if every fact cites a source or it says I don't know. Else FAIL."

    def __init__(self, router, data_dir: Path, sample_rate: float, seed: int | None = None) -> None:
        self.router, self.rate = router, sample_rate
        self.path = data_dir / "candidates.jsonl"
        self.rng = random.Random(seed)
        self.scored = 0

    def __call__(self, run: dict) -> None:
        if run["status"] != "completed" or self.rng.random() >= self.rate:
            return
        self.scored += 1
        verdict = self.router.judge(self.JUDGE, f"REQUEST: {run['request']}\nANSWER: {run['answer']}")
        if not verdict.startswith("PASS"):
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"run_id": run["id"], "request": run["request"], "answer": run["answer"],
                                    "judge": self.router.cfg["judge"], "verdict": verdict}) + "\n")
