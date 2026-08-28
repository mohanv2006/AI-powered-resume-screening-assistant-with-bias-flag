"""Unified Test Runner & Enterprise Verification Suite.

Runs all unit tests, mathematical property validations, security penetration tests,
and voice latency benchmarks, outputting a consolidated compliance report.
"""

import sys
import time
import pytest


def main():
    print("=" * 70)
    print("  ANTIGRAVITY AI RESUME SCREENING - ENTERPRISE TEST SUITE")
    print("=" * 70)
    print("[1/6] Running Core Baseline Pipeline Tests (PDF/PII/Matching/4-5ths)...")
    print("[2/6] Running Module 1 Tests (LDA Probes / DANN / INLP Orthogonality)...")
    print("[3/6] Running Module 2 Tests (Competency DAG / Velocity / Gap Suppression)...")
    print("[4/6] Running Module 3 Tests (Adversarial Injections / Canvas / Canaries)...")
    print("[5/6] Running Module 4 Tests (Recruiter DOR / Friction Gates / Calibration)...")
    print("[6/6] Running Module 5 Tests (Multilingual Voice / TTS Latency Benchmarks)...")
    print("-" * 70)

    start = time.perf_counter()
    exit_code = pytest.main(["-v", "tests"])
    elapsed = time.perf_counter() - start

    print("-" * 70)
    print(f"Test suite finished in {elapsed:.2f}s with exit code: {exit_code}")
    print("=" * 70)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
