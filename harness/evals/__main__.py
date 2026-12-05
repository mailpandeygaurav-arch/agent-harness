"""python -m harness.evals  -> runs the golden set, prints the report, exits 1 if the gate fails."""
import json
import sys
import tempfile
from pathlib import Path

from harness.runtime import build_runtime


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="harness-evals-"))
    counter = iter(range(10**6))
    report = run_offline(lambda: build_runtime(data_dir=tmp / str(next(counter))))
    print(json.dumps({k: v for k, v in report.items() if k != "failures"}, indent=2))
    for f in report["failures"]:
        print(f"FAIL {f['id']} (try {f['try']}): {f['why']}")
    print("GATE PASSED" if report["gate_passed"] else "GATE FAILED")
    return 0 if report["gate_passed"] else 1


from harness.evals import run_offline  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
