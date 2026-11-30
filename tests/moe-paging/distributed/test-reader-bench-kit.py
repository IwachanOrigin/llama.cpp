"""Validate the repeat schedule and compatibility of Reader trial analysis."""
import json
from pathlib import Path
import runpy
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
KIT = runpy.run_path(str(HERE / "reader-bench-kit.py"))
ANALYSIS = runpy.run_path(str(HERE / "analyze-expert-reader-bench.py"))


class Repetitions(unittest.TestCase):
    def test_schedule(self):
        cases = KIT["MATRIX"]
        plan = list(KIT["schedule"](cases, 5))
        self.assertEqual(plan, list(KIT["schedule"](cases, 5)))
        self.assertEqual(len(plan), 40)
        self.assertEqual(plan[len(cases)], (2, cases[1]))
        for i in range(5):
            self.assertCountEqual([c for t, c in plan if t == i + 1], cases)

    def test_result_groups_and_failures(self):
        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            old = {"version": 1, "status": "ok", "errors": 0, "verified": False,
                   "manifest_sha256": "abc", "requests": 2, "requested_bytes": 1048576,
                   "completed_bytes": 1048576, "wall_ns": 1000000000, "mib_per_second": 1,
                   "mode": "shared", "readers": 1, "queue_depth": 1, "workload": "throughput",
                   "cache_state": "uncontrolled", "service_ns": {"p50": 1, "p95": 2, "p99": 3},
                   "latency_ns": {"p95": 4}}
            result = root / "result.json"
            result.write_text(json.dumps(old))
            self.assertEqual(ANALYSIS["summarize"]([result])["results"][0]["trials"], 1)
            result.write_text(json.dumps(old | {"memory_sampling_requested": False}))
            cases = []
            base = {"trial_version": 1, "host": "PC-A", "role": "coordinator", "mode": "shared",
                    "readers": 1, "workload": "throughput", "cache_state": "uncontrolled",
                    "manifest_sha256": "abc", "executable_sha256": "xyz", "memory_sampling_requested": False}
            variants = ({"status": "ok", "result": result.name, "exit_code": 0},
                        {"status": "failed", "exit_code": 1},
                        {"status": "running", "cache_state": "warm-subset", "workload": "latency"})
            for i, variant in enumerate(variants):
                path = root / f"{i}.trial.json"
                path.write_text(json.dumps(base | {"sequence": i + 1} | variant))
                cases.append(path)
            groups = ANALYSIS["summarize_repetitions"](cases)["groups"]
            self.assertEqual([g["report"]["results"][0]["failed_trials"] for g in groups], [1, 1])
            self.assertEqual([g["report"]["results"][0]["trials"] for g in groups], [1, 0])
            with self.assertRaises(ValueError):
                ANALYSIS["summarize_repetitions"]([cases[0], cases[0]])
            result.unlink()
            with self.assertRaises(OSError):
                ANALYSIS["summarize_repetitions"]([cases[0]])


if __name__ == "__main__":
    unittest.main()
