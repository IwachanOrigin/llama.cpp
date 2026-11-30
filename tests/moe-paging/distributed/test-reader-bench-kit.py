"""Validate the repeat schedule and compatibility of Reader trial analysis."""
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
KIT = runpy.run_path(str(HERE / "reader-bench-kit.py"))
ANALYSIS = runpy.run_path(str(HERE / "analyze-expert-reader-bench.py"))


class Repetitions(unittest.TestCase):
    def test_legacy_paced_wraparound(self):
        with tempfile.TemporaryDirectory() as output:
            path = Path(output) / "paced.json"
            data = dict(version=1, status="ok", errors=0, verified=False, requests=2,
                        requested_bytes=1048576, completed_bytes=1048576, wall_ns=1000000000,
                        mib_per_second=1, mode="shared", readers=1, queue_depth=1, workload="paced",
                        service_ns={"p50": 1, "p95": 2, "p99": 3}, latency_ns={"p95": 4},
                        queue_ns={"p95": 5, "max": 18446744073709406316, "mean": 1.8014398515800524e16})
            path.write_text(json.dumps(data))
            report = ANALYSIS["summarize"]([path])
            self.assertEqual(report["timing_anomalies"][0]["metric"], "queue_ns")
            self.assertNotIn("queue_ns_p95", report["results"][0])
            self.assertIn("Invalid legacy timing", ANALYSIS["markdown"](report))

    @unittest.skipUnless(os.environ.get("READER_BENCH_EXE") and os.environ.get("READER_BENCH_MANIFEST"),
                         "set READER_BENCH_EXE and READER_BENCH_MANIFEST for executable regression")
    def test_paced_timestamps(self):
        exe = os.environ["READER_BENCH_EXE"]
        manifest = json.loads(Path(os.environ["READER_BENCH_MANIFEST"]).read_text(encoding="utf-8"))
        with tempfile.TemporaryDirectory() as output:
            root = Path(output)
            path, result = root / "manifest.json", root / "result.json"
            offsets = [0, 0, 1000, 1500000, 1500000, 20000000]
            manifest["requests"] = [manifest["requests"][i] | {"relative_ns": 100 + offset}
                                    for i, offset in enumerate(offsets)]
            path.write_text(json.dumps(manifest), encoding="utf-8")
            for mode in ("shared", "independent"):
                subprocess.run([exe, "reader-bench", str(path), mode, "2", "paced", "0", "0", "uncontrolled",
                                "measure", str(result), "30000", str(len(offsets))], check=True, timeout=30)
                data = json.loads(result.read_text())
                self.assertEqual(data["paced_timing_version"], 2)
                self.assertEqual([r["scheduled_ns"] for r in data["detail"]], offsets)
                self.assertEqual(data["detail"][0]["enqueued_ns"], data["detail"][1]["enqueued_ns"])
                self.assertGreaterEqual(data["paced_max_same_enqueue_timestamp"], 2)
                report = ANALYSIS["summarize"]([result])
                self.assertFalse(report["timing_anomalies"])
                data["detail"][0]["enqueued_ns"] = -1
                result.write_text(json.dumps(data))
                with self.assertRaisesRegex(ValueError, "inconsistent Paced timestamps"):
                    ANALYSIS["summarize"]([result])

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
