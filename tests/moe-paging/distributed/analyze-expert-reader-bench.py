"""Summarize comparable, successful Expert Reader benchmark repetitions."""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import statistics


def summarize(paths):
    trials = defaultdict(list)
    timing_anomalies = []
    comparison = None
    for path in paths:
        data = json.loads(path.read_text(encoding="utf-8"))
        if (data["version"] != 1 or data["status"] != "ok" or data["errors"] or
                data["requested_bytes"] != data["completed_bytes"] or data["requests"] <= 0 or
                data["wall_ns"] <= 0 or data["verified"] or
                not math.isclose(data["mib_per_second"], data["completed_bytes"] * 1e9 / data["wall_ns"] / 1048576)):
            raise ValueError(f"{path}: expected successful, unverified performance measurement")
        key = tuple(data.get(k) for k in ("manifest_sha256", "requests", "requested_bytes", "cache_state",
                                         "warmup_requests", "workload", "revision", "os", "binary_arch",
                                         "windows_native_architecture", "windows_native_machine", "timeout_ms", "memory_sampling_requested",
                                         "paced_timing_version"))
        if comparison is not None and key != comparison:
            raise ValueError(f"{path}: incompatible trace, request count or execution conditions")
        comparison = key
        stats = dict(wall_ns=data["wall_ns"], throughput=data["mib_per_second"],
                     p50=data["service_ns"]["p50"], p95=data["service_ns"]["p95"], p99=data["service_ns"]["p99"],
                     latency_p95=data["latency_ns"]["p95"],
                     peak_ws=data.get("process_memory", {}).get("peak_working_set_bytes"),
                     private_commit=data.get("process_memory", {}).get("private_commit_bytes"))
        if data.get("paced_timing_version") == 2:
            for sample in data.get("detail", []):
                scheduled, enqueued, started, finished = (sample[k] for k in
                    ("scheduled_ns", "enqueued_ns", "started_ns", "finished_ns"))
                if (not 0 <= scheduled <= enqueued <= started <= finished <= data["wall_ns"] or
                        sample["issuance_delay_ns"] != enqueued - scheduled or
                        sample["queue_ns"] != started - enqueued or sample["service_ns"] != finished - started or
                        sample["latency_ns"] != finished - scheduled):
                    raise ValueError(f"{path}: inconsistent Paced timestamps for request {sample['index']}")
        for field in ("service_ns", "latency_ns", "queue_ns", "issuance_delay_ns"):
            distribution = data.get(field)
            if distribution is None:
                if data.get("paced_timing_version") == 2:
                    raise ValueError(f"{path}: missing {field}")
                continue
            if data.get("paced_timing_version") == 2 and not {"p50", "p95", "p99", "max"} <= distribution.keys():
                raise ValueError(f"{path}: incomplete {field} timing distribution")
            invalid = {k: v for k, v in distribution.items() if k != "stddev" and
                       (not math.isfinite(v) or not 0 <= v <= data["wall_ns"])}
            if invalid:
                if data.get("paced_timing_version") == 2:
                    raise ValueError(f"{path}: invalid corrected timing in {field}: {invalid}")
                timing_anomalies.append(dict(path=str(path), metric=field, invalid=invalid, wall_ns=data["wall_ns"]))
                if field == "service_ns":
                    for key in ("p50", "p95", "p99"):
                        stats[key] = None
                if field == "latency_ns":
                    stats["latency_p95"] = None
                continue
            for percentile in ("p50", "p95", "p99"):
                if field != "service_ns" and percentile in distribution:
                    stats[f"{field}_{percentile}"] = distribution[percentile]
        diagnostics = data.get("system_memory") or {}
        for key in ("min_available_physical_bytes", "page_fault_delta"):
            stats[key] = diagnostics.get(key)
        for key in ("cpu_ns_per_request", "cpu_ns_per_byte", "effective_service_concurrency", "requests_per_second",
                    "paced_enqueue_timestamp_groups", "paced_max_same_enqueue_timestamp"):
            stats[key] = data.get(key)
        cpu = data.get("cpu")
        if isinstance(cpu, dict):
            stats.update(user_cpu_ns=cpu["user_ns"], kernel_cpu_ns=cpu["kernel_ns"])
        trials[(data["mode"], data["readers"], data["queue_depth"])].append(stats)
    output = []
    for (mode, readers, depth), rows in sorted(trials.items()):
        values = {}
        for key in sorted(set().union(*(row.keys() for row in rows))):
            samples = [row[key] for row in rows if row.get(key) is not None]
            values[key] = (dict(median=statistics.median(samples), min=min(samples), max=max(samples),
                                measured=len(samples), mean=statistics.mean(samples),
                                stddev=statistics.pstdev(samples),
                                cv=statistics.pstdev(samples) / statistics.mean(samples) if statistics.mean(samples) else None)
                           if samples else None)
        output.append(dict(mode=mode, readers=readers, queue_depth=depth, trials=len(rows), **values))
    benchmarks = {(r["mode"], r["readers"]): r["throughput"]["median"] for r in output}
    for row in output:
        for key, mode in (("ratio_to_shared_1", ("shared", 1)), ("ratio_to_overlapped_2", ("overlapped", 2))):
            row[key] = row["throughput"]["median"] / benchmarks[mode] if mode in benchmarks else None
    return {"conditions": comparison, "results": output, "timing_anomalies": timing_anomalies}


def summarize_repetitions(paths):
    groups = defaultdict(lambda: {"results": [], "failures": [], "seen": set()})
    keys = ("host", "role", "workload", "cache_state", "manifest_sha256", "executable_sha256", "memory_sampling_requested")
    for path in paths:
        record = json.loads(path.read_text(encoding="utf-8"))
        if record["trial_version"] != 1 or record["status"] not in ("ok", "failed", "running"):
            raise ValueError(f"{path}: invalid trial record")
        conditions = tuple(record[key] for key in keys)
        group = groups[conditions]
        trial_key = (path.parent.resolve(), record["sequence"])
        if trial_key in group["seen"]:
            raise ValueError(f"{path}: duplicate trial")
        group["seen"].add(trial_key)
        if record["status"] != "ok":
            group["failures"].append({**record, "path": str(path)})
            continue
        name = record["result"]
        if Path(name).name != name or record["exit_code"] != 0:
            raise ValueError(f"{path}: invalid successful result reference")
        result = path.with_name(name)
        data = json.loads(result.read_text(encoding="utf-8"))
        if any(record[key] != data[key] for key in ("mode", "readers", "workload", "cache_state", "manifest_sha256",
                                                    "memory_sampling_requested")):
            raise ValueError(f"{path}: result does not match the trial")
        group["results"].append(result)
    output = []
    for condition, group in groups.items():
        report = summarize(group["results"])
        counts = defaultdict(int)
        for error in group["failures"]:
            counts[(error["mode"], error["readers"])] += 1
        for row in report["results"]:
            row["failed_trials"] = counts.pop((row["mode"], row["readers"]), 0)
        for (mode, readers), count in counts.items():
            report["results"].append({"mode": mode, "readers": readers, "trials": 0, "failed_trials": count})
        output.append({"group": dict(zip(keys, condition)), "report": report, "failures": group["failures"]})
    return {"groups": output}


def markdown(result):
    if "groups" in result:
        return "\n".join(f"## {g['group']['host']} / {g['group']['workload']} / {g['group']['cache_state']}\n\n"
                          + markdown(g["report"]) for g in result["groups"])
    lines = ["| Mode | Readers | Valid / failed | MiB/s p50 | Service p50 / p95 / p99 (us) | Peak WS (MiB) |",
             "|---|---:|---:|---:|---:|---:|"]
    for r in result["results"]:
        trial_count = f"{r['trials']} / {r.get('failed_trials', 0)}"
        if not r["trials"]:
            lines.append(f"| {r['mode']} | {r['readers']} | {trial_count} | - | - | - |")
            continue
        us = " / ".join(f"{r[k]['median']/1000:.2f}" if r[k] else "-" for k in ("p50", "p95", "p99"))
        ws = "-" if r["peak_ws"] is None else f"{r['peak_ws']['median']/1048576:.1f}"
        lines.append(f"| {r['mode']} | {r['readers']} | {trial_count} | {r['throughput']['median']:.1f} | {us} | {ws} |")
    if any(r.get("issuance_delay_ns_p99") for r in result["results"]):
        lines += ["", "| Mode | Readers | Issuance / Queue / End-to-end p99 (us) |", "|---|---:|---:|"]
        for r in result["results"]:
            if r.get("issuance_delay_ns_p99"):
                us = " / ".join(f"{r[k]['median']/1000:.2f}" for k in
                                ("issuance_delay_ns_p99", "queue_ns_p99", "latency_ns_p99"))
                lines.append(f"| {r['mode']} | {r['readers']} | {us} |")
    for anomaly in result["timing_anomalies"]:
        lines.append(f"\n- Invalid legacy timing: {anomaly['path']} {anomaly['metric']} "
                     f"{anomaly['invalid']} (wall_ns={anomaly['wall_ns']}). Distribution omitted.")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+")
    parser.add_argument("--repetitions", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        report = (summarize_repetitions if args.repetitions else summarize)(args.trials)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        args.output.with_suffix(".md").write_text(markdown(report), encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as error:
        parser.exit(1, f"Reader analysis failed: {error}\n")


if __name__ == "__main__":
    main()
