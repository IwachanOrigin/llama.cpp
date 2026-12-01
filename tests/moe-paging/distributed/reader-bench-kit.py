"""Package and run the standalone Windows Expert Reader benchmark."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SCRIPTS = ("reader-bench-kit.py", "prepare-expert-reader-bench.py",
           "analyze-expert-reader-bench.py", "analyze-expert-io.py")
STAGE_VALIDATION = ("run-stage-reader-validation.sh", "phase2b-12b2-overlapped-reader.md",
                    "phase2b-12b3a-request-concurrency.md",
                    "phase2b-12b3b-bounded-prefetch.md",
                    "phase2b-12b3c-intel-build.md", "phase2b-12b3c-intel-runs.md",
                    "analyze-stage-performance.py", "analyze-expert-prefetch-latency.py",
                    "simulate-pager-policies.py")
MATRIX = (("shared", 1), ("independent", 2), ("overlapped", 1), ("overlapped", 2),
          ("overlapped", 4), ("overlapped", 8), ("mapping", 1), ("mapping", 2))
LATENCY = (("shared", 1), ("independent", 1), ("overlapped", 1), ("mapping", 1))


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def schedule(cases, repeats):
    for trial in range(repeats):
        for position in range(len(cases)):
            yield trial + 1, cases[(position + trial) % len(cases)]


def pack(args):
    target = args.output.resolve()
    target.mkdir()
    exe = args.exe.resolve()
    included = {}
    roots = [exe.parent, *(p.resolve() for p in args.runtime_dir)]
    system = Path(os.environ.get("SystemRoot", "C:/Windows")) / "System32"

    def imports(path):
        return re.findall(r"DLL Name:\s*(\S+)", subprocess.check_output(
            [args.objdump, "-p", str(path)], text=True, errors="replace"))

    def include(path):
        key = path.name.lower()
        if key in included:
            return
        included[key] = path
        for name in imports(path):
            if Path(name).name != name:
                raise ValueError(f"unexpected PE import {name}")
            dependency = next((root / name for root in roots if (root / name).is_file()), None)
            if dependency:
                include(dependency)
            elif not name.lower().startswith(("api-ms-win-", "ext-ms-win-")) and not (system / name).is_file():
                raise ValueError(f"unresolved runtime DLL {name}")

    include(exe)
    paths = [(path, Path("bin") / path.name) for path in included.values()]
    paths.extend((HERE / name, Path("distributed") / name) for name in SCRIPTS)
    paths.append((HERE.parent / "analyze-expert-trace.py", Path("analyze-expert-trace.py")))
    metadata = {"version": 1, "revision": args.revision, "executable": f"bin/{exe.name}", "files": {}}
    if args.stage_build_cache:
        paths.extend((HERE / name, Path("distributed") / name) for name in STAGE_VALIDATION)
        metadata["stage_validation"] = True
        settings = args.stage_build_cache.read_text(encoding="utf-8").splitlines()
        metadata["build"] = dict(
            (line.split(":", 1)[0], line.split("=", 1)[1]) for line in settings
            if re.match(r"^(?:CMAKE_(?:BUILD_TYPE|SYSTEM_PROCESSOR|CXX_COMPILER)|BUILD_SHARED_LIBS|GGML_(?:NATIVE|CPU|BACKEND_DL|AVX\w*|FMA|F16C|SSE\w*|OPENMP)):[^=]+=", line))
    for source, relative in paths:
        dest = target / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, dest)
        metadata["files"][relative.as_posix()] = sha(dest)
    (target / "kit.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(target)


def preflight(root, exe=None):
    for path in [*(HERE / name for name in SCRIPTS), HERE.parent / "analyze-expert-trace.py"]:
        if not path.is_file():
            raise ValueError(f"missing kit dependency {path}")
    manifest = root / "kit.json"
    kit = None
    if manifest.is_file():
        kit = json.loads(manifest.read_text(encoding="utf-8"))
        if kit["version"] != 1:
            raise ValueError("unsupported kit manifest")
        if kit.get("stage_validation") and any(f"distributed/{name}" not in kit["files"] for name in STAGE_VALIDATION):
            raise ValueError("incomplete Stage validation manifest")
        for name, expected in kit["files"].items():
            path = (root / name).resolve()
            if not path.is_relative_to(root) or not path.is_file() or sha(path) != expected:
                raise ValueError(f"missing or changed kit file {name}")
        bundled = (root / kit["executable"]).resolve()
        if exe is not None and exe.resolve() != bundled:
            raise ValueError("executable differs from kit manifest")
        exe = bundled
    if exe is None or not exe.is_file():
        raise ValueError("provide an existing --exe outside a packaged kit")
    return exe.resolve(), kit


def run(args):
    exe, kit = preflight(HERE.parent, args.exe)
    if args.repeat < 1 or args.repeat > 100:
        raise ValueError("repeat must be in 1..100")
    if args.limit is not None and not 0 <= args.limit <= 200000:
        raise ValueError("invalid limit")
    role = {"PC-A": "coordinator", "PC-B": "worker"}[args.host]
    suite = args.suite
    mode = "latency" if suite == "latency" else "paced" if suite == "paced" else "throughput"
    cases = LATENCY if suite == "latency" else MATRIX if suite == "screen" else (
        ("shared", 1), ("overlapped", 1), ("overlapped", 2))
    limit = args.limit if args.limit is not None else {"screen": 0, "latency": 1024, "paced": 1024}[suite]
    if suite == "latency" and not limit:
        raise ValueError("latency requires a nonzero limit")
    warmup = limit if suite == "latency" else 0
    cache = "warm-subset" if warmup else "uncontrolled"
    out = args.out.resolve()
    out.mkdir(parents=True)
    manifest = out / "manifest.json"
    if args.manifest:
        shutil.copyfile(args.manifest, manifest)
    else:
        if not args.model or not args.trace:
            raise ValueError("provide --model and --trace, or an existing --manifest")
        command = [sys.executable, str(HERE / "prepare-expert-reader-bench.py"), "--gguf",
                   str(args.model.resolve()), "--run", str(args.trace.resolve()), "--role", role,
                   "--output", str(manifest)]
        with (out / "prepare.log").open("wb") as stream:
            subprocess.run(command, stdout=stream, stderr=subprocess.STDOUT, check=True)
    binary, workload_hash = sha(exe), sha(manifest)
    order = list(schedule(cases, args.repeat))
    (out / "run.json").write_text(json.dumps({"host": args.host, "role": role, "suite": suite,
        "executable_sha256": binary, "kit_revision": kit["revision"] if kit else None,
        "order": order}, indent=2), encoding="utf-8")
    env = os.environ | {"LLAMA_READER_BENCH_MEMORY_SAMPLE": "1" if args.sample_memory else "0"}
    failures = 0
    for sequence, (trial, (reader, count)) in enumerate(order, 1):
        prefix = f"{sequence:03}-{reader}-{count}"
        result = out / (prefix + ".result.json")
        cmd = [str(exe), "reader-bench", str(manifest), reader, str(count), mode, str(limit), str(warmup),
               cache, "measure", str(result), "30000"]
        if args.detail_limit:
            cmd.append(str(args.detail_limit))
        record = {"trial_version": 1, "host": args.host, "role": role, "sequence": sequence, "trial": trial,
                  "mode": reader, "readers": count, "workload": mode, "cache_state": cache,
                  "manifest_sha256": workload_hash, "executable_sha256": binary,
                  "memory_sampling_requested": args.sample_memory,
                  "command": cmd, "status": "running"}
        record_path = out / (prefix + ".trial.json")
        record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        try:
            with (out / (prefix + ".log")).open("wb") as stream:
                code = subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, env=env,
                                      timeout=args.timeout).returncode
            record["status"] = "ok" if code == 0 and result.is_file() else "failed"
            record["exit_code"] = code
        except (OSError, subprocess.TimeoutExpired, KeyboardInterrupt) as error:
            record["status"] = "failed"
            record["error"] = repr(error)
            if isinstance(error, KeyboardInterrupt):
                record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
                raise
        if record["status"] == "ok":
            record["result"] = result.name
        else:
            failures += 1
        record_path.write_text(json.dumps(record, indent=2), encoding="utf-8")
        print(f"{prefix}: {record['status']}", flush=True)
    return int(bool(failures))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    build = commands.add_parser("pack")
    build.add_argument("--exe", type=Path, required=True)
    build.add_argument("--runtime-dir", type=Path, action="append", default=[])
    build.add_argument("--objdump", default="objdump")
    build.add_argument("--revision", required=True)
    build.add_argument("--output", type=Path, required=True)
    build.add_argument("--stage-build-cache", type=Path, help="package Stage validation files and relevant CMake cache settings")
    build.set_defaults(handler=pack)
    test = commands.add_parser("preflight")
    test.add_argument("--exe", type=Path)
    test.set_defaults(handler=lambda args: print(preflight(HERE.parent, args.exe)[0]))
    runner = commands.add_parser("run")
    runner.add_argument("--host", choices=("PC-A", "PC-B"), required=True)
    runner.add_argument("--exe", type=Path)
    runner.add_argument("--model", type=Path)
    runner.add_argument("--trace", type=Path)
    runner.add_argument("--manifest", type=Path)
    runner.add_argument("--out", type=Path, required=True)
    runner.add_argument("--suite", choices=("screen", "latency", "paced"), required=True)
    runner.add_argument("--repeat", type=int, default=5)
    runner.add_argument("--limit", type=int)
    runner.add_argument("--detail-limit", type=int, choices=range(0, 200001), metavar="0..200000", default=0)
    runner.add_argument("--timeout", type=int, default=1200)
    runner.add_argument("--sample-memory", action="store_true")
    runner.set_defaults(handler=run)
    args = parser.parse_args()
    try:
        return args.handler(args)
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        parser.exit(1, f"Reader kit failed: {error}\n")


if __name__ == "__main__":
    sys.exit(main())
