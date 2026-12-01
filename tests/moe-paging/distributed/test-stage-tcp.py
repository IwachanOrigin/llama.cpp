"""Run isolated baseline and two-process TCP tests against the paging fixture."""
from contextlib import contextmanager
import hashlib
import csv
import json
import os
import runpy
import shutil
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import queue
import re
import socket
import struct
import subprocess
import sys
from tempfile import TemporaryDirectory
from threading import Thread

MAGIC = 0x53454F4D
HEADER = struct.Struct("<6I")


def verify(condition, message):
    if not condition:
        raise RuntimeError(message)


def compare_floats(reference, actual, count):
    left, right = reference.read_bytes(), actual.read_bytes()
    verify(len(left) == len(right) == 4 * count, f"unexpected output length: {actual}")
    if left != right:
        a, b = struct.unpack(f"<{count}f", left), struct.unpack(f"<{count}f", right)
        pairs = list(zip(a, b))
        first = next(i for i in range(count) if left[4*i:4*i+4] != right[4*i:4*i+4])
        raise RuntimeError(f"{actual}: first={first}, max_abs={max(abs(x-y) for x,y in pairs)}, "
                           f"max_rel={max(abs(x-y)/max(abs(x), 1e-30) for x,y in pairs)}")


def identity(model):
    shards = [model]
    if model.name.endswith("-00001-of-00002.gguf"):
        shards.append(model.with_name(model.name.replace("-00001-", "-00002-")))
    digest = hashlib.sha256()
    for shard in shards:
        digest.update(shard.stat().st_size.to_bytes(8, "little"))
        with shard.open("rb") as source:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def command(exe, role, model, port, io, target, label, fault=None):
    args = [exe, role, str(model), "1", "2", str(port), io, str(target), label]
    return args if fault is None else args + [fault]


def run(args, log, expected=0, env=None):
    with log.open("wb") as out:
        result = subprocess.run(args, stdout=out, stderr=subprocess.STDOUT, timeout=25, env=env)
    text = log.read_text(errors="replace")
    verify(result.returncode == expected, f"{args[1]} exited {result.returncode}\n{text[-4000:]}")
    return text


@contextmanager
def start_worker(exe, model, io, prefix, label, fault=None, extra=()):
    logfile = prefix.with_suffix(".log")
    with logfile.open("wb") as log:
        child = subprocess.Popen(command(exe, "worker", model, 0, io, prefix, label, fault) + list(extra),
                                 stdout=subprocess.PIPE, stderr=log, text=True)
        result = queue.Queue()
        reader = Thread(target=lambda: result.put(child.stdout.readline()), daemon=True)
        reader.start()
        try:
            ready = result.get(timeout=15)
            verify(ready.startswith("READY "), f"Worker did not report READY (exit={child.poll()})")
            yield child, int(ready.split()[1]), logfile
        finally:
            if child.poll() is None:
                child.kill()
            child.wait(timeout=5)
            reader.join(timeout=2)
            child.stdout.close()


def distributed(exe, model, io, root, label, extra=()):
    baseline, front, back = [root / role for role in ("baseline", "front", "back")]
    run(command(exe, "baseline", model, 0, io, baseline, label) + list(extra), root / "baseline.log")
    with start_worker(exe, model, io, back, label, extra=extra) as (child, port, log):
        with (root / "front.log").open("wb") as out:
            coordinator = subprocess.Popen(command(exe, "coordinator", model, port, io, front, label) + list(extra),
                                           stdout=out, stderr=subprocess.STDOUT)
            verify(coordinator.pid != child.pid, "worker and coordinator must be distinct processes")
            try:
                code = coordinator.wait(timeout=25)
            finally:
                if coordinator.poll() is None:
                    coordinator.kill()
                    coordinator.wait(timeout=5)
        a = (root / "front.log").read_text(errors="replace")
        verify(code == 0, a[-4000:])
        verify(child.wait(timeout=15) == 0, log.read_text(errors="replace")[-4000:])
        b = log.read_text(errors="replace")
        print(f"{root.name}: coordinator PID={coordinator.pid}, worker PID={child.pid}")
    compare_floats(baseline.with_suffix(".boundary"), front.with_suffix(".boundary"), 5 * 512)
    compare_floats(baseline.with_suffix(".logits"), front.with_suffix(".logits"), 5 * 128)
    for layer, stage in enumerate((front, back)):
        name = f".ffn_moe_topk-{layer}"
        expected = Path(str(baseline) + name).read_bytes()
        verify(len(expected) == 5 * 2 * 4 and expected == Path(str(stage) + name).read_bytes(),
               f"Expert IDs differ at layer {layer}")
        verify(not Path(str(stage) + f".ffn_moe_topk-{1-layer}").exists(), "unexpected expert graph")
    counters = []
    for layer, text in enumerate((a, b)):
        verify(re.findall(r"compute position=(\d+) tokens=(\d+)", text) ==
               [("0", "3"), ("3", "1"), ("4", "1")], "invalid position sequence")
        owned = re.findall(r"^tensor blk\.(\d+)\.", text, re.MULTILINE)
        verify(owned and set(owned) == {str(layer)}, "unexpected tensor inventory")
        verify("experts=3 expert_bytes=53477376" in text and "kv=262144" in text and
               re.search(r"pinned=0 reads=[1-9]", text) and "\nCLOSED" in text, "invalid Stage metrics")
        totals = re.search(r"wire sent=(\d+) received=(\d+)", text)
        verify(totals is not None, "missing transport counters")
        counters.append((int(totals[1]), int(totals[2])))
        for line in text.splitlines():
            if re.match(r"(stage \[|wire |working_set=|roundtrip |compute position=)", line):
                print(f"  stage {layer} {line}")
    verify(counters[0] == counters[1][::-1], "send/receive counters disagree")
    print(f"  {sum(counters[0])/5:.1f} socket bytes per token including handshake and close")


def frame(kind, sid=0, rid=0, body=b"", version=1, length=None):
    return HEADER.pack(MAGIC, version, kind, len(body) if length is None else length, sid, rid) + body


def receive(peer, count):
    data = bytearray()
    while len(data) != count:
        new = peer.recv(count - len(data))
        verify(new, "peer closed while reading test response")
        data.extend(new)
    return bytes(data)


def read_frame(peer, expected_version=1):
    magic, version, kind, size, sid, rid = HEADER.unpack(receive(peer, HEADER.size))
    verify(magic == MAGIC and version == expected_version and size <= (16 << 20), "bad response framing")
    return kind, sid, rid, receive(peer, size)


def execute_payload(hidden=512, position=0):
    return struct.pack("<5I", 1, hidden, 0, 1, position) + struct.pack("<512f", *([0.01] * 512))


def reject_raw(exe, model, root, label, reason, action):
    with start_worker(exe, model, "mmap", root / action, label) as (child, port, log):
        with socket.create_connection(("127.0.0.1", port), timeout=5) as peer:
            if action == "idle":
                peer.settimeout(15)
                peer.sendall(frame(1)[:3])
            elif action == "version":
                peer.sendall(frame(1, version=42))
            elif action == "oversize":
                peer.sendall(frame(1, length=(16 << 20) + 1))
            else:
                candidate = ("0" * 64 if label != "0" * 64 else "1" * 64) if action == "model" else label
                meta = struct.pack("<11I", 1, 2, 1, 1, 2, 512, 128, 1, 256, 8, len(candidate)) + candidate.encode("ascii")
                peer.sendall(frame(1, body=meta))
                if action != "model":
                    verify(read_frame(peer) == (1, 0, 0, meta), "HELLO failed")
                    peer.sendall(frame(2))
                    kind, sid, rid, body = read_frame(peer)
                    verify(kind == 7 and sid != 0 and rid == 0 and body == b"", "session OPEN failed")
                    if action == "duplicate":
                        peer.sendall(frame(3, sid, 1, execute_payload()))
                        verify(read_frame(peer)[0] == 4, "first request failed")
                    payload = execute_payload(hidden=511 if action == "hidden" else 512,
                                              position=3 if action == "position" else 0)
                    if action == "partial":
                        peer.sendall(frame(3, sid, 1, payload)[:-32])
                        peer.shutdown(socket.SHUT_WR)
                    elif action == "unexpected":
                        peer.sendall(frame(4, sid, 1))
                    else:
                        wrong_sid = (sid ^ 1) if action == "session" else sid
                        peer.sendall(frame(3, wrong_sid, 1, payload))
            kind, _, _, detail = read_frame(peer)
            verify(kind == 6 and reason.encode() in detail, f"{action}: unexpected rejection {detail!r}")
        verify(child.wait(timeout=15) != 0, "malformed request succeeded")
        text = log.read_text(errors="replace")
        verify(text.count("compute position=") == (1 if action == "duplicate" else 0) and "FAILED:" in text,
               f"unexpected execution in {action}")
        print(f"rejected {action}")


def faults(exe, model, root, label):
    for reason, scenario in (
        ("unsupported protocol version", "version"), ("invalid frame length", "oversize"),
        ("metadata mismatch", "model"), ("invalid hidden size", "hidden"),
        ("unexpected token position", "position"), ("session or request", "duplicate"),
        ("session or request", "session"), ("unexpected message", "unexpected"),
        ("peer closed during frame", "partial"), ("TCP timeout", "idle"),
    ):
        reject_raw(exe, model, root, label, reason, scenario)
    with socket.socket() as unused:
        unused.bind(("127.0.0.1", 0))
        port = unused.getsockname()[1]
        # The port is reserved but has no listener.
        report = run(command(exe, "coordinator", model, port, "mmap", root / "refused", label),
                     root / "refused.log", expected=1)
        verify("TCP connect" in report, "connection refusal not reported")
        collision = run(command(exe, "worker", model, port, "mmap", root / "collision", label),
                        root / "collision.log", expected=1)
        verify("bind/listen failed" in collision, "bind collision not reported")
    print("connection refused and bind collision detected")
    for fault in ("after-receive", "after-decode"):
        with start_worker(exe, model, "mmap", root / fault, label, fault) as (child, port, logfile):
            output = root / f"aborted-{fault}"
            text = run(command(exe, "coordinator", model, port, "mmap", output, label),
                       output.with_suffix(".log"), expected=1)
            verify(child.wait(timeout=15) != 0 and "FAILED" in text and "compute position=0" in text,
                   "disconnected session did not fail")
            verify(not output.with_suffix(".logits").exists() and "CLOSED" not in text,
                   "failed session published output")
            worker_log = logfile.read_text(errors="replace")
            verify(("compute position=0" in worker_log) == (fault == "after-decode"),
                   "fault injected at wrong point")
            print(f"discarded session on disconnect {fault}")


def generation(exe, model, root, label):
    options = ["--generate", "--prompt-tokens", "1,19,7", "--max-new-tokens", "4",
               "--sampling", "greedy", "--ctx", "8", "--batch", "2"]
    worker_options = ["--ctx", "8", "--batch", "2"]
    baseline = root / "gen-baseline"
    front = root / "gen-front"
    expected = [(0, 2), (2, 1), (3, 1), (4, 1), (5, 1)]
    log_ref = run(command(exe, "baseline", model, 0, "mmap", baseline, label) + options,
                  root / "gen-baseline.log")
    with start_worker(exe, model, "mmap", root / "gen-worker", label, extra=worker_options) as (child, port, log):
        log_front = run(command(exe, "coordinator", model, port, "mmap", front, label) + options,
                        root / "gen-front.log")
        verify(child.wait(timeout=15) == 0, "generation Worker failed")
        for text in (log_ref, log_front, log.read_text(errors="replace")):
            history = [(int(position), int(count)) for position, count in
                       re.findall(r"compute position=([0-9]+) tokens=([0-9]+)", text)]
            verify(history == expected and "pinned=0" in text, f"incorrect autoregressive history: {history}")
    a, b = (prefix.with_suffix(".generated_tokens").read_bytes() for prefix in (baseline, front))
    verify(len(a) == 16 and a == b and "stop=limit" in log_front, "generation tokens or limit differ")
    verify(not front.with_suffix(".logits").exists(), "generation persisted full logits")
    verify(front.with_suffix(".generated.txt").read_bytes() == b"", "tokenizer-free fixture emitted text")

    profiled = root / "profile-baseline"
    profiled_front = root / "profile-front"
    profiled_worker = root / "profile-worker"
    run(command(exe, "baseline", model, 0, "mmap", profiled, label) + options + ["--perf-details"],
        root / "profile-baseline.log")
    with start_worker(exe, model, "mmap", profiled_worker, label,
                      extra=worker_options + ["--projection-perf-details"]) as (child, port, _):
        run(command(exe, "coordinator", model, port, "mmap", profiled_front, label) +
            options + ["--perf-details"], root / "profile-front.log")
        verify(child.wait(timeout=15) == 0, "profile Worker failed")
    verify(profiled.with_suffix(".generated_tokens").read_bytes() == a and
           profiled_front.with_suffix(".generated_tokens").read_bytes() == b,
           "profiling changed generation")
    verify(not baseline.with_suffix(".metrics.json").exists(), "profiling was not opt-in")
    analyze = runpy.run_path(str(Path(__file__).with_name("analyze-stage-performance.py")))
    summaries, phases = analyze["compare"]([prefix.with_suffix(".metrics.json") for prefix in (
        profiled, profiled_front, profiled_worker)])
    verify(summaries[0]["generation"]["prefill_batches"] == 2 and
           summaries[0]["generation"]["decode_steps"] == 3 and
           summaries[0]["stage"]["stage_execution_calls"] == 5 and
           summaries[0]["stage"]["stage_execution_min_ms"] <= summaries[0]["stage"]["stage_execution_avg_ms"] <=
           summaries[0]["stage"]["stage_execution_max_ms"], "profile aggregate is inconsistent")
    verify(phases["decode"]["worker_reads"] > 0, "worker Pager counters were not recorded")
    compact_front = root / "compact-front"
    compact_worker = root / "compact-worker"
    with start_worker(exe, model, "mmap", compact_worker, label,
                      extra=worker_options + ["--tcp-perf-details", "--projection-perf-details", "--tcp-nodelay", "1",
                                              "--tcp-small-frame-coalesce", "1"]) as (child, port, worker_log):
        compact_log = run(command(exe, "coordinator", model, port, "mmap", compact_front, label) +
                          options + ["--tcp-perf-details", "--projection-perf-details", "--logits-response", "worker-greedy"],
                          root / "compact-front.log")
        verify(child.wait(timeout=15) == 0, "compact Worker failed")
        verify(re.findall(r"tx type=([89]) request=\d+", worker_log.read_text(errors="replace")) ==
               ["8", "9", "9", "9", "9"], "compact reply sequence differs")
    verify(compact_front.with_suffix(".generated_tokens").read_bytes() == a and "stop=limit" in compact_log,
           "compact generation differs")
    compact_summaries, _ = analyze["compare"]([prefix.with_suffix(".metrics.json") for prefix in (
        profiled, compact_front, compact_worker)])
    verify(compact_summaries[1]["projection_detail"]["requests"] == [], "non-output stage recorded a head")
    front_transport, worker_transport = (data["transport"] for data in compact_summaries[1:])
    verify(not front_transport["nodelay_requested"] and not front_transport["small_frame_coalesce"] and
           worker_transport["nodelay_effective"] and worker_transport["small_frame_coalesce"],
           "asymmetric transport settings were not applied")
    sends = [item["send"] for item in compact_summaries[2]["tcp_detail"]["requests"]]
    verify([item["combined_send_bytes"] for item in sends] == [36, 40, 40, 40, 40] and
           all(item["header_ms"] is None and item["payload_ms"] is None and item["calls"] >= 1 for item in sends),
           "compact frame metrics are inconsistent")
    for worker_summary in (summaries[2], compact_summaries[2]):
        projection = worker_summary["projection_detail"]
        rows = projection["requests"]
        verify(projection["dropped"] == 0 and projection["head"]["op"] == "MUL_MAT" and
               [(row["request_id"], row["position"], row["output_rows"]) for row in rows] ==
               [(index, pos, count) for index, (pos, count) in enumerate(expected, 1)] and
               all(row["projection_calls"] == 1 and row["projection_segment_ms"] >= 0 for row in rows),
               "projection timing does not match the executed graph")
    verify([row["response_kind"] for row in compact_summaries[2]["projection_detail"]["requests"]] ==
           [8, 9, 9, 9, 9], "projection timings lost compact response kinds")
    counters = compact_summaries[2]["compact_responses"]
    verify(counters["validated_logits_rows"] == 6 and counters["transmitted_logits_rows"] == 0 and
           counters["status_only"] == 1 and counters["transmitted_token_ids"] == 4,
           "compact row accounting differs")
    traced = root / "trace-baseline"
    run(command(exe, "baseline", model, 0, "mmap", traced, label) + options +
        ["--expert-io-trace-limit", "10000", "--perf-details"], root / "trace-baseline.log")
    verify(traced.with_suffix(".generated_tokens").read_bytes() == a and
           traced.with_suffix(".generated.txt").read_bytes() == baseline.with_suffix(".generated.txt").read_bytes(),
           "Expert tracing changed generation")
    capacity_tools = runpy.run_path(str(Path(__file__).with_name("analyze-pager-capacity.py")))
    trace = capacity_tools["diagnose"](traced.with_suffix(".experts.jsonl"), None)
    verify(len(trace["requests"]) == 5 and trace["trace_metadata"]["dropped"] == 0 and
           sum(row["hits"] + row["misses"] for row in trace["requests"]) == trace["trace_metadata"]["events"],
           "Expert trace requests do not reconcile")
    io_analysis = runpy.run_path(str(Path(__file__).with_name("analyze-expert-io.py")))
    inventory = io_analysis["inventory"]([Path(model)])
    io = io_analysis["analyze"](traced.with_suffix(".experts.jsonl"), inventory)
    verify(io["reads"] > 0 and io["timed_reader_trace"], "Expert I/O trace is missing")
    if sys.platform == "win32":
        verify(io["read_api_calls"] == io["reads"] and io["read_api_bytes"] == io["requested_bytes"],
               "ReadFile counters differ from Expert reader")
    limited = root / "trace-limited"
    run(command(exe, "baseline", model, 0, "mmap", limited, label) + options +
        ["--expert-io-trace-limit", "2", "--perf-details"], root / "trace-limited.log")
    with limited.with_suffix(".expert-io.jsonl").open() as stream:
        summary = json.loads(next(stream))
        verify(summary["dropped"] > 0 and summary["access_dropped"] > 0 and sum(1 for _ in stream) == 2,
               "Expert I/O trace cap was not enforced")
    verify(limited.with_suffix(".generated_tokens").read_bytes() == a, "truncation changed generation")
    tinylfu = root / "trace-tinylfu"
    single_window = os.environ | {"LLAMA_EXPERT_PREFETCH_WINDOW": "1", "LLAMA_EXPERT_PREFETCH_EARLY": "0"}
    run(command(exe, "baseline", model, 0, "mmap", tinylfu, label) + options +
        ["--pager-policy", "tinylfu", "--pager-budget-mib", "2", "--expert-io-trace-limit", "10000",
         "--expert-prefetch-depth", "1", "--perf-details"],
        root / "trace-tinylfu.log", env=single_window)
    for suffix in (".generated_tokens", ".generated.txt"):
        verify(tinylfu.with_suffix(suffix).read_bytes() == baseline.with_suffix(suffix).read_bytes(),
               "TinyLFU changed generation")
    simulation = runpy.run_path(str(Path(__file__).with_name("simulate-pager-policies.py")))
    replay = simulation["verify_tinylfu"](tinylfu.with_suffix(".experts.jsonl"))
    tiny_metrics = json.loads(tinylfu.with_suffix(".metrics.json").read_text())
    pager = tiny_metrics["pager"]
    decoded_io = io_analysis["analyze"](tinylfu.with_suffix(".experts.jsonl"), inventory)["prefetch_io"]
    verify(decoded_io["consumed"] > 0 and tiny_metrics["prefetch"]["overlap_ns"] > 0 and
           tiny_metrics["prefetch"]["in_use"] == 0, "prefetch I/O was not delivered during generation")
    verify(replay["misses"] == pager["cache_misses"] and replay["events"] == pager["frequency_updates"] and
           replay["bypassed"] > 0 and not pager["transient_in_use"], "TinyLFU metrics differ from replay")
    latency = runpy.run_path(str(Path(__file__).with_name("analyze-expert-prefetch-latency.py")))["analyze"]
    observed = latency(root, tinylfu.name, [Path(model)])
    verify(observed["timing_available"] and
           observed["intervals"]["all_delivered"]["service"]["count"] == decoded_io["consumed"] and
           all(case["estimated_bytes"] <= case["budget_bytes"] for case in observed["simulation"]),
           "prefetch timeline does not reconcile")
    sidecar = tinylfu.with_suffix(".prefetch-timing.jsonl")
    saved = sidecar.read_text()
    sidecar.write_text("\n".join(saved.splitlines()[:-1]) + "\n")
    try:
        latency(root, tinylfu.name, [Path(model)])
    except ValueError as exc:
        verify("missing delivery" in str(exc), "unexpected timing trace error")
    else:
        raise RuntimeError("incomplete timing trace was accepted")
    finally:
        sidecar.write_text(saved)
    one_thread = []
    for depth in ("0", "1"):
        sample = root / ("one-thread-depth-" + depth)
        run(command(exe, "baseline", model, 0, "mmap", sample, label) + options +
            ["--threads", "1", "--pager-policy", "tinylfu", "--pager-budget-mib", "2",
             "--expert-prefetch-depth", depth], root / (sample.name + ".log"), env=single_window)
        one_thread.append(tuple(sample.with_suffix(suffix).read_bytes()
                                for suffix in (".generated_tokens", ".generated.txt")))
    verify(one_thread[0] == one_thread[1], "prefetch changed one-thread generation")
    with profiled.with_suffix(".perf.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    verify(len(rows) == 5 and all(row["receive_bytes"] == "" for row in rows) and
           sum(int(row["pager_read_count_delta"]) for row in rows) == summaries[0]["pager"]["disk_reads"],
           "baseline CSV does not reconcile with summary")

    zero = root / "profile-zero"
    run(command(exe, "baseline", model, 0, "mmap", zero, label) +
        options + ["--perf-details", "--max-new-tokens", "1"], root / "profile-zero.log")
    metrics = json.loads(zero.with_suffix(".metrics.json").read_text())
    verify(metrics["generation"]["decode_steps"] == 0 and metrics["generation"]["decode_step_wall_ms"] == 0 and
           metrics["generation"]["decode_tokens_per_sec"] is None and
           metrics["phases"]["decode"]["stage_execution_avg_ms"] is None, "zero-decode schema mismatch")

    context_options = options.copy()
    context_options[context_options.index("--ctx") + 1] = "3"
    context_log = run(command(exe, "baseline", model, 0, "mmap", root / "context", label) + context_options,
                      root / "context.log")
    verify("prompt_tokens=3 generated_tokens=1 stop=context" in context_log, "context stop was missed")
    prompt = root / "prompt.txt"
    prompt.write_text("sample", encoding="utf-8")
    rejected = run(command(exe, "baseline", model, 0, "mmap", root / "no-tokenizer", label) +
                   ["--generate", "--prompt-file", str(prompt), "--max-new-tokens", "1"],
                   root / "no-tokenizer.log", expected=1)
    verify("model has no tokenizer" in rejected, "missing tokenizer was accepted")
    chat_args = ["--generate", "--chat", "--prompt-file", str(prompt), "--max-new-tokens", "1"]
    rejected = run(command(exe, "baseline", model, 0, "mmap", root / "no-chat-template", label) +
                   chat_args, root / "no-chat-template.log", expected=1)
    verify("GGUF has no default chat template" in rejected, "missing chat template was accepted")
    rejected = run(command(exe, "baseline", model, 0, "mmap", root / "wrong-chat-mode", label) +
                   ["--system-file", str(prompt)], root / "wrong-chat-mode.log", expected=1)
    verify("chat file options require --chat" in rejected, "system input was silently ignored")
    rejected = run(command(exe, "baseline", model, 0, "mmap", root / "mixed-mode", label) +
                   options + ["--tokens", "1,2"], root / "mixed-mode.log", expected=1)
    verify("cannot be combined" in rejected, "mixed generation and fixed input were accepted")
    with start_worker(exe, model, "mmap", root / "gen-fault", label,
                      "after-decode", extra=worker_options) as (child, port, _):
        aborted = root / "gen-aborted"
        run(command(exe, "coordinator", model, port, "mmap", aborted, label) + options + ["--perf-details"],
            root / "gen-aborted.log", expected=1)
        verify(child.wait(timeout=15) != 0 and not aborted.with_suffix(".generated_tokens").exists()
               and not aborted.with_suffix(".generated.txt").exists(), "aborted generation published output")
        stats = json.loads(aborted.with_suffix(".metrics.json").read_text())
        verify(stats["status"] == "failed" and stats["tcp"]["transport_errors"] > 0 and
               stats["stage"]["stage_execution_calls"] == 1, "missing failure diagnostics")
    print("autoregressive IDs, chunked prefill, limits, validation and failure publication verified")

    for scenario, winner, nonfinite in (("tie", 6, None), ("first", 0, None),
            ("last", 127, None), ("negative", 42, None), ("nan", None, float("nan")),
            ("inf", None, float("inf")), ("neg-inf", None, -float("inf")), ("width", None, None)):
        with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as pool:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(8)

            def scripted_worker():
                conn, _ = listener.accept()
                with conn:
                    conn.settimeout(8)
                    hello = read_frame(conn)
                    conn.sendall(frame(1, body=hello[3]))
                    verify(read_frame(conn)[0] == 2, "missing OPEN")
                    conn.sendall(frame(7, sid=1))
                    verify(read_frame(conn)[:3] == (3, 1, 1), "missing prompt request")
                    logits = [-2.0 if scenario == "negative" else 0.0] * 128
                    if winner is not None:
                        logits[winner] = -1.0 if scenario == "negative" else 1.0
                    if scenario == "tie":
                        logits[7] = 1.0
                    if nonfinite is not None:
                        logits[100] = nonfinite
                    conn.sendall(frame(4, 1, 1, struct.pack("<3I128f", 0, 1, 127 if scenario == "width" else 128, *logits)))
                    expected = 5 if winner is not None else 6
                    verify(read_frame(conn)[0] == expected, "unexpected generation protocol outcome")
                    if winner is not None:
                        conn.sendall(frame(7, 1, 2))

            pending = pool.submit(scripted_worker)
            output = root / ("greedy-" + scenario)
            log = run(command(exe, "coordinator", model, listener.getsockname()[1], "mmap", output, label) +
                      ["--generate", "--prompt-tokens", "1", "--max-new-tokens", "1"],
                      output.with_suffix(".log"), expected=int(winner is None))
            pending.result(timeout=10)
            if winner is not None:
                verify(output.with_suffix(".generated_tokens").read_bytes() == struct.pack("<I", winner),
                       "tie did not select the lowest maximum ID")
            else:
                verify(("invalid output shape" if scenario == "width" else "non-finite") in log
                       and not output.with_suffix(".generated_tokens").exists(),
                       "non-finite logits were published")
    print("greedy maximum, lowest-ID tie and non-finite logits verified")


def compact_prefill(exe, model, root, label):
    for index, (prompt, batch, max_new, reason, kinds) in enumerate((
            ("1", "1", "1", "limit", ["9"]),
            ("1", "2", "1", "limit", ["9"]),
            ("1,19", "2", "1", "limit", ["9"]),
            ("1,19,7,42", "2", "4", "context", ["8", "9"]),
            ("1,19,7,42", "3", "4", "context", ["8", "9"]),
            ("1,19,7,42", "1", "4", "context", ["8", "8", "8", "9"]))):
        flags = ["--ctx", "4", "--batch", batch, "--threads", "1"]
        generate = ["--generate", "--prompt-tokens", prompt, "--max-new-tokens", max_new]
        baseline, front, worker = (root / f"compact-prefill-{index}-{role}" for role in ("base", "front", "worker"))
        run(command(exe, "baseline", model, 0, "mmap", baseline, label) + flags + generate,
            baseline.with_suffix(".log"))
        with start_worker(exe, model, "mmap", worker, label, extra=flags) as (child, port, worker_log):
            log = run(command(exe, "coordinator", model, port, "mmap", front, label) + flags + generate +
                      ["--logits-response", "worker-greedy"], front.with_suffix(".log"))
            verify(child.wait(timeout=15) == 0 and "stop=" + reason in log, "unexpected compact stop")
            verify(re.findall(r"tx type=([89]) request=\d+", worker_log.read_text(errors="replace")) == kinds,
                   "incorrect compact batch boundary or extra Decode")
        verify(front.with_suffix(".generated_tokens").read_bytes() == baseline.with_suffix(".generated_tokens").read_bytes(),
               "compact Prefill selected a different token")


def compact_nonfinite(exe, model, root):
    # The fixture ties token_embd.weight to the output projection. Poison
    # token 0's projection while choosing prompt tokens other than zero.
    poisoned = root / "nonfinite.gguf"
    shutil.copyfile(model, poisoned)
    with poisoned.open("r+b") as stream:
        header = stream.read(16384)
        name = b"blk.1.ffn_down_exps.weight"
        last_tensor_name = header.index(name)
        end_of_header = last_tensor_name + len(name) + struct.calcsize("<I3QIQ")
        data_offset = (end_of_header + 31) & ~31
        stream.seek(data_offset)
        stream.write(struct.pack("<f", float("nan")))
    label = identity(poisoned)
    for prompt in ("1,19", "1,19,7"):
        output = root / ("nonfinite-" + str(len(prompt)))
        with start_worker(exe, poisoned, "mmap", root / (output.name + "-worker"), label) as (worker, port, worker_log):
            front = run(command(exe, "coordinator", poisoned, port, "mmap", output, label) +
                        ["--generate", "--prompt-tokens", prompt, "--max-new-tokens", "1",
                         "--logits-response", "worker-greedy"], output.with_suffix(".log"), expected=1)
            verify(worker.wait(timeout=15) == 1 and "peer ERROR: non-finite" in front and
                   "tx type=8" not in worker_log.read_text(errors="replace") and
                   not output.with_suffix(".generated_tokens").exists(),
                   "non-finite compact output was accepted")


def compact_failures(exe, model, root, label):
    for role, flags, reason in (
            ("coordinator", ["--tcp-nodelay", "2"], "TCP transport option must be 0 or 1"),
            ("worker", ["--tcp-small-frame-coalesce", "yes"], "TCP transport option must be 0 or 1"),
            ("coordinator", ["--logits-response", "unknown"], "invalid logits response mode"),
            ("coordinator", ["--logits-response", "worker-greedy"], "worker-greedy requires --generate"),
            ("baseline", ["--logits-response", "worker-greedy"], "worker-greedy requires Coordinator"),
            ("coordinator", ["--logits-response", "worker-greedy", "--generate",
                             "--sampling", "top-k"], "only greedy sampling is supported")):
        output = root / "compact-invalid-cli"
        log = run(command(exe, role, model, 0, "mmap", output, label) + flags,
                  output.with_suffix(".log"), expected=1)
        verify(reason in log, "invalid response CLI was accepted")
    for scenario in ("legacy-version", "capability", "wrong-kind", "extra-data", "negative-id",
                     "large-id", "status", "count", "session", "request"):
        with socket.socket() as listener, ThreadPoolExecutor(max_workers=1) as pool:
            listener.bind(("127.0.0.1", 0))
            listener.listen(1)
            listener.settimeout(8)

            def scripted_worker():
                peer, _ = listener.accept()
                with peer:
                    peer.settimeout(8)
                    kind, sid, rid, hello = read_frame(peer, 2)
                    verify((kind, sid, rid) == (1, 0, 0) and hello[-4:] == struct.pack("<I", 1),
                           "missing v2 capability")
                    if scenario == "legacy-version":
                        peer.sendall(frame(6, body=b"unsupported protocol version"))
                    elif scenario == "capability":
                        peer.sendall(frame(1, body=hello[:-4] + struct.pack("<I", 2), version=2))
                    else:
                        peer.sendall(frame(1, body=hello, version=2))
                        verify(read_frame(peer, 2)[0] == 2, "missing OPEN")
                        peer.sendall(frame(7, sid=1, version=2))
                        kind, sid, rid, execute = read_frame(peer, 2)
                        verify((kind, sid, rid) == (3, 1, 1) and struct.unpack_from("<I", execute, 16)[0] == 9,
                               "unexpected final-Prefill request")
                        body = struct.pack("<4I", 1 if scenario == "status" else 0,
                                           2 if scenario == "count" else 1, 128,
                                           {"negative-id": 0xffffffff, "large-id": 128}.get(scenario, 7))
                        if scenario == "wrong-kind":
                            body = body[:12]
                        if scenario == "extra-data":
                            body += bytes(4)
                        peer.sendall(frame(8 if scenario == "wrong-kind" else 9,
                                           2 if scenario == "session" else 1,
                                           2 if scenario == "request" else 1, body, version=2))
                    try:
                        verify(read_frame(peer, 2)[0] == 6, "failed session continued")
                    except ConnectionResetError:
                        # Rejecting the header can close with unread payload bytes at Winsock.
                        if scenario != "extra-data":
                            raise

            future = pool.submit(scripted_worker)
            output = root / ("compact-" + scenario)
            log = run(command(exe, "coordinator", model, listener.getsockname()[1], "mmap", output, label) +
                      ["--generate", "--prompt-tokens", "1", "--max-new-tokens", "1",
                       "--logits-response", "worker-greedy"], output.with_suffix(".log"), expected=1)
            future.result(timeout=10)
            verify(not output.with_suffix(".generated_tokens").exists(), "failure published generation")
            if scenario in ("legacy-version", "capability"):
                verify("compute position=" not in log, "incompatible connection started inference")


def transport_boundary(exe, root):
    outputs = []
    for enabled in ("0", "1"):
        result = root / ("transport-boundary-" + enabled + ".json")
        with subprocess.Popen([exe, "transport-bench", "server", "0", "boundary", enabled, enabled,
                               "0", "0", "1", str(result), "loopback"], stdout=subprocess.PIPE,
                              stderr=subprocess.PIPE, text=True) as child:
            try:
                ready = queue.Queue()
                Thread(target=lambda: ready.put(child.stdout.readline()), daemon=True).start()
                _, port = ready.get(timeout=15).split()
                observed = []
                with socket.create_connection(("127.0.0.1", int(port)), timeout=10) as peer:
                    for request, size in enumerate((0, 231, 232, 233), 1):
                        packet = frame(3, 1, request, bytes([request]) * 8212)
                        peer.sendall(packet[:7])
                        peer.sendall(packet[7:])
                        received = receive(peer, 24 + size)
                        verify(received == frame(4, 1, request, bytes([request + 1]) * size),
                               "transport changed frame bytes")
                        observed.append(received)
                verify(child.wait(timeout=15) == 0, "boundary benchmark did not finish")
            finally:
                if child.poll() is None:
                    child.kill()
                    child.wait()
        data = json.loads(result.read_text())
        verify([row["send"]["combined_send_bytes"] for row in data["rows"]] ==
               ([0, 255, 256, 0] if enabled == "1" else [0, 0, 0, 0]), "coalescing threshold differs")
        verify(enabled == "0" or data["transport"]["nodelay_effective"], "TCP_NODELAY was not effective")
        outputs.append(observed)
    verify(outputs[0] == outputs[1], "wire bytes differ with coalescing")


def reader_equivalence(exe, model, root, label):
    root.mkdir()
    modes = ("sync", "overlapped-1", "overlapped-2", "overlapped-4") if sys.platform == "win32" else ("sync",)
    flags = ["--pager-policy", "tinylfu", "--pager-budget-mib", "2", "--perf-details"]
    for mode in modes:
        prefix = root / mode
        env = os.environ | {"LLAMA_EXPERT_READER": mode, "LLAMA_EXPERT_READER_STATS": "1",
                            "LLAMA_EXPERT_PREFETCH_WINDOW": "1", "LLAMA_EXPERT_PREFETCH_EARLY": "0"}
        log = run(command(exe, "baseline", model, 0, "mmap", prefix, label) + flags, prefix.with_suffix(".log"), env=env)
        if mode != "sync":
            for suffix in (".boundary", ".logits", ".ffn_moe_topk-0", ".ffn_moe_topk-1"):
                verify(prefix.with_suffix(suffix).read_bytes() == (root / ("sync" + suffix)).read_bytes(),
                       f"{mode} changed {suffix}")
            counts = re.search(r"Reader stats: demand=([1-9]\d*) prefetch=0 requested_bytes=(\d+) completed_bytes=(\d+) errors=0", log)
            verify(counts and counts[2] == counts[3], f"{mode}: reader failed to complete all reads")
            keys = ("cache_hits", "cache_misses", "cache_evictions", "disk_reads", "bytes_read")
            reference_log = (root / "sync.log").read_text(errors="replace")
            for key in keys:
                pattern = rf"{key}=(\d+)"
                verify(re.findall(pattern, log) == re.findall(pattern, reference_log), f"{mode} changed {key}")
    bad = root / "invalid"
    rejected = "overlapped-8" if sys.platform == "win32" else "overlapped-1"
    log = run(command(exe, "baseline", model, 0, "mmap", bad, label), bad.with_suffix(".log"), expected=1,
              env=os.environ | {"LLAMA_EXPERT_READER": rejected})
    verify(("must be sync" if sys.platform == "win32" else "requires Windows") in log, "invalid Reader config accepted")
    if sys.platform != "win32":
        return
    options = ["--pager-policy", "tinylfu", "--pager-budget-mib", "4", "--perf-details", "--expert-prefetch-depth", "1"]
    for mode, window, early in (("sync", "1", "0"), ("overlapped-2", "2", "0"), ("overlapped-4", "2", "0"),
                                ("overlapped-2", "2", "1"), ("overlapped-4", "2", "1")):
        env = os.environ | {"LLAMA_EXPERT_READER": mode, "LLAMA_EXPERT_PREFETCH_WINDOW": window,
                            "LLAMA_EXPERT_PREFETCH_EARLY": early}
        name = mode + ("-early" if early == "1" else "")
        prefix = root / f"fixed-{name}"
        run(command(exe, "baseline", model, 0, "mmap", prefix, label) + options,
            prefix.with_suffix(".log"), env=env)
        metrics = json.loads(prefix.with_suffix(".metrics.json").read_text())
        verify(metrics["prefetch"]["slots"] == int(window) and metrics["prefetch"]["in_use"] == 0,
               f"{mode}: staging configuration or drain differs")
        verify(metrics["expert_prefetch_early"] == (early == "1"), "Early configuration not reported")
        for suffix in (".boundary", ".logits", ".ffn_moe_topk-0", ".ffn_moe_topk-1"):
            verify(prefix.with_suffix(suffix).read_bytes() == (root / ("fixed-sync" + suffix)).read_bytes(),
                   f"{mode} window {window} changed {suffix}")
        prefix = root / f"greedy-{name}"
        run(command(exe, "baseline", model, 0, "mmap", prefix, label) + options +
            ["--generate", "--prompt-tokens", "1,19,7", "--max-new-tokens", "4"],
            prefix.with_suffix(".log"), env=env)
        for suffix in (".generated_tokens", ".generated.txt"):
            verify(prefix.with_suffix(suffix).read_bytes() == (root / ("greedy-sync" + suffix)).read_bytes(),
                   f"{mode} window {window} changed {suffix}")


def main(exe, single, split, logs=None):
    def test(root):
        transport_boundary(exe, root)
        for index, model in enumerate(map(Path, (single, split))):
            label = identity(model)
            reader_equivalence(exe, model, root / f"reader-{index}", label)
            for io in ("mmap", "buffered"):
                path = root / f"layout-{index}-{io}"
                path.mkdir()
                distributed(exe, model, io, path, label)
                if io == "mmap":
                    tiny = path / "tinylfu"
                    tiny.mkdir()
                    budget = "4" if os.getenv("LLAMA_EXPERT_PREFETCH_WINDOW") == "2" else "2"
                    distributed(exe, model, io, tiny, label, ["--pager-policy", "tinylfu", "--pager-budget-mib", budget,
                                                              "--expert-io-trace-limit", "10000", "--expert-prefetch-depth", "1", "--tcp-perf-details"])
                    names = (".boundary", ".logits", ".ffn_moe_topk-0", ".ffn_moe_topk-1")
                    for suffix in names:
                        verify((tiny / ("baseline" + suffix)).read_bytes() == (path / ("baseline" + suffix)).read_bytes(),
                               f"TinyLFU changed fixed-token {suffix}")
                    for name in ("front.logits", "front.ffn_moe_topk-0", "back.ffn_moe_topk-1"):
                        verify((tiny / name).read_bytes() == (path / name).read_bytes(),
                               f"prefetch changed distributed fixed-token {name}")
            if index == 0:
                path = root / "faults"
                path.mkdir()
                faults(exe, model, path, label)
                path = root / "generation"
                path.mkdir()
                generation(exe, model, path, label)
                compact_failures(exe, model, path, label)
                compact_nonfinite(exe, model, path)
                compact_prefill(exe, model, path, label)
    if logs is not None:
        root = Path(logs)
        root.mkdir()
        test(root)
    else:
        with TemporaryDirectory(prefix="qwen3moe-tcp-") as temp:
            test(Path(temp))


if __name__ == "__main__":
    main(*sys.argv[1:])
