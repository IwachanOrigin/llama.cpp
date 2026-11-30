# Phase 2B-12B1 Reader reproducibility and Pager integration

## Evidence
The supplied Intel first pass (3f51f63bc) reported eight successful verify cases per host. Overlapped 4 reached 14,673/12,734 MiB/s on PC-A/B versus 11,327/9,501 for Overlapped 2 (1.30x/1.34x). Mapping 1 warm-subset p99 was 81.0/101.7 us versus 209.1/303.4 us for Shared 1. Mapping 2 Peak WS was 5,239/5,245 MiB versus about 105 MiB Private Commit. This is consistent with resident file pages; hard-fault counts and effects on system-wide memory remain unknown. The original ZIP was unavailable, so the JSON, hashes, units and aggregation could not be independently verified. Screen and Latency have different conditions, as do the two host traces. Throughput is application work, not physical SSD bandwidth.

## Protocol
Screen uses all requests and uncontrolled cache. Latency uses a 1,024-request prefix repeated once before measurement. Paced replays the observed provider-start schedule for Shared 1 and Overlapped 1/2. It does not model live Demand priority. The runner uses five distinct processes per setting by default and rotates case order. Limits and repeat count are configurable. Each attempt writes command, status, exit code when available, log and result reference. A failed trial is kept and causes nonzero exit after the series. Retry with a fresh output path.

Screen and Latency keep their 12B0 timing boundaries. Paced timing version 2 is described below. Effective service concurrency is summed service time divided by wall time, including waiting inside service. Process CPU includes user and kernel mode. Use separate --sample-memory runs to collect the minimum of 25 ms available-memory samples. Windows page-fault delta includes soft and hard faults. Peak WS is process lifetime, and differs from private commit. Reboot or cache flush is unnecessary. Uncontrolled does not mean cold.

## Phase 2B-12B1a Paced correction

The original Paced worker claimed a request and slept until its scheduled time. It subtracted that deadline from service start and stored the signed result as an unsigned duration. An early return could wrap a negative interval. The supplied maximum corresponds to -145,300 ns modulo 2^64. Even when positive, this interval combined the time to issue the request and any delay caused by all lanes being busy. The old JSON lacks an enqueue timestamp, so the two components cannot be recovered. The analyzer reports out-of-bounds legacy distributions in JSON and Markdown and retains unaffected metrics. Keep the old Paced data separate.

The benchmark thread now publishes due requests into a FIFO independently of Reader lane availability, using a condition variable and rechecking the steady-clock deadline. Requests with equal deadlines or several deadlines elapsed by the time the publisher runs can be released together. There is no spin loop or system timer change. Relative timestamps use the trial start as origin. For each request:

- `issuance_delay_ns` is actual enqueue minus scheduled time. It includes wait overshoot, scheduler delay and publisher overhead.
- `queue_ns` is service start minus actual enqueue. It includes lane availability, worker wake-up and queue dispatch.
- `service_ns` is completion minus service start. Shared Reader mutex wait remains inside service.
- `latency_ns` is completion minus scheduled time. It equals the sum of the three intervals per request. Percentiles of the intervals cannot be added.

The measured period includes the scheduled gaps and ends after the last worker joins. `paced_max_same_enqueue_timestamp` helps diagnose batched release. Use the detailed timestamps to compare deadline spacing with actual enqueue spacing. A large issuance delay indicates a publisher-side delay. The timing alone does not identify Windows timer resolution versus scheduler contention. The reported Intel legacy service p99 of 0.5–1.3 ms and end-to-end p99 of about 14–16 ms do not identify that split.

Repeat only Paced with the 12B1a kit and the original model and L1 traces. Run from the kit root on each physical PC in UCRT64 Bash. Set the matching host name and keep the previous results:

~~~bash
python distributed/reader-bench-kit.py preflight || exit
HOST=PC-A  # PC-B on the Worker machine
MODEL=$(cygpath -aw /c/work/models/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf)
TRACE=$(cygpath -aw /c/moe-stage-test/phase2b12a-wired/L1)
OUT=$(cygpath -aw "/c/moe-stage-test/phase2b12b1a-paced/${HOST}-paced-01")
python distributed/reader-bench-kit.py run --host "$HOST" --model "$MODEL" \
  --trace "$TRACE" --out "$OUT" --suite paced --repeat 5 --detail-limit 1024
~~~

PC-B still needs the matching Coordinator metrics and CSV in the source trace directory. Expect 15 trials per PC. Collect both output directories and summarize them together. Check hashes, byte counts, timestamp ordering, issuance/queue/service/latency p99, enqueue batching and effective concurrency. Keep retries in a fresh directory.

~~~bash
python distributed/analyze-expert-reader-bench.py --repetitions \
  /c/moe-stage-test/phase2b12b1a-paced/*/*.trial.json --output paced-summary.json
python -m zipfile -c phase2b12b1a-paced.zip /c/moe-stage-test/phase2b12b1a-paced paced-summary.json paced-summary.md
python -m zipfile -t phase2b12b1a-paced.zip
~~~

Keep Overlapped 2 as the provisional integration candidate and 4 as a selectable comparison. The supplied Intel Screen median for Overlapped 4 was 14,843/13,667 MiB/s versus 11,604/10,298 for 2 on PC-A/B. Overlapped 8 raised PC-A throughput but reduced PC-B throughput versus 4 and increased CPU cost and service p99. The legacy Overlapped 2 Paced effective concurrency of 0.349/0.609 is specific to the old replay. Wait for corrected Intel measurements before implementing Pager integration. Final Reader choice requires inference measurements.

## Build and distribute
Run in PC-A UCRT64 with Windows-native Python 3.11 or newer. No existing deployment directory is reused.

~~~bash
cmake --build build-lan --target qwen3moe-stage-tcp --parallel 4
python tests/moe-paging/distributed/reader-bench-kit.py pack \
  --exe "$(cygpath -aw build-lan/bin/qwen3moe-stage-tcp.exe)" \
  --runtime-dir "$(cygpath -aw /ucrt64/bin)" \
  --objdump "$(cygpath -aw /ucrt64/bin/objdump.exe)" \
  --revision "$(git rev-parse HEAD)" --output "$(cygpath -aw build-lan/deploy-12b1)"
python -m zipfile -c reader-kit-12b1.zip build-lan/deploy-12b1
python -m zipfile -t reader-kit-12b1.zip
~~~

Copy and extract the same kit on both PCs. It contains the executable, resolved PE dependencies, version and per-file SHA-256, the Python runner and analyzers, and the parent analyze-expert-trace.py. No repository or build environment is required on PC-B. Run from inside the extracted kit. Worker needs Coordinator metrics and CSV from the same original trial for phase joining.

PC-A:

~~~bash
python distributed/reader-bench-kit.py preflight || exit
MODEL=$(cygpath -aw /c/work/models/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf)
TRACE=$(cygpath -aw /c/moe-stage-test/phase2b12a-wired/L1)
for suite in screen latency paced; do
  OUT=$(cygpath -aw "/c/moe-stage-test/phase2b12b1-repeat/PC-A-${suite}-01")
  python distributed/reader-bench-kit.py run --host PC-A --model "$MODEL" --trace "$TRACE" --out "$OUT" --suite "$suite" --repeat 5 || break
done
~~~

PC-B:

~~~bash
python distributed/reader-bench-kit.py preflight || exit
MODEL=$(cygpath -aw /c/work/models/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf)
TRACE=$(cygpath -aw /c/moe-stage-test/phase2b12a-wired/L1)
for suite in screen latency paced; do
  OUT=$(cygpath -aw "/c/moe-stage-test/phase2b12b1-repeat/PC-B-${suite}-01")
  python distributed/reader-bench-kit.py run --host PC-B --model "$MODEL" --trace "$TRACE" --out "$OUT" --suite "$suite" --repeat 5 || break
done
~~~

Collect both machines' result directories; the original traces need not be included. Run analysis from the kit with --repetitions. Reports separate host, role, workload, cache label, manifest and binary hashes, and memory sampling. Ratios compare medians. A median of trial p99 values is not a pooled p99.

~~~bash
python distributed/analyze-expert-reader-bench.py --repetitions \
  /c/moe-stage-test/phase2b12b1-repeat/*/*.trial.json --output repeat-summary.json
python -m zipfile -c phase2b12b1-repeat.zip /c/moe-stage-test/phase2b12b1-repeat repeat-summary.json repeat-summary.md
python -m zipfile -t phase2b12b1-repeat.zip
~~~

## Pager integration
Keep cache admission, eviction, and pin authority in llama-expert-cache.cpp. A portable model-owned Reader selected in llama-model.cpp should accept a validated shard/offset/size, logical Expert key, job generation and bounded staging reservation. Windows owns per-shard handles and per-operation OVERLAPPED and event until terminal completion. Linux and the strict comparison path retain llama_file. GPU and non-MoE paths do not need changes.

Reserve Demand capacity and prioritize it. Promote an in-flight match rather than duplicate its read. Perform OS submission, wait and cancel outside the cache mutex. Complete exactly once regardless of inline completion, pending completion or a cancel race. Reject stale generation publication, verify transferred bytes, and keep the staging slot alive until drain. Demand alone updates TinyLFU in its existing order. Shutdown stops submissions, cancels and drains, then joins before destroying slots and handles. Any synchronous fallback can start after the old operation drains. New staging and bookkeeping must fit the Pager budget. Compare equal-resident and equal-budget cases. Mapping stays a buffered-copy comparator.

An archived local sweep found peak Provider overlap of one per Stage at Depth 1. Additional Reader lanes represent headroom, and safe demand concurrency is a separate dependency. Keep Overlapped 4 and 2 as the main Intel candidates, 8 exploratory, and Mapping 1/2 as memory and latency comparators. Require equal-residency admission and access-order regression, immediate/pending/short reads, cancel/promotion races, shutdown and bounded backpressure before any production switch.

## Local results
Both archived role traces ran on the same Windows ARM64 host with x86-64 emulation. Screen and Latency each used 512 requests and five repetitions. Paced used 64 and one. All 126 ordinary attempts succeeded. In local uncontrolled Screen, Overlapped 4/8 yielded 10,953/12,691 MiB/s on Coordinator trace and 11,312/11,577 on Worker trace. Higher concurrency also raised per-trial p99 medians. Warm-subset Mapping 1 p99 was 54.7/41.7 us with substantially higher WS. These results do not choose the Intel backend. An expanded kit ran without UCRT64 on PATH. Missing parent dependency and invalid manifest were detected, with four failed manifest attempts retained. No production Reader changes were made.
