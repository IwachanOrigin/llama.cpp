# Phase 2B-12B1 Reader reproducibility and Pager integration

## Evidence
The supplied Intel first pass (3f51f63bc) reported eight successful verify cases per host. Overlapped 4 reached 14,673/12,734 MiB/s on PC-A/B versus 11,327/9,501 for Overlapped 2 (1.30x/1.34x). Mapping 1 warm-subset p99 was 81.0/101.7 us versus 209.1/303.4 us for Shared 1. Mapping 2 Peak WS was 5,239/5,245 MiB versus about 105 MiB Private Commit. This is consistent with resident file pages; hard-fault counts and effects on system-wide memory remain unknown. The original ZIP was unavailable, so the JSON, hashes, units and aggregation could not be independently verified. Screen and Latency have different conditions, as do the two host traces. Throughput is application work, not physical SSD bandwidth.

## Protocol
Screen uses all requests and uncontrolled cache. Latency uses a 1,024-request prefix repeated once before measurement. Paced replays the observed provider-start schedule for Shared 1 and Overlapped 1/2. It does not model live Demand priority. The runner uses five distinct processes per setting by default and rotates case order. Limits and repeat count are configurable. Each attempt writes command, status, exit code when available, log and result reference. A failed trial is kept and causes nonzero exit after the series. Retry with a fresh output path.

Service, queue and end-to-end keep their 12B0 boundaries. Effective service concurrency is summed service time divided by wall time, including waiting inside service. Process CPU includes user and kernel mode. Use separate --sample-memory runs to collect the minimum of 25 ms available-memory samples. Windows page-fault delta includes soft and hard faults. Peak WS is process lifetime, and differs from private commit. Reboot or cache flush is unnecessary. Uncontrolled does not mean cold.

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
