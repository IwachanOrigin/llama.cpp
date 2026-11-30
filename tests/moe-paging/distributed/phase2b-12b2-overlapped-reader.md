# Phase 2B-12B2 Windows Expert Reader validation

## Reader contract

The model loader validates each contiguous Expert tensor against its GGUF shard. A source resolves an Expert index to tensor base offset plus index times slice stride. The LRU cache reserves the destination and calls the same provider for Demand or Prefetch. The provider returns only after the destination is complete or the I/O has drained on failure. The existing cache owns admission, publication, invalidation and pinning.

Set `LLAMA_EXPERT_READER=sync` (default) or `overlapped-1`, `overlapped-2`, `overlapped-4` before loading a model with external Experts. The selection is process-scoped. Linux rejects Overlapped. On Windows it reopens the existing file object with buffered positional I/O and does not use the synchronous shard cursor. The Reader owns one handle per shard and one manual-reset event per lane. The lane is exclusive until completion. Its stack OVERLAPPED and the caller-owned cache buffer remain live until then. There is no additional Expert data buffer. Reader heap metadata is charged to the Pager budget. Check logged slot counts before comparing cache decisions at equal budget.

Submission and stop serialize under the Reader mutex. No cache mutex is held while waiting for a Reader lane or a Windows I/O. A request that times out after 30 seconds is cancelled and drained before returning an error. Stop wakes queued callers and requests cancellation on the shard handles. The model joins the cache worker before releasing the Reader and shard handles. Cancellation does not guarantee bounded drain time on a faulty filesystem or device. The application must keep the model alive until its contexts stop executing. Invalid range, short result and EOF produce Reader errors through the existing Pager path.

The Reader reports request and transferred bytes, demand/prefetch counts, errors, successful immediate/pending completions, cancellation attempts on timeout or observed aborts, and maximum observed pending submissions whose completions have yet to be reaped by the Reader. This count is distinct from Provider overlap and is an upper bound on instantaneous pending kernel work. Set `LLAMA_EXPERT_READER_STATS=1` for total lane queue time and submission-to-completion time. Divide summed service time by `span_ns` (first submission to last completion) for effective service concurrency. The duration includes host completion observation. In the I/O trace, the existing wait column means shard lock wait for sync and lane queue time for Overlapped. The existing API interval is submission-to-observed-completion for Overlapped. Expert wait comes from Pager or Prefetch delivery measurements and overlaps stage execution. Windows process lifetime CPU time, working set and private commit are in the stage metrics JSON.

## Intel PC-A and PC-B

Extract the same ZIP on both PCs and run from its root with UCRT64 Bash and Windows-native Python. Check `kit.json` for build settings and per-file SHA-256. Verify the kit on both PCs.

~~~bash
python distributed/reader-bench-kit.py preflight || exit
~~~

Use the existing wired LAN and SSH forwarding from PC-A. Start the tunnel in a separate terminal, substituting the same SSH login used in the earlier test.

~~~bash
ssh -N -o ExitOnForwardFailure=yes -L 50053:127.0.0.1:50053 USER_ON_PC_B@PC_B_WIRED_IP
~~~

On both PCs set the same condition and try number. Use `sync`, `overlapped-1`, `overlapped-2`, `overlapped-4`, keeping the same GGUF and Prompt A. First do a diagnostic pass with DETAIL=1. Use a separate series with DETAIL=0 for performance and rotate case order across at least three repetitions. There is no OS cache flush; `uncontrolled` is a label.

~~~bash
MODEL=/c/work/models/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf
PROMPT=/c/moe-stage-test/phase2b6-intel/user.txt
READER=sync
DETAIL=1
RUN=01
OUT="/c/moe-stage-test/phase2b12b2/${READER}-detail${DETAIL}-${RUN}"
~~~

Run Baseline on PC-A first. Start Worker on PC-B and confirm READY in `worker.ready`. Then start Coordinator on PC-A before the accept timeout.

~~~bash
# PC-A
bash distributed/run-stage-reader-validation.sh baseline "$READER" "$MODEL" "$PROMPT" "$OUT" "$DETAIL"
# PC-B (PROMPT is unused by Worker)
bash distributed/run-stage-reader-validation.sh worker "$READER" "$MODEL" "$PROMPT" "$OUT" "$DETAIL"
# PC-A
bash distributed/run-stage-reader-validation.sh coordinator "$READER" "$MODEL" "$PROMPT" "$OUT" "$DETAIL"
~~~

Copy the PC-B `worker.*` files to the matching directory on PC-A. Compare generation within each case and against the sync case. Diagnostic files include Reader counters in the logs and queue/service distributions derivable from the I/O trace. Analyze the three role metrics together.

~~~bash
cmp "$OUT/baseline.generated_tokens" "$OUT/coordinator.generated_tokens" &&
cmp "$OUT/baseline.generated.txt" "$OUT/coordinator.generated.txt" &&
cmp "/c/moe-stage-test/phase2b12b2/sync-detail${DETAIL}-${RUN}/baseline.generated_tokens" "$OUT/baseline.generated_tokens" &&
cmp "/c/moe-stage-test/phase2b12b2/sync-detail${DETAIL}-${RUN}/baseline.generated.txt" "$OUT/baseline.generated.txt"
python distributed/analyze-stage-performance.py --baseline "$OUT/baseline.metrics.json" \
  --coordinator "$OUT/coordinator.metrics.json" --worker "$OUT/worker.metrics.json"
# For DETAIL=1 only:
python distributed/analyze-expert-prefetch-latency.py --run "$OUT" --role worker --gguf "$MODEL" --output "$OUT/worker-latency.json"
python -m zipfile -c phase2b12b2-results.zip /c/moe-stage-test/phase2b12b2
python -m zipfile -t phase2b12b2-results.zip
~~~

Compare prefill wall time, Decode tokens/s, service and queue tails, Expert wait, Stage wall times, effective Reader concurrency, process CPU and memory. Use the separate diagnostic run to quantify instrumentation effects. Keep sync as the default pending real inference evidence. The roughly 16 ms publication delay in the separate Paced benchmark does not measure production submission delay.
