# Phase 2B-12B3a Expert request concurrency

## Current scheduling

- `ggml-cpu.c` groups the current `MUL_MAT_ID` IDs into per-Expert row lists before the worker barrier. The nonempty expert indices are already known for this tensor and batch. The CPU then consumes them in ascending Expert index order. Worker 0 obtains one synchronous lease and publishes the data pointer to the other workers. After the compute barrier it releases the lease. Other tensors, layers and future tokens have separate routing boundaries.
- Worker 0 currently submits one next Expert after acquiring the current one. `llama_expert_cache::try_prefetch` stores one job and one separate staging buffer for the whole model. One worker runs `prefetch_loop`, calls the Reader with the cache mutex unlocked and retains the staging buffer until the call returns. Depth 1 describes that one lookahead job, not a Reader lane count.
- A Demand miss observes TinyLFU and reserves a loading cache slot in `acquire` before waiting for a matching Prefetch. A ready Prefetch's payload is swapped into that slot and pinned under the cache mutex. An in-flight Prefetch for a different key can be discarded, but its staging buffer remains owned until completion. On a synchronous miss the Reader runs with the cache mutex released. The sync provider holds its shard mutex during seek/read. The Overlapped Reader serializes submission against stop using its own mutex and waits for completion outside it.
- As a result, a single graph usually alternates synchronous Demand, one Prefetch during compute, and Demand waiting for that Prefetch. More Reader lanes do not themselves produce more jobs. Multiple contexts can enter the Reader independently, so a peak of one is a workload observation, rather than a process-wide invariant.

Intel Phase 12B2 evidence is as supplied in the task: 36 successful Overlapped processes at peak pending 1, 31 matching generation results, and Prefetch consumption waited more than 99% per Stage. The supplied archive path was denied by the host after file permission was granted, so the raw data and reported median rates were not independently reconciled. Wait incidence alone cannot determine the time saved by overlap.

## Narrow design for a subsequent experiment

There are already at least two eligible future Expert requests whenever the active row lists contain two further distinct Experts in the same tensor operation. The smallest safe proposal is to submit those two keys from worker 0 after the current lease is acquired. Keep arithmetic and consumption order unchanged. Existing cache code has a single scope/status/job record, a single staging payload and a discard-on-other-key path. Raising Depth or calling `try_prefetch` twice would discard or suppress the second request.

Use two fixed staging records, each with independent key, scope, generation, payload and terminal state. Match by full Expert key and byte count before submission. Include loading cache slots, the TinyLFU bypass slot and all staging records in duplicate detection. Retain the current TinyLFU observation/decision point in synchronous Demand acquire. Completion may wake Demand but never observes TinyLFU, evicts, or independently publishes a resident. Upon a matching Demand, raise its priority and transfer the payload to the slot reserved by Demand after terminal completion. Other contexts may wait on that key without taking ownership. A failed prefetch follows the existing explicit recovery path after the old read has drained.

Keep at most one of the two Overlapped lanes eligible for speculative work until the current graph has a matching Demand to promote, or use a separate reserved Demand lane. This preserves Demand capacity. Two simultaneous speculative reads with an independent reserved lane would require at least three Reader lanes, so test with OL4 if that variant is needed. A matching queued Demand should consume the reservation ahead of speculative work. An acquire for a different key must be able to use the synchronous Demand path even if staging is full. Use a predicate and count/timestamp waits to avoid unbounded work. Keep distinct Ready jobs for later keys in the same scope; at scope finish, cancel/drain only its own jobs. Stale completions can release their reservation but must pass the generation check before publication.

The supplied 512 MiB case had 414 resident slots and one TinyLFU bypass transient, plus the separate Depth 1 staging area. For two jobs, charge one more aligned maximum-size payload and its metadata, then recalculate resident count using the existing budget helper. Report the measured resident delta with the equal-budget comparison. For an equal-resident control, reduce resident capacity on the reference, keeping the same admission policy. The current change adds no runtime slots, buffers, workers or scheduling.

## Diagnostics and tests

The Reader test substitutes only the three Windows kernel I/O calls in the test executable. It issues two pending reads and a lane waiter, stops, delivers one cancelled and one successful completion, checks buffer lifetime and one reap per request, then reinitializes and verifies immediate completion. Production keeps direct Win32 calls. Existing real-file tests compare split shard, sparse 64-bit offset, short reads and EOF. Keep kernel cancellation behavior and synthetic cancellation coverage separate.

The prefetch analyzer emits Provider peak and time-average concurrency over first begin to last end, split by Demand and Prefetch call count and accumulated duration. These intervals include queue and API work. Use Reader log `peak_observed_pending` for observed in-flight kernel requests and Reader service/span for its time-average service concurrency. The two are distinct from outstanding queued or staged work. Existing metrics retain prefill/decode, wait/overlap, Ready/Waited, duplicate/skip counts, slot counts, allocated bytes and I/O failures. For a two-job experiment add queued+reading+ready high-water marks, promotion count, lane/staging contention and wait distributions; an existing lock-wait duration alone does not establish backpressure.

## Build and compare on Intel

Use the 12B2 Intel native build procedure with `common-avx2` after confirming the CPU features on both hosts. Use a fresh build directory and result root (for example `build-12b3a-intel-common-avx2` and `/c/moe-stage-test/phase2b12b3a-intel-build/01`). Keep `GGML_NATIVE=OFF`, the common ISA flags, dependencies, and per-file SHA-256 steps from that procedure. Use one binary for both machines. The essential build and test commands from UCRT64 in the repository root are:

```bash
(
set -euo pipefail
B=build-12b3a-intel-common-avx2
OUT=/c/moe-stage-test/phase2b12b3a-intel-build/01
DIST=tests/moe-paging/distributed
[[ ! -e "$B" && ! -e "$OUT" ]]
mkdir -p "$OUT"
cmake -S . -B "$B" -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  -DBUILD_SHARED_LIBS=OFF -DGGML_STATIC=OFF -DGGML_LTO=OFF -DGGML_BACKEND_DL=OFF \
  -DGGML_CPU=ON -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON -DGGML_OPENMP=ON \
  -DGGML_NATIVE=OFF -DGGML_SSE42=ON -DGGML_AVX=ON -DGGML_AVX2=ON -DGGML_FMA=ON -DGGML_F16C=ON -DGGML_BMI2=ON \
  -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF \
  -DGGML_AMX_TILE=OFF -DGGML_AMX_INT8=OFF -DGGML_AMX_BF16=OFF -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_RPC=OFF \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_UI=OFF \
  -DLLAMA_OPENSSL=ON "-DPython3_EXECUTABLE=$(cygpath -am /ucrt64/bin/python.exe)" | tee "$OUT/configure.log"
cmake --build "$B" --parallel 4 --target qwen3moe-stage-tcp test-llama-mmap test-expert-cache \
  test-external-expert test-qwen3moe-lazy test-qwen3moe-stage test-backend-ops
LLAMA_EXPERT_READER=sync ctest --test-dir "$B" --no-tests=error -R '^(test-llama-mmap|test-expert-cache|test-external-expert|test-qwen3moe-)' \
  --output-on-failure | tee "$OUT/ctest-sync.log"
LLAMA_EXPERT_READER=overlapped-2 ctest --test-dir "$B" --no-tests=error -R '^test-qwen3moe-(external|lru|stage|stage-tcp|stage-lan-options)$' \
  --output-on-failure | tee "$OUT/ctest-ol2.log"
"$B/bin/test-backend-ops.exe" test -b CPU -o MUL_MAT_ID | tee "$OUT/cpu-mul-mat-id.log"
grep -Fq '1233/1233 tests passed' "$OUT/cpu-mul-mat-id.log"
REV=$(git rev-parse HEAD)
if [[ -n "$(git status --porcelain)" ]]; then REV="${REV}+worktree"; fi
/ucrt64/bin/python.exe "$DIST/reader-bench-kit.py" pack \
  --exe "$(cygpath -aw "$B/bin/qwen3moe-stage-tcp.exe")" --runtime-dir "$(cygpath -aw /ucrt64/bin)" \
  --objdump "$(cygpath -aw /ucrt64/bin/objdump.exe)" --revision "$REV" \
  --stage-build-cache "$(cygpath -aw "$B/CMakeCache.txt")" --output "$(cygpath -aw "$OUT/kit")"
cd "$OUT"
/ucrt64/bin/python.exe kit/distributed/reader-bench-kit.py preflight
/ucrt64/bin/python.exe -m zipfile -c stage-reader-kit-12b3a-intel.zip kit
/ucrt64/bin/python.exe -m zipfile -t stage-reader-kit-12b3a-intel.zip
sha256sum stage-reader-kit-12b3a-intel.zip > stage-reader-kit-12b3a-intel.zip.sha256
)
```

On each PC preflight the extracted kit and compare the ZIP and EXE SHA-256. Use the existing wired SSH tunnel and the 12B2 baseline→worker READY→coordinator procedure. Test sync and OL2 controls first, using `OUT=/c/moe-stage-test/phase2b12b3a-intel/${READER}-detail${DETAIL}-${RUN}` for each trial. Launch the same roles via `bash distributed/run-stage-reader-validation.sh ROLE "$READER" "$MODEL" "$PROMPT" "$OUT" "$DETAIL"`. The Runner now defaults Worker accept timeout to 300 seconds. Existing file prefixes are protected by noclobber. Keep failed logs and choose a new `RUN` for a retry. The response timeout and protocol are unchanged. Analyze `DETAIL=1` separately from performance repetitions. Collect all role files and compare token IDs and text as in 12B2.
