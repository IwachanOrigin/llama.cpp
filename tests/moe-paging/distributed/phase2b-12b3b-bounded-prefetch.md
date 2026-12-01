# Phase 2B-12B3b Bounded Expert Prefetch

## Settings and ownership

The default is a synchronous Reader and the existing one-lookahead path when Prefetch Depth 1 is enabled. Set `LLAMA_EXPERT_PREFETCH_WINDOW=2` before loading the model, with a nonzero Pager budget and `LLAMA_EXPERT_READER=overlapped-2` or `overlapped-4`. Depth 0 disables both window configurations. Sync plus window 2 is unsupported. The CPU worker scans at most two additional nonempty Expert lists in the current operation and still consumes all Experts in index order.

| Reader | Window | Staging slots | Prefetch workers | Reserved Demand lanes |
|---|---:|---:|---:|---:|
| Sync, OL1, OL2, OL4 | 1 | 1 | 1 | Existing behavior |
| OL2 | 2 | 2 | 1 | 1 |
| OL4 | 2 | 2 | 2 | 1 |

The cache mutex serializes Free → Queued → Reading → Ready/Failed → Free and the transient Demand ownership marker. A queued job claimed by Demand has dispatch priority. The claiming Demand has already reserved its loading cache slot. Other Demand callers wait on that slot. Successful completion swaps the payload under the cache mutex and pins once for each caller. The Reader completion never independently observes TinyLFU or publishes a resident. A discard marker keeps Reading payloads alive until completion. Logical generations remain stable until the worker drains. A scope ends only its own jobs and waits for a claimed job to finish if another scope is consuming it. Failed jobs drain before the existing synchronous fallback. Matching a key with an incompatible size is rejected.

The extra storage is one aligned maximum Expert payload plus metadata in the same allocation as the existing slots. Resident count is derived from the same budget after accounting for both staging records and Reader metadata. OS thread stacks, file cache and process Working Set are outside Pager allocation. Reserved Reader capacity is distinct from Demand cache slots. Staging submission is nonblocking when full, with `skipped_busy` counting those skips. Routed demand can independently read through the reserved Reader lane. Demand calls with a matched pending prefetch may wait for its terminal status. Closing the model first stops/cancels Reader requests, then joins the Pager workers before destroying staging payloads.

Stage metrics include `prefetch.slots`, `peak_in_use`, `peak_queued`, `peak_reading`, `peak_ready`, `promotions`, bytes, and ready/waited deliveries. `overlap_ns` sums per-job intersections and can count overlapping jobs twice. Reader logs separate observed pending, maximum used lanes, lane contention count and wait time, and service by Demand/Prefetch. Time fields require Reader statistics or tracing. Provider concurrency is computed separately from the trace. The old single-job timing decomposition and simulator are disabled on window 2. Aggregated per-scope counters and a multi-job simulation are not available.

## PC-A native build and package

Use the 12B2 reviewed source plus 12B3a and 12B3b changes. Use MSYS2 UCRT64 Bash and the common AVX2 CPU features already checked on both Intel PCs. The build saves source state, compiler and flags, real compilation commands, test results, dependent DLLs, and per-file SHA-256. The output paths are distinct from prior phases.

```bash
(
set -euo pipefail
cd /c/work/llama.cpp                       # PC-Aのソースパスに合わせる
PROFILE=common-avx2
BUILD="build-12b3b-intel-${PROFILE}"
OUT="/c/moe-stage-test/phase2b12b3b-intel-build/${PROFILE}-01"
KIT="$OUT/kit"
DIST=tests/moe-paging/distributed
PYTHON=/ucrt64/bin/python.exe

[[ "${MSYSTEM:-}" == UCRT64 ]]
[[ "$(gcc -dumpmachine)" == x86_64-w64-mingw32 ]]
[[ "$(g++ -dumpmachine)" == x86_64-w64-mingw32 ]]
[[ "$(powershell.exe -NoProfile -Command '[Runtime.InteropServices.RuntimeInformation]::OSArchitecture' | tr -d '\r')" == X64 ]]
"$PYTHON" -c 'import sys; assert sys.platform == "win32" and sys.version_info >= (3, 11)'
grep -q LLAMA_EXPERT_READER src/llama-model.cpp
test -f "$DIST/phase2b-12b3b-bounded-prefetch.md"
grep -q LLAMA_EXPERT_PREFETCH_WINDOW src/llama-model.cpp
grep -q -- --stage-build-cache "$DIST/reader-bench-kit.py"
[[ ! -e "$BUILD" && ! -e "$OUT" ]]
case "$PROFILE" in
  common-avx2) ISA=ON ;;
  portable)    ISA=OFF ;;
  *) exit 2 ;;
esac
mkdir -p "$OUT"
REV=$(git rev-parse HEAD)
git status --porcelain=v1 > "$OUT/source-status.txt"
git diff --binary HEAD | sha256sum > "$OUT/source-diff.sha256"
git ls-files --others --exclude-standard -z |
  xargs -0 -r sha256sum > "$OUT/source-untracked.sha256"
KIT_REV="$REV"
if [[ -s "$OUT/source-status.txt" ]]; then KIT_REV="${REV}+worktree"; fi
{
  printf 'source_revision=%s\nkit_revision=%s\nprofile=%s\n' "$REV" "$KIT_REV" "$PROFILE"
  gcc --version
  g++ --version
  gcc -dumpmachine
  cmake --version
  ninja --version
  "$PYTHON" --version
} | tee "$OUT/toolchain.txt"
unset CFLAGS CXXFLAGS LDFLAGS LLAMA_EXPERT_READER LLAMA_EXPERT_READER_STATS LLAMA_EXPERT_PREFETCH_WINDOW

cmake -S . -B "$BUILD" -G Ninja \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON \
  "-DCMAKE_C_COMPILER=$(cygpath -am /ucrt64/bin/gcc.exe)" \
  "-DCMAKE_CXX_COMPILER=$(cygpath -am /ucrt64/bin/g++.exe)" \
  "-DPython3_EXECUTABLE=$(cygpath -am "$PYTHON")" \
  -DCMAKE_C_FLAGS:STRING= -DCMAKE_CXX_FLAGS:STRING= \
  -DBUILD_SHARED_LIBS=OFF -DGGML_STATIC=OFF -DGGML_LTO=OFF \
  -DGGML_BACKEND_DL=OFF -DGGML_CPU_ALL_VARIANTS=OFF -DGGML_CPU=ON \
  -DGGML_CPU_REPACK=ON -DGGML_LLAMAFILE=ON -DGGML_OPENMP=ON \
  -DGGML_NATIVE=OFF -DGGML_SSE42="$ISA" \
  -DGGML_AVX="$ISA" -DGGML_AVX2="$ISA" -DGGML_FMA="$ISA" \
  -DGGML_F16C="$ISA" -DGGML_BMI2="$ISA" \
  -DGGML_AVX_VNNI=OFF -DGGML_AVX512=OFF \
  -DGGML_AVX512_VBMI=OFF -DGGML_AVX512_VNNI=OFF -DGGML_AVX512_BF16=OFF \
  -DGGML_AMX_TILE=OFF -DGGML_AMX_INT8=OFF -DGGML_AMX_BF16=OFF \
  -DGGML_CUDA=OFF -DGGML_VULKAN=OFF -DGGML_RPC=OFF \
  -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=ON -DLLAMA_BUILD_TOOLS=ON \
  -DLLAMA_OPENSSL=ON -DLLAMA_BUILD_MTMD=OFF -DLLAMA_BUILD_UI=OFF \
  2>&1 | tee "$OUT/configure.log"

cmake --build "$BUILD" --parallel 4 --target \
  qwen3moe-stage-tcp test-llama-mmap test-expert-cache test-external-expert \
  test-qwen3moe-lazy test-qwen3moe-stage test-backend-ops \
  2>&1 | tee "$OUT/build.log"
ninja -C "$BUILD" -t commands qwen3moe-stage-tcp > "$OUT/stage-build-commands.txt"
grep -E '^(BUILD_SHARED_LIBS|CMAKE_(BUILD_TYPE|C_COMPILER|CXX_COMPILER|C_FLAGS(_RELEASE)?|CXX_FLAGS(_RELEASE)?)|GGML_(STATIC|LTO|NATIVE|CPU(_REPACK|_ALL_VARIANTS)?|SSE42|AVX[[:alnum:]_]*|AMX_[[:alnum:]_]+|FMA|F16C|BMI2|OPENMP|OPENMP_ENABLED|BACKEND_DL|LLAMAFILE)):' \
  "$BUILD/CMakeCache.txt" > "$OUT/build-options.txt"
grep -q '^GGML_OPENMP_ENABLED:INTERNAL=ON$' "$OUT/build-options.txt"
if grep -Eq -- '(-march=native|-mtune=native|-mavxvnni|-mavx512|-mamx)' "$OUT/stage-build-commands.txt"; then
  echo 'Unexpected CPU-specific flag. Review stage-build-commands.txt.' >&2
  exit 1
fi
if [[ "$ISA" == ON ]]; then
  for flag in -msse4.2 -mavx -mavx2 -mfma -mf16c -mbmi2; do
    grep -Fq -- " $flag " "$OUT/stage-build-commands.txt"
  done
fi

FILTER='^(test-llama-mmap|test-expert-cache|test-external-expert|test-qwen3moe-(lazy|external|lru|stage|stage-tcp|stage-lan-options))$'
LLAMA_EXPERT_READER=sync ctest --test-dir "$BUILD" --no-tests=error \
  -R "$FILTER" --output-on-failure 2>&1 | tee "$OUT/ctest-sync.log"
for mode in overlapped-2 overlapped-4; do
  LLAMA_EXPERT_READER="$mode" LLAMA_EXPERT_PREFETCH_WINDOW=2 ctest --test-dir "$BUILD" --no-tests=error \
  -R '^test-qwen3moe-(external|lru|stage|stage-tcp|stage-lan-options)$' \
  --output-on-failure 2>&1 | tee "$OUT/ctest-${mode}-window2.log"
done
"$BUILD/bin/test-backend-ops.exe" test -b CPU -o MUL_MAT_ID 2>&1 | tee "$OUT/cpu-mul-mat-id.log"
grep -Fq '1233/1233 tests passed' "$OUT/cpu-mul-mat-id.log"

objdump -p "$BUILD/bin/qwen3moe-stage-tcp.exe" > "$OUT/stage-pe.txt"
grep -q 'file format pei-x86-64' "$OUT/stage-pe.txt"
"$PYTHON" "$DIST/reader-bench-kit.py" pack \
  --exe "$(cygpath -aw "$BUILD/bin/qwen3moe-stage-tcp.exe")" \
  --runtime-dir "$(cygpath -aw /ucrt64/bin)" \
  --objdump "$(cygpath -aw /ucrt64/bin/objdump.exe)" \
  --revision "$KIT_REV" --stage-build-cache "$(cygpath -aw "$BUILD/CMakeCache.txt")" \
  --output "$(cygpath -aw "$KIT")"

# 既存キットの構成とpreflightを維持し、ネイティブビルドの補足証跡を追加する。
"$PYTHON" - "$(cygpath -aw "$KIT")" "$(cygpath -aw "$OUT")" <<'PY'
import hashlib, json, shutil, sys
from pathlib import Path

kit, out = map(Path, sys.argv[1:])
manifest = kit / "kit.json"
data = json.loads(manifest.read_text(encoding="utf-8"))
for name in ("toolchain.txt", "build-options.txt", "source-status.txt",
             "source-diff.sha256", "source-untracked.sha256"):
    dest = kit / "build-evidence" / name
    dest.parent.mkdir(exist_ok=True)
    shutil.copyfile(out / name, dest)
    with dest.open("rb") as stream:
        data["files"][dest.relative_to(kit).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
manifest.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
PY

(
  cd "$OUT"
  "$PYTHON" kit/distributed/reader-bench-kit.py preflight
  "$PYTHON" -m zipfile -c stage-reader-kit-12b3b-intel.zip kit
  "$PYTHON" -m zipfile -t stage-reader-kit-12b3b-intel.zip
  sha256sum stage-reader-kit-12b3b-intel.zip > stage-reader-kit-12b3b-intel.zip.sha256
  cat stage-reader-kit-12b3b-intel.zip.sha256
)
)
```

## Both PCs

Copy the kit ZIP and its SHA-256 file to PC-B. On each PC:

```bash
(
set -euo pipefail
sha256sum -c stage-reader-kit-12b3b-intel.zip.sha256
mkdir extracted-12b3b-intel
python -m zipfile -e stage-reader-kit-12b3b-intel.zip extracted-12b3b-intel
cd extracted-12b3b-intel/kit
python distributed/reader-bench-kit.py preflight
sha256sum bin/qwen3moe-stage-tcp.exe
)
```

## Wired diagnostic and performance runs

On PC-A, start the SSH tunnel in a separate terminal:

```bash
ssh -N -o ExitOnForwardFailure=yes -L 50053:127.0.0.1:50053 USER_ON_PC_B@PC_B_WIRED_IP
```

Use one run folder per condition and attempt. Set the same variables on both PCs from the extracted kit root. Run A, B, C, D, E with DETAIL=1 before performance runs.

```bash
MODEL=/c/work/models/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf
PROMPT=/c/moe-stage-test/phase2b6-intel/user.txt
CASE=A
DETAIL=1
RUN=01
case "$CASE" in
 A) READER=sync; WINDOW=1 ;;
 B) READER=overlapped-2; WINDOW=1 ;;
 C) READER=overlapped-2; WINDOW=2 ;;
 D) READER=overlapped-4; WINDOW=1 ;;
 E) READER=overlapped-4; WINDOW=2 ;;
esac
OUT="/c/moe-stage-test/phase2b12b3b-intel/${CASE}-detail${DETAIL}-${RUN}"
SCRIPT=distributed/run-stage-reader-validation.sh
```

```bash
# PC-A:
bash "$SCRIPT" baseline "$READER" "$MODEL" "$PROMPT" "$OUT" "$DETAIL" "$WINDOW"
# PC-B:
bash "$SCRIPT" worker "$READER" "$MODEL" "$PROMPT" "$OUT" "$DETAIL" "$WINDOW"
# PC-A after PC-B writes READY into worker.ready:
bash "$SCRIPT" coordinator "$READER" "$MODEL" "$PROMPT" "$OUT" "$DETAIL" "$WINDOW"
```

Worker Accept and response timeouts remain 300 seconds. Copy `worker.*` from PC-B into the matching PC-A directory. Compare generated bytes within each pair and to the sync reference for that series:

```bash
(
set -euo pipefail
REF="/c/moe-stage-test/phase2b12b3b-intel/A-detail${DETAIL}-${RUN}"
for suffix in generated_tokens generated.txt; do
  cmp "$OUT/baseline.$suffix" "$OUT/coordinator.$suffix"
  cmp "$REF/baseline.$suffix" "$OUT/baseline.$suffix"
done
python distributed/analyze-stage-performance.py --baseline "$OUT/baseline.metrics.json" \
  --coordinator "$OUT/coordinator.metrics.json" --worker "$OUT/worker.metrics.json"
if [[ $DETAIL == 1 ]]; then
  python distributed/analyze-expert-prefetch-latency.py --run "$OUT" --role worker --gguf "$MODEL" --output "$OUT/worker-latency.json"
fi
)
```

Check Expert order, Reader errors and transferred bytes, pending, wait and peak allocated bytes before running performance comparisons. For DETAIL=0 row order use A B C D E in repetition 01, C D E A B in 02, and E A B C D in 03. In rotated repetitions, run the byte comparison after condition A has finished. Keep the same condition on all roles within a trial, with 512 MiB per process, two CPU threads and 64 generated tokens. Keep failed logs and use a new RUN value for retries.

```bash
python -m zipfile -c phase2b12b3b-intel-results.zip /c/moe-stage-test/phase2b12b3b-intel
python -m zipfile -t phase2b12b3b-intel-results.zip
sha256sum phase2b12b3b-intel-results.zip > phase2b12b3b-intel-results.zip.sha256
```
