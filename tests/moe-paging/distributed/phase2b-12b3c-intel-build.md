# Phase 2B-12B3c Intelビルド・配布

PC-AのMSYS2 UCRT64 Bashでリポジトリルートから、以下を上から個別に実行する。各工程が成功してから次に進む。common-avx2のCPU確認は12B2／12B3bで実施済み。ConfigureとBuildは同じビルドディレクトリで再実行できる。再梱包時は `OUT` を新しい試行番号にする。Build後にソースが変わった場合は証跡を採り直す。実機の実行手順は同梱の計測文書を参照。

## 1. 環境変数設定

```bash
set -o pipefail
PROFILE=common-avx2
ISA=ON
BUILD=build-12b3c-intel-common-avx2
OUT=/c/moe-stage-test/phase2b12b3c-intel-build/01
KIT="$OUT/kit"
DIST=tests/moe-paging/distributed
PYTHON=/ucrt64/bin/python.exe
test "$MSYSTEM" = UCRT64 && test "$(g++ -dumpmachine)" = x86_64-w64-mingw32
unset CFLAGS CXXFLAGS LDFLAGS LLAMA_EXPERT_READER LLAMA_EXPERT_PREFETCH_WINDOW LLAMA_EXPERT_PREFETCH_EARLY LLAMA_EXPERT_READER_STATS
mkdir -p "$OUT"
FILTER='^test-(llama-mmap|expert-cache|external-expert|qwen3moe-(lazy|external|lru|stage|stage-tcp|stage-lan-options))$'
STAGE_FILTER='^test-qwen3moe-(external|lru|stage|stage-tcp|stage-lan-options)$'
```

## 2. ビルド証跡生成

```bash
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
```

## 3. CMake Configure

```bash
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
```

## 4. Release Build

```bash
cmake --build "$BUILD" --parallel 4 --target \
  qwen3moe-stage-tcp test-llama-mmap test-expert-cache test-external-expert \
  test-qwen3moe-lazy test-qwen3moe-stage test-backend-ops \
  2>&1 | tee "$OUT/build.log"
```

## 5. コンパイルオプション確認

```bash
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
```

## 6. Sync CTest

```bash
LLAMA_EXPERT_READER=sync LLAMA_EXPERT_PREFETCH_WINDOW=1 LLAMA_EXPERT_PREFETCH_EARLY=0 ctest --test-dir "$BUILD" --no-tests=error -R "$FILTER" --output-on-failure 2>&1 | tee "$OUT/ctest-sync.log"
```

## 7. OL2 CTest

```bash
LLAMA_EXPERT_READER=overlapped-2 LLAMA_EXPERT_PREFETCH_WINDOW=2 LLAMA_EXPERT_PREFETCH_EARLY=1 ctest --test-dir "$BUILD" --no-tests=error -R "$STAGE_FILTER" --output-on-failure 2>&1 | tee "$OUT/ctest-ol2-early.log"
```

## 8. OL4 CTest

```bash
LLAMA_EXPERT_READER=overlapped-4 LLAMA_EXPERT_PREFETCH_WINDOW=2 LLAMA_EXPERT_PREFETCH_EARLY=1 ctest --test-dir "$BUILD" --no-tests=error -R "$STAGE_FILTER" --output-on-failure 2>&1 | tee "$OUT/ctest-ol4-early.log"
```

## 9. CPU MUL_MAT_ID

```bash
"$BUILD/bin/test-backend-ops.exe" test -b CPU -o MUL_MAT_ID 2>&1 | tee "$OUT/cpu-mul-mat-id.log"
grep -F '1233/1233 tests passed' "$OUT/cpu-mul-mat-id.log"
```

## 10. exeアーキテクチャ確認

```bash
objdump -p "$BUILD/bin/qwen3moe-stage-tcp.exe" > "$OUT/stage-pe.txt"
grep -q 'file format pei-x86-64' "$OUT/stage-pe.txt"
```

## 11. 配布キット生成

```bash
"$PYTHON" "$DIST/reader-bench-kit.py" pack \
  --exe "$(cygpath -aw "$BUILD/bin/qwen3moe-stage-tcp.exe")" \
  --runtime-dir "$(cygpath -aw /ucrt64/bin)" \
  --objdump "$(cygpath -aw /ucrt64/bin/objdump.exe)" \
  --revision "$KIT_REV" --stage-build-cache "$(cygpath -aw "$BUILD/CMakeCache.txt")" \
  --output "$(cygpath -aw "$KIT")"
```

## 12. ビルド証跡追加

```bash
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
```

## 13. Preflight

```bash
"$PYTHON" "$KIT/distributed/reader-bench-kit.py" preflight
```

## 14. ZIPとSHA-256生成

```bash
ZIP="$OUT/stage-reader-kit-12b3c-intel.zip"
"$PYTHON" -m zipfile -c "$ZIP" "$KIT" &&
"$PYTHON" -m zipfile -t "$ZIP" &&
sha256sum "$ZIP" | tee "$ZIP.sha256"
```

## 15. PC-Bへの配布

```bash
# 両PCでZIPのSHA-256をPC-Aが保存した値と照合し、同じZIPを新規フォルダに展開。
sha256sum stage-reader-kit-12b3c-intel.zip
python -m zipfile -e stage-reader-kit-12b3c-intel.zip extracted-12b3c-intel
python extracted-12b3c-intel/kit/distributed/reader-bench-kit.py preflight
sha256sum extracted-12b3c-intel/kit/bin/qwen3moe-stage-tcp.exe
```
