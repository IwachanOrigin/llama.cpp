# Phase 2B-12B3c Intel実機計測

PC-AとPC-Bで同じIntel common-avx2キットのSHA-256とPreflightを確認し、展開したキットのルートから実行する。ビルド・配布のコマンドは同梱のビルド手順に記載。

## 比較条件

| 条件 | Reader | Window | Early | 予算 MiB |
|---|---|---:|---:|---:|
| A | Sync | 1 | 0 | 512 |
| C | OL2 | 2 | 0 | 512 |
| E | OL4 | 2 | 0 | 512 |
| F | OL2 | 2 | 1 | 512 |
| G | OL4 | 2 | 1 | 512 |
| H | Sync | 1 | 0 | 511 |

Hは容量対照。512 MiBで414 Resident、511 MiBで413 Residentになることを各Stageのログで確認し、スロット数が一致する場合に限って同一Resident比較として扱う。512 MiB比較の集計と分ける。

Earlyは最初の非空Expertを同期取得する直前に、確定済みの後続2件までを従来のScopeへ登録する。そのExpertの取得後には同じ候補を再登録しない。以降は従来のWindow 2と同じ。予約Demandレーン、TinyLFU、Barrier、Lease契約は共通。Depth 0では無効。Window 1または同期Readerとの組み合わせではEarlyを有効にできない。Miss-awareな走査は別実験とし、候補の数え方は従来どおり。

## PC-Aのトンネル

```bash
ssh -N -o ExitOnForwardFailure=yes -L 50053:127.0.0.1:50053 USER_ON_PC_B@PC_B_WIRED_IP
```

## 両PCの条件設定

```bash
MODEL=/c/work/models/qwen3-30b-a3b/Qwen3-30B-A3B-Q4_K_M.gguf
PROMPT=/c/moe-stage-test/phase2b6-intel/user.txt
CASE=A
DETAIL=1
RUN=01
BUDGET=512
EARLY=0
case "$CASE" in
  A) READER=sync; WINDOW=1 ;;
  C) READER=overlapped-2; WINDOW=2 ;;
  E) READER=overlapped-4; WINDOW=2 ;;
  F) READER=overlapped-2; WINDOW=2; EARLY=1 ;;
  G) READER=overlapped-4; WINDOW=2; EARLY=1 ;;
  H) READER=sync; WINDOW=1; BUDGET=511 ;;
esac
ROOT=/c/moe-stage-test/phase2b12b3c-intel
OUT="$ROOT/${CASE}-detail${DETAIL}-${RUN}"
SCRIPT=distributed/run-stage-reader-validation.sh
```

## 役割別コマンド

PC-AでBaselineを終えてから、PC-BでWorkerを起動する。WorkerのREADY確認後、PC-AでCoordinatorを起動する。Accept Timeoutは300000 ms。

```bash
# PC-A
bash "$SCRIPT" baseline "$READER" "$MODEL" "$PROMPT" "$OUT" "$DETAIL" "$WINDOW" "$EARLY" "$BUDGET"
# PC-B
bash "$SCRIPT" worker "$READER" "$MODEL" "$PROMPT" "$OUT" "$DETAIL" "$WINDOW" "$EARLY" "$BUDGET"
# PC-A、worker.readyのREADYを確認後
bash "$SCRIPT" coordinator "$READER" "$MODEL" "$PROMPT" "$OUT" "$DETAIL" "$WINDOW" "$EARLY" "$BUDGET"
```

## 正当性確認と性能反復

PC-BのWorkerファイルを分析用のPC-Aコピーに合わせてから実行する。診断試行で生成一致、Expert順序、バイト数、予算、Readerエラーを確認する。性能はDETAIL=0を各3回。実施順序を記録し、A C E F G、E F G A C、G A C E Fの順で交代する。Hは独立した追加条件として記録する。失敗時は新しいRUNを選ぶ。

```bash
REF="$ROOT/A-detail${DETAIL}-${RUN}"
cmp "$OUT/baseline.generated_tokens" "$OUT/coordinator.generated_tokens" &&
cmp "$OUT/baseline.generated.txt" "$OUT/coordinator.generated.txt" &&
cmp "$REF/baseline.generated_tokens" "$OUT/baseline.generated_tokens" &&
cmp "$REF/baseline.generated.txt" "$OUT/baseline.generated.txt" &&
python distributed/analyze-stage-performance.py --baseline "$OUT/baseline.metrics.json" \
  --coordinator "$OUT/coordinator.metrics.json" --worker "$OUT/worker.metrics.json"
```

DETAIL=1の各Stageで実行する。WorkerはCoordinator CSVが必要。

```bash
for ROLE in baseline coordinator worker; do
  python distributed/analyze-expert-prefetch-latency.py --run "$OUT" --role "$ROLE" \
    --gguf "$MODEL" --output "$OUT/$ROLE-prefetch.json" || break
done
```

`phase_timeline`は消費先のPrefill／Decodeに帰属する。Provider累積、和集合、並行区間、観測された演算との交差、Prefetch由来のDemand待ちを別々に報告する。Depth 0は同一phaseの最初と最後の観測点の間の空白を含み、通信時間そのものではない。ファイルAPIは分布で報告し、Provider和集合をカーネルI/OやSSDキュー深度として扱わない。ステージング充足率は配信済み要求だけの登録からDemand到達／待機終了までの下限で、未配信要求やPayload Swapの正確な時刻は含まない。連続する同一Tensorのアクセスを一つの列として集計し、独立した演算IDを推定しない。

## 回収

各PCで、相手のログを混ぜる前の出力を別ZIPで保存する。ZIPを分析用に統合するときは同じ条件・試行のパスを合わせ、既存ファイルのハッシュが異なる重複は拒否する。

```bash
HOST=PC-A  # PC-BではPC-B
ZIP="phase2b12b3c-intel-results-${HOST}.zip"
test ! -e "$ZIP" &&
python -m zipfile -c "$ZIP" "$ROOT" &&
python -m zipfile -t "$ZIP" &&
sha256sum "$ZIP" | tee "$ZIP.sha256"
```
