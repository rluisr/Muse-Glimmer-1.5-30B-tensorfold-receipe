# Muse Glimmer 1.5 30B — TensorFold CUDA / NVFP4 W4A4

[English](README.md) | **日本語**

![Muse Glimmer 1.5 30B | TensorFold NVFP4 W4A4 + DFlash-2 | 一般生成6題の中央値 145.86 tok/s、旧 llama.cpp Q4_K 比 1.93 倍](assets/og.png)

[変換済みモデル（Hugging Face）](https://huggingface.co/rariruluis/Muse-Glimmer-1.5-30B-abliterated-TensorFold-NVFP4) · [TensorFold パッチ](muse-quant.patch) · [実測データ](results/) · [再測定用コード](bench/)

RTX PRO 6000 Blackwell Max-Q 96 GB 1 枚で、英日翻訳 24 件の処理時間は llama.cpp の 33.976 秒から **22.942 秒** に短縮した。一般生成 6 題の速度の中央値は **75.73 → 145.86 tok/s（1.93 倍）**。効果は入力と出力に依存する。以前の配信構成とは基にした重みも異なる。

このパッチは [TensorFold `c1b50a18`](https://github.com/ashhart/TensorFold/tree/c1b50a18c86cddec26664f6607b8b61b9de65dfd) に適用する。重みは [mrfakename 版](https://huggingface.co/mrfakename/Muse-Glimmer-1.5-30B-abliterated/tree/ab706eaaf09371da243405ac1c270a35347b28ca) から変換した。公式 [DFlash-2 補助モデル](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-assistant/tree/f8417c127ef82fd30337acd210ea2a89c9f9f65c) は別途ダウンロードする。テキスト専用で、CUDA の実装は SM 120 に限定している。

## 起動

検証環境は Ubuntu 24.04.5 x86-64、NVIDIA ドライバ 620.70.06、GPU 電力上限 300 W、RAM 78 GiB。`git`、`bash`、`g++`、`patch`、`curl`、`tar`、`xz-utils`、`openssl`、Python 3.11 以降、[Hugging Face CLI](https://huggingface.co/docs/huggingface_hub/guides/cli) を用意する。ビルドとモデルのダウンロードに十分な空き容量を確保する。変換済みの本体と補助モデルだけで約 25.1 GB ある。`build.sh` は Zig 0.17.0、CUDA 13.1.1 のビルド用パッケージ、TensorFold をダウンロードして SHA-256 を確認し、ホストテストとビルドを実行する。CUDA ライブラリの利用には NVIDIA のライセンスが適用される。

```bash
git clone https://github.com/rluisr/Muse-Glimmer-1.5-30B-tensorfold-receipe.git
cd Muse-Glimmer-1.5-30B-tensorfold-receipe
./build.sh
hf download rariruluis/Muse-Glimmer-1.5-30B-abliterated-TensorFold-NVFP4 \
  --revision 7a97fda9cf91cfef3b23f401ad74d880f9e9fc29 --local-dir model
hf download meta-models/Muse-Glimmer-1.5-30B-assistant \
  --revision f8417c127ef82fd30337acd210ea2a89c9f9f65c --local-dir assistant \
  --include config.json --include model.safetensors --include LICENSE --include USAGE_POLICY.md
(cd model && sha256sum -c ../model.sha256)
(cd assistant && sha256sum -c ../assistant.sha256)
(umask 077; test -s .key || openssl rand -hex 32 > .key)
./serve.sh
```

`serve.sh` は `127.0.0.1:8080` で API キーを必須にし、1,048,576 トークン × 2 枠、BF16 KV、出力の既定上限 16,384、`reasoning_effort=low` で起動する。入力と生成上限に加えて 16 トークンの余白が必要なため、既定の出力上限では 1,032,176 トークンまで入力できる。短い入力だけを試す場合は `CONTEXT=65536 ./serve.sh` で KV の確保量を減らせる。`API_KEY_FILE` で既存の鍵も指定できる。

別のシェルから同じディレクトリで実行する。最初のリクエストで `391` が返ることを確認する。

```bash
export OPENAI_API_KEY="$(< .key)"
base=http://127.0.0.1:8080
model=muse-glimmer-1.5-30b-abliterated-nvfp4
curl -fsS "$base/v1/chat/completions" -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H 'Content-Type: application/json' \
  -d '{"model":"muse-glimmer-1.5-30b-abliterated-nvfp4","messages":[{"role":"user","content":"17×23の答えを数字だけで。"}],"temperature":0,"max_tokens":256}'
python3 bench/quality.py "$base" /tmp/quality.json --mixed
python3 bench/varied.py "$base" /tmp/varied.json
python3 bench/compare.py --base "$base" --model "$model" --label w4a4 --draft-off --out /tmp/plain.json
python3 bench/compare.py --base "$base" --model "$model" --label dflash2 --out /tmp/draft.json
```

次のコマンドで入力、生成トークン列、投機の動作を確認できる。速度の比較ではサーバーを専有し、前後に `--draft-off` の計測を置く。

```bash
python3 - <<'PY'
import json
from pathlib import Path

def outputs(label, draft):
    report = json.loads(Path(f"/tmp/{label}.json").read_text())
    runs = [s for batch in report["performance"] for s in batch["runs"]]
    assert len(runs) == 24
    assert all(s["tokens"] == 96 and s["cached_tokens"] == 0 for s in runs)
    assert all(s["runtime"]["drafts"] == draft == bool(s["speculative"]["drafted"]) for s in runs)
    return [(s["prompt_sha256"], s["runtime"]["token_sha256"]) for s in runs]

assert outputs("plain", False) == outputs("draft", True)
print("24/24 matched")
PY
```

`draft: false` で個々のリクエストの投機を止められる。補助モデルの読み込み自体を省く場合は `serve.sh` の `MUSE_DRAFT` の指定を削除し、起動引数に `--no-drafts` を追加する。`quality.py` は `--mixed` を `--plain` に置き換え、`varied.py` にも `--plain` を付ける。

## 同じ GPU での比較

| 配信構成 | 短文 TTFT (ms) | 短文生成 (tok/s) | 2 件 TTFT (ms) | 2 件の各生成 (tok/s) | 2 件合計 (tok/s) | 長文 TTFT (ms) | 長文生成 (tok/s) | 24 件 (秒) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 旧 llama.cpp Q4_K | 292.9 | 78.99 | 373.2 | 72.21 | 113.88 | 1,251.5 | 76.39 | 33.976 |
| TensorFold EXL3 | 275.7 | 43.69 | 491.8 | 37.50 | 63.45 | 1,916.4 | 41.33 | 58.136 |
| TensorFold W4A16 | 230.5 | 48.63 | 413.6 | 41.08 | 70.41 | 1,551.5 | 45.71 | 51.238 |
| W4A4 投機なし（対照） | 87.1 | 71.60 | 139.2 | 67.63 | 124.33 | 436.6 | 66.24 | 28.980 |
| W4A4 + DFlash-2（本番） | 75.7 | 86.79 | 131.8 | 78.28 | 140.49 | 427.5 | 105.61 | 22.942 |

最初の 1 トークンを含む合計時間で比べると、従来の llama.cpp に対して **1.48 倍**。6 周の各周で 1.41～1.56 倍だった。速度はサーバーと同じマシンで HTTP API に直接リクエストを送って測定した。旧版は llama.cpp b13494、[Q4_K](https://huggingface.co/joaoalvarenga/Muse-Glimmer-1.5-30B-GGUF-uncensored/tree/6f336a8c48a080c430df90e3987da1d4f4e41495)、Flash Attention、FP16 KV。EXL3 は [SharkQuant 5.0 bpw](https://huggingface.co/SharkQuant/Muse-Glimmer-1.5-30B-Abliterated-EXL3-5.0bpw/tree/7dccb7fcce94cf4d7b64cbbbc7febeac9a2c7ff8) を TensorFold で読み込んだ値。W4A16 は開発途中の実装で測定した。

短文は 398～403 入力、長文は 3,683～3,688 入力。短文 1 件、短文 2 件同時、長文 1 件を 6 周、毎回 96 トークンで打ち切った。ウォームアップ後の中央値を示す。入力のキャッシュは使用していない。温度 0、思考は low。TTFT は思考を含む最初の非空 SSE までの時間で、同時送信時は遅い方。生成速度は 95 を最初と最後の非空 SSE の時間差で割った推定値。投機で複数トークンが 1 チャンクにまとまる場合がある。2 件合計は 192 を最初の送信から最後のデータまでの秒数で割った。24 件は 18 組の経過時間の合計で、起動時間を含まない。

## 一般生成 6 題（tok/s）

| 課題 | 旧 Q4_K | EXL3 | W4A16 | W4A4 | W4A4 + DFlash-2 |
|---|---:|---:|---:|---:|---:|
| Python | 75.71 | 42.39 | 47.29 | 69.39 | 117.53 |
| 旅行 | 75.75 | 42.62 | 47.34 | 69.26 | 102.59 |
| SQL | 75.90 | 42.64 | 47.34 | 69.35 | 174.20 |
| 創作 | 75.88 | 42.62 | 47.33 | 69.20 | 115.21 |
| 数学 | 75.24 | 42.65 | 47.34 | 69.20 | 178.59 |
| 稼働率 | 75.15 | 42.64 | 47.33 | 69.14 | 175.93 |
| 生成速度の中央値 | 75.73 | 42.63 | 47.33 | 69.23 | 145.86 |
| 入力処理込み | 72.55 | 42.03 | 46.73 | 68.94 | 134.63 |

同じ W4A4 でも、補助モデルの提案をどの程度採用できるかで効果が変わる。旅程は 1 回の検証あたり 2.28 トークン、数学は 4.18 トークン進んだ（最初の 1 トークンを除いた生成数を `spec.rounds` で割った値）。

一般生成では Python・旅程・SQL・創作・数学・稼働率を各 1 件、最大 256 トークン生成した。生成速度はサーバーの報告値。入力処理込みは 6 件の総生成数を総経過時間で割った。速度試験の出力には思考中に打ち切られたものがある。回答の正しさは別の 12 問を使い、貪欲生成 2 周と温度 0.6 の 2 並列 4 件、計 28 件で確認した。

### 配布版と本番の検証結果

変換済みの重みを直接読み、投機なし → あり → なしの順で翻訳 24 件を測定すると、28.980 → 23.337 → 29.202 秒だった。配布手順から再ビルドした `draft-recipe` は 23.269 秒。本番単独の 22.942 秒は旧 llama.cpp と比べて 32.5% 短く、6 周とも短縮した。本番の生成 2,280 トークン（各リクエストの先頭を除く）に対して検証 1,127 回、候補 6,902、採用 1,153 だった。候補数には履歴からのコピーも含む。

起動時に BF16 から変換した版、変換済み版、再ビルド版、本番で翻訳 24 件と一般生成 6 題のトークン列が一致した。同じ W4A4 で投機の有無を変えても出力が一致し、投機を無効にした 2 回の対照では候補数がいずれも 0 だった。BF16 との出力一致は検証していない。

本番の回帰試験は 28/28 件に正答した。2 枠で投機の設定を組み合わせた 18 件、温度 0.6・固定シードの追加 3 題も単独・投機なしの出力と一致した。後者の生成速度中央値は旧 Q4_K で 75.46、W4A4 で 66.00、W4A4 + DFlash-2 で 162.49 tok/s。短いテストであり、モデル全般の正答率を表す値ではない。

起動後に GPU プロセスが使った VRAM は旧 Q4_K で 42,878 MiB、W4A16 で 46,530 MiB、W4A4 + DFlash-2 で 52,104 MiB だった。W4A4 は重みと入力活性を 4 ビット化する。補助モデルと 2 枠分の BF16 KV も含めた総量は旧構成を上回る。

技術解説の連続生成では `deadline_s=30.1` を指定し、サーバー計測で 30.12 秒、4,729 トークン、156.99 tok/s。終了理由は `deadline`。翻訳 24 件の計測中、GPU の SM クロックの中央値は 1,980 MHz、電力の中央値は 300.0 W、空き VRAM の最小値は 45,200 MiB だった。

## GPU で時間のかかった処理

Nsight Systems 2025.5.2 で CUDA カーネルを計測した。短文を 1 トークンずつ生成したとき、旧 W4A16 の 21.11 ms のうち行列積は 12.42 ms、RoPE と KV 書き込みは 3.38 ms、残差の正規化は 2.83 ms だった。GPU 内コピーで測った帯域は 1,470.83 GB/s。1 回に約 16.85 GB の重みを読むと仮定すると、投機なしの目安は約 87 回/秒になる。

1～32 行は SM 120a のブロックスケール付き FP4 MMA、33～512 行は cuBLASLt を使う。各位置の三角関数をヘッド間で共有し、残差正規化でレジスタの値を再利用した。初期 W4A4 の最適化後は 14.13 ms/回、うち FP4 行列積は 10.19 ms。さらに DFlash-2 で複数の候補をまとめて検証し、本体の重みを読む回数を減らした。2 枠の補助モデルの行列積をまとめ、Attention と採用判定は枠ごとに分けた。投機の有無による出力差を防ぐため、検証と単独生成の両方で同じ `win.decode` を使う。

`checks.json` の `measurements.production` は翻訳 24 件とウォームアップの間、約 200 ms ごとに採った GPU のクロック・消費電力・温度・空き VRAM。`deployment.sha256` は配信時のバイナリ、`deployment.recipe_binaries` は再ビルド時の値で、コンパイルパスやビルド ID などにより異なる場合がある。

プロファイルの集計は [profiles.json](results/profiles.json)、各リクエストの時刻とトークン列のハッシュは [runs.json](results/runs.json)、一般生成は [varied.json](results/varied.json)、回帰試験・CUDA 単体試験・バイナリのハッシュは [checks.json](results/checks.json) にある。パッチ ID は `67ec6530a08b`（SHA-1 の先頭 12 桁）。パッチ適用後のホストテストは 76 件成功。`checks.json` の `recall-recipe` は 65,536 × 2 枠で再ビルド版に実行した単独の検索試験。長文検索の表には配信版の結果を掲載した。プロファイル時は 8,192 × 2 枠、投機なしの対照と別ポートの試験は 65,536 × 2 枠、本番と旧 llama.cpp は 1,048,576 × 2 枠を確保した。

### 配布版のプロファイル

生成区間の GPU 時間。1 回は本体が単独生成または候補検証を行う単位で、投機時は初回の補助推論も区間に含む。短文・長文は先頭以外の 63 トークン、同時 2 件は計 126 トークンを生成した。BF16 行列積には本体の出力層と補助モデルの両方が含まれる。

| 条件 | 本体の実行回数 | FP4 行列積 (ms/回) | BF16 行列積 (ms/回) | 活性量子化 (ms/回) | 本体の Attention (ms/回) | 全 GPU カーネル (ms/回) | GPU 時間 (ms/生成トークン) |
|---|---:|---:|---:|---:|---:|---:|---:|
| W4A4・短文 | 63 | 10.19 | 1.67 | 0.71 | 0.51 | 14.23 | 14.23 |
| W4A4・長文 | 63 | 10.13 | 1.67 | 0.69 | 1.87 | 15.48 | 15.48 |
| W4A4 + DFlash-2・短文 | 30 | 10.91 | 7.25 | 0.72 | 0.52 | 21.42 | 10.20 |
| W4A4 + DFlash-2・長文 | 28 | 10.69 | 7.26 | 0.70 | 1.90 | 22.59 | 10.04 |
| W4A4 + DFlash-2・短文 2 件 | 30 | 12.14 | 7.83 | 0.71 | 1.00 | 24.61 | 5.86 |

短文で DFlash-2 を使うと、本体の実行は 63 回から 30 回に減った。1 回にかかる時間は長くなるが、生成 1 トークンあたりでは 14.23 → 10.20 ms に短縮した。残る GPU 時間のうち 50.9% は FP4 行列積、33.8% は BF16 行列積で、上位 16 候補の選択は 1 回 0.105 ms だった。

## 長文検索

疑似乱数で作った気象記録の 18% または 57% の位置にある参照コードを検索した。同時実行時の入力と正解は枠ごとに異なる。各時間には入力処理、待ち時間、回答生成を含む。

| 入力トークン | 同時件数 | 正解 | 回答 | 経過秒 |
|---:|---:|---|---|---:|
| 34,895 | 2 | AMBER-5436 | AMBER-5436 | 9.725 |
| 34,895 | 2 | PEACH-9728 | PEACH-9728 | 5.747 |
| 130,095 | 2 | AMBER-5436 | AMBER-5436 | 56.020 |
| 130,095 | 2 | PEACH-9728 | PEACH-9728 | 30.233 |
| 526,195 | 1 | AMBER-5436 | AMBER-5436 | 288.032 |
| 1,030,925 | 2 | AMBER-5436 | AMBER-5436 | 1030.736 |
| 1,030,925 | 2 | PEACH-9728 | PEACH-9728 | 2005.411 |

1,030,925 トークンの異なる入力を 2 件同時に送ったところ、最初の回答まで 17 分 11 秒、両方の回答がそろうまで 33 分 25 秒かかった。2 枠とも正答し、試験中の再起動は 0 回だった。1 枠の設定上限は 1,048,576 で、検証したのはその約 98.3% の入力と 41 トークンの生成。

再測定は `python3 bench/recall.py "$base" 2100 2 /tmp/recall.json`。第 2 引数は気象記録の行数。表の入力長に対応する行数は 2,100、7,700、31,000、60,690。第 3 引数は 31,000 行のときだけ `1`、他は `2` を指定する。負荷が高いため長文試験は専用環境で実行する。

## 検証用データの読み方

[試行ごとの判断](results/PLAN.md)・[帯域と計算量の見積もり](results/THEORY.md)・[各回の集計](results/ledger.jsonl)・[採用した条件](results/best-config.json) を収録した。時刻を記載した試行メモは日本時間、JSON のタイムスタンプは UTC。`draft-production` の `end` はワーカーで測定結果を保存したファイルの更新時刻。生成速度の計算には各リクエストの単調時計を使った。

`runs.json` の `label` で各試行を区別できる。最初の `NVFP4` と `exl3` は上流の Attention、`-window` と `-verified` は窓付き Attention に変更した後の計測。`production-w4a16` は旧 W4A16 を単独で起動した結果。

- `a4-lt` は全行で cuBLASLt を使い、`a4-small` は 32 行以下に専用カーネルを使う。`a4-fast` は RoPE と残差の正規化も変更した。
- `draft-ship` と `draft-ship-raw` は投機の有無で出力が一致しなかった試作で、選定から外した。`draft-qualified-raw` は検証と通常生成で計算順を合わせ、`draft-duo` は 2 枠の補助モデルの行列積をまとめた。
- `-top` は補助モデルの上位 16 語の探索を 64 分割し、`-mse` は重みのスケール 9 候補、`-actfast` は活性 2 候補を試した。`draft-winner-compare` はこれらを併用した。
- `draft-early-compare` は初回の補助推論の前に先頭を通知し、起動時に BF16 から量子化した。`draft-recipe` は `build.sh` で再ビルドした版。`a4-control` → `draft-pact-ab` → `a4-control2` は変換済み重みを読み、同じプロセスで投機を無効 → 有効 → 無効に切り替えた。`draft-production` は配信構成で単独起動した結果。`best-config.json` の `max_tokens` と `temperature` は翻訳試験の条件、`serve_max_tokens` は起動時の設定。

`batches` ごとの `streams` に送信、最初の非空 SSE、最後の非空 SSE の相対秒 `sent`、`first`、`last` を記録した。`token_sha` は TensorFold が返す生成トークン列の SHA-256。`server_ttft_s` はサーバー内部の最初のトークンまでの秒数。`drafted` と `accepted` は履歴からのコピーを含み、補助モデル単体の採用率には使えない。

## プロファイルの再現

`serve.sh` の `exec` と実行ファイルの間に `nsys profile --sample=none --cpuctxsw=none --trace=cuda --cuda-graph-trace=node --export=sqlite -o trace` を入れ、`--max-tokens 16384` を `--max-tokens 4096` に変えて `CONTEXT=8192 ./serve.sh` で起動する。別シェルの `bench/` で下記を実行する。`OPENAI_API_KEY` は起動例と同様に設定する。

```python
import os, types, compare
args = types.SimpleNamespace(base="http://127.0.0.1:8080", model="muse-glimmer-1.5-30b-abliterated-nvfp4", draft_off=False, timeout=180)
headers = {"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"}
for blocks, limit in [(0, 12), (16, 12), (0, 64), (16, 64)]:
    prompt = compare.workload(blocks, f"perf:{blocks}:1:0:0")
    print(compare.cohort(args, [prompt], limit, headers)["wall_s"])
```

単独計測のリクエストがすべて完了したらサーバーを停止する。2 件同時の計測では `-o trace` を `-o trace-pair` に変更してサーバーを再起動し、上のループを以下に置き換える。

```python
for limit in (12, 64):
    prompts = [compare.workload(0, f"perf:0:2:0:{i}") for i in range(2)]
    print(compare.cohort(args, prompts, limit, headers)["wall_s"])
```

並列計測が終わったらサーバーを停止し、リポジトリのルートから `python3 bench/profile.py trace.sqlite trace-pair.sqlite` で `profiles.json` に集計する。`profile.py` はファイル名の末尾が `-pair.sqlite` のトレースを並列計測として扱う。`kernel_ms` はカーネルごとの合計、`rows` は各 forward の行数、`memcpy` は転送方向・回数・バイト数・時間。`draft-pact-profile` と `draft-pact-pair` が配布版、`a4-pact-profile` が同じ重みの投機なし。プロファイラーの負荷を避けるため速度表は別に計測した。

## チェックポイントの形式と再変換

`config.json` の `quantization_config.quant_method` は `tensorfold_nvfp4_v1`。標準の Transformers や ModelOpt のローダーには対応していない。元の `model.language_model.*` と `lm_head.weight` の名前を維持したテキスト用 627 テンソルを格納する。視覚エンコーダーとアダプターを除いた。52 層の Attention・MLP の計 416 行列を量子化し、埋め込み、出力層、正規化の重みは BF16 を維持した。

各射影行列（出力 N × 入力 K）は 1 次元の U8 テンソル。先頭 N×K/2 バイトは E2M1 を下位ニブルから 2 要素ずつ詰め、続く N×K/16 バイトは cuBLASLt の `VEC16_UE4M3` 用に並べ替えたブロックスケール、末尾 4 バイトはリトルエンディアン FP32 の行列スケール。重みはブロックごとに E4M3 の 9 候補、活性は `amax/6` と `amax/4` の 2 候補から二乗誤差が小さいものを選ぶ。積和は FP32、出力は BF16。KV は BF16、残差は FP32。

変換済みの重みを使う場合、以下の作業は不要。再変換するには元ファイルと出力のために約 80 GB の空き容量を別途確保する。出力先には存在しないパスを指定する。

```bash
hf download mrfakename/Muse-Glimmer-1.5-30B-abliterated \
  --revision ab706eaaf09371da243405ac1c270a35347b28ca --local-dir bf16 \
  --include '*.safetensors' --include '*.json' --include chat_template.jinja \
  --include LICENSE --include USAGE_POLICY.md
LD_LIBRARY_PATH="$PWD/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" python3 export.py bf16 exported
(cd exported && sha256sum -c ../model.sha256)
MODEL_DIR="$PWD/exported" ./serve.sh
```

### GPU 単体の再測定

`CUDA_HOME` は CUDA 13.1.1、`TENSORFOLD_SRC` はパッチ適用済みのソース、`ORIGINAL_SRC` は同じ固定コミットの未変更ソースを指定する。別途ソースを用意し、作業ディレクトリを `bench/` にする。`build.sh` はビルド時の一時ファイルを終了時に削除する。

```bash
export LD_LIBRARY_PATH="$CUDA_HOME/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
nvcc -std=c++17 -O3 --fmad=false -arch=sm_120 -I"$TENSORFOLD_SRC/zig/kernels/cuda" \
  -L"$CUDA_HOME/lib" check-attention.cu -o /tmp/check-attention
/tmp/check-attention
flags=(-std=c++20 -O3 -arch=sm_120a -L"$CUDA_HOME/lib")
nvcc "${flags[@]}" -lcublas ceiling.cu -o /tmp/muse-ceiling
/tmp/muse-ceiling
nvcc "${flags[@]}" -I"$TENSORFOLD_SRC/zig/kernels/cuda" -lcublasLt check-fp4.cu -o /tmp/check-fp4
/tmp/check-fp4
nvcc "${flags[@]}" -I"$TENSORFOLD_SRC/zig/kernels/cuda" -lcublasLt check-top.cu -o /tmp/check-top
/tmp/check-top
nvcc "${flags[@]}" -lcublasLt check-head.cu -o /tmp/check-head
/tmp/check-head
for src in "$ORIGINAL_SRC" "$TENSORFOLD_SRC"; do
  nvcc "${flags[@]}" --fmad=false -I"$src/zig/kernels/cuda" check-ops.cu -o /tmp/check-ops
  /tmp/check-ops | sha256sum
done
```

`ceiling.cu` は順にコピー帯域（GB/s）と 4,096、8,192 の BF16 行列積（TFLOP/s）を出力する。`check-fp4.cu` の各行は出力列数、入力列数、行数、相対誤差、時間（µs）、重みサイズを時間で割った値（GB/s）、演算速度（TFLOP/s）。`check-ops.cu` は同じホストとコンパイラで生成した 2 つの出力のハッシュを比較する。

`check-top.cu` は補助モデルで 202,048 語から上位 16 個を選ぶときに語彙を 64 分割し、各部分の候補から全体の上位を求める処理を検査する。2 枠分の 30 行で、同点と NaN を含め、分割前とトークン ID とスコアが一致した。

`check-head.cu` で全 32 条件の差は 0 だった。単独生成と検証時で出力層の計算が変わらないかを調べる。入力 6,656、語彙 202,048 の BF16 行列に同じ行を 1〜32 行与え、全語彙の FP32 出力を 1 行だけ与えた結果と比較する。末尾の 3 列は単独実行との差がある要素数、同じバッチの先頭行との差がある要素数、最大絶対誤差。

## ライセンスと利用上の注意

TensorFold とパッチは [Apache 2.0](LICENSE)。[NOTICE](NOTICE) を参照。モデルには Hugging Face に収録した [ライセンス](https://huggingface.co/rariruluis/Muse-Glimmer-1.5-30B-abliterated-TensorFold-NVFP4/blob/main/LICENSE) と [Muse Glimmer Usage Policy](https://huggingface.co/rariruluis/Muse-Glimmer-1.5-30B-abliterated-TensorFold-NVFP4/blob/main/USAGE_POLICY.md) がある。元の派生モデルは拒否挙動が変更されており、有害な内容や誤った回答を生成する可能性がある。公開サービスや外部ツールに接続する前に、用途に応じたアクセス制御、出力検査、重要操作の承認を設けること。
