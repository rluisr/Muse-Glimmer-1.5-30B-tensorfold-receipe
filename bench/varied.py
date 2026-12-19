import json
import os
import statistics
import sys
import time
import urllib.request as u
from pathlib import Path

base = sys.argv[1] + "/v1/"
headers = {
    "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
    "Content-Type": "application/json",
}


def call(path, body=None):
    r = u.Request(
        base + path,
        data=json.dumps(body, ensure_ascii=False).encode() if body else None,
        headers=headers,
    )
    with u.urlopen(r, timeout=240) as resp:
        return json.load(resp)


model = call("models")["data"][0]["id"]
llama = model.endswith("uncensored")
compare = not llama and "--plain" not in sys.argv[3:]
tests = [
    "Pythonで、長さが異なる複数の整数リストを受け取り、共通要素を重複なく昇順で返す関数を書いてください。計算量とテスト例も説明して。",
    "出張で京都に2泊3日滞在します。朝は早めに出発し、徒歩と公共交通機関だけで回れる案を日ごとに提案してください。",
    "Explain how a database index helps a range query and when a full table scan may be faster. Give an example using SQL.",
    "以下の単語をすべて一度ずつ使って、自然な日本語の短い物語を作ってください。山道、懐中時計、靴の跡、紙飛行機、まなざし。",
    "Compute the sum of the first 20 odd positive integers, then derive and prove the formula for an arbitrary number n of terms.",
    "サービスの稼働時間が99.9%と99.99%のとき、30日間に許される停止時間を比較してください。計算過程を示してください。",
]


def run(q, flag):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": q}],
        "temperature": 0,
        "max_tokens": 256,
        "reasoning_effort": "low",
        **({"cache_prompt": False} if llama else {"draft": flag}),
    }
    t = time.monotonic()
    res = call("chat/completions", body)
    elapsed = time.monotonic() - t
    spec = res["speculative"] if not llama else {"accepted": 0, "drafted": 0, "rounds": 0}
    nt = res["usage"]["completion_tokens"]
    if llama:
        assert res["timings"]["cache_n"] == 0
        r = {"tokens_per_second": res["timings"]["predicted_per_second"], "token_sha256": None}
    else:
        r = res["tensorfold"]
        assert r["drafts"] == flag
        assert (spec["drafted"] != 0) == flag
    text = res["choices"][0]["message"].get("content") or ""
    assert (
        nt > 0
        and spec["accepted"] <= spec["drafted"]
        and (flag or spec["drafted"] == 0)
    )
    print(
        flag,
        nt,
        round(r["tokens_per_second"], 2),
        spec["accepted"],
        spec["rounds"],
        text[:24].replace("\n", " "),
        flush=True,
    )
    return {
        "prompt": q,
        "draft": flag,
        "tokens": nt,
        "tps": r["tokens_per_second"],
        "wall_s": elapsed,
        "finish": res["choices"][0]["finish_reason"],
        "sha": r["token_sha256"],
        "spec": spec,
        "content": text[:100],
    }


if not llama:
    load = call("load")
    assert load["running"] == 0
    if compare:
        kv = load["draft_kv"]
        assert kv["bytes"] == 83886080 and kv["dtype"] == "bf16"
results = []
for i, q in enumerate(tests):
    flags = [False, True] if i % 2 == 0 else [True, False]
    for flag in flags if compare else [False]:
        results.append(run(q, flag))
Path(sys.argv[2]).write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
for flag in [False, True] if compare else [False]:
    rows = [r for r in results if r["draft"] == flag]
    print(
        "median",
        flag,
        statistics.median(r["tps"] for r in rows),
        "weighted",
        sum(r["tokens"] for r in rows) / sum(r["wall_s"] for r in rows),
    )
if compare:
    assert sum(r["spec"]["accepted"] for r in results) > 0
    assert all(a["sha"] and a["sha"] == b["sha"] for a, b in zip(results[::2], results[1::2]))
    print("matched", len(tests))
