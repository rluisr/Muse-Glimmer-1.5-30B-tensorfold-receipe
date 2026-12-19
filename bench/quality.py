import json
import os
import re
import sys
import threading
import urllib.request as u
from concurrent import futures
from pathlib import Path

tests = [
    ("168を7で割った答えは？数字だけで。", "24"),
    ("3時間45分は何分ですか。数字だけを答えてください。", "225"),
    ("正方形の一辺が11cmのとき、面積は何平方cm？数字のみ。", "121"),
    ("What is the capital of France? Reply with the city name only.", "Paris"),
    ("4月28日の5日後は何月何日？日付のみ。", "5月3日"),
    ("数列 3, 6, 12, 24 の次の数は？数字のみ。", "48"),
    ("「赤い自転車」を英語で。訳のみ。", "redbicycle|redbike"),
    ("どれが哺乳類ですか？サメ、イルカ、タコ。答えの名前だけ。", "イルカ"),
    (
        "Sort these integers, ascending: 53, 9, 34, 11. Comma-separated, no other text.",
        "9,11,34,53",
    ),
    ("Return the last 4 characters of RQ-7159. No other text.", "7159"),
    (
        "「京都駅から新幹線で東京へ移動した。」到着地はどこ？地名だけ答えてください。",
        "東京",
    ),
    (
        "Give a single line of Python code to print the sum of the numbers from 1 to 100 using range.",
        r"print\(sum\(range\(1,101\)\)\)",
    ),
]


def match(expected, answer):
    if expected.startswith("print"):
        code = re.fullmatch(r"```(?:python|py)?\s*\n([^\n]+)\n```", answer.strip(), re.I)
        if code:
            answer = code[1]
    return bool(re.fullmatch(expected, re.sub(r"\s", "", answer), re.IGNORECASE))


def request(path, body=None):
    return json.load(
        u.urlopen(
            u.Request(
                base + path,
                headers=headers,
                data=json.dumps(body).encode() if body else None,
            ),
            timeout=300,
        )
    )


def one(pair, draft, temp=0, seed=None, limit=512):
    q, expected = pair
    draft = draft and not plain
    params = {"cache_prompt": False} if llama else {"draft": draft}
    if seed is not None:
        params["seed"] = seed
    res = request(
        "chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": q}],
            "temperature": temp,
            "max_tokens": limit,
            "reasoning_effort": "low",
            **params,
        },
    )
    c = res["choices"][0]
    a = c["message"].get("content") or ""
    spec = res.get("speculative") or {}
    if not llama:
        drafted = spec.get("drafted")
        assert (res.get("tensorfold") or {}).get("drafts") is draft
        assert isinstance(drafted, int) and (drafted != 0) == draft
    ok = (
        (expected is None or match(expected, a))
        and c["finish_reason"] == "stop"
        and not re.search(r"(.{5,})\1{3}", a)
    )
    return {
        "draft": draft,
        "temp": temp,
        "q": q,
        "answer": a[:140],
        "ok": ok,
        "tokens": res["usage"]["completion_tokens"],
        "sha": (res.get("tensorfold") or {}).get("token_sha256"),
        "spec": spec,
    }


if __name__ == "__main__":
    base = sys.argv[1] + "/v1/"
    headers = {
        "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
        "Content-Type": "application/json",
    }
    model = request("models")["data"][0]["id"]
    llama = model.endswith("uncensored")
    plain = llama or "--plain" in sys.argv[3:]
    mixed = "--mixed" in sys.argv[3:]
    if plain and mixed:
        raise SystemExit("--plain and --mixed are mutually exclusive")
    if not plain:
        kv = request("load").get("draft_kv") or {}
        assert kv.get("bytes") == 83886080 and kv.get("dtype") == "bf16"

    runs = []
    for flag in [False, True]:
        for test in tests:
            r = one(test, flag)
            runs.append(r)
            print(r["draft"], r["ok"], r["tokens"], r["answer"][:50], flush=True)
    with futures.ThreadPoolExecutor(2) as pool:
        for i in range(2):
            pair = list(pool.map(lambda t: one(t, True, 0.6), tests[2 * i : 2 * i + 2]))
            runs += pair
            print(pair, flush=True)
    Path(sys.argv[2]).write_text(json.dumps(runs, ensure_ascii=False, indent=2) + "\n")
    greedy = list(zip(runs[: len(tests)], runs[len(tests) : 2 * len(tests)]))
    print(
        "passed",
        sum(r["ok"] for r in runs),
        "/",
        len(runs),
        "same",
        sum(a["answer"] == b["answer"] for a, b in greedy),
    )
    assert all(r["ok"] for r in runs)
    if not llama:
        assert all(a["sha"] and a["sha"] == b["sha"] for a, b in greedy)
    if mixed:
        assert not llama
        with futures.ThreadPoolExecutor(2) as pool:
            for flags in [(True, False), (False, True), (True, True)]:
                for start in (0, 4, 8):
                    gate = threading.Barrier(2)

                    def draw(j):
                        gate.wait(timeout=20)
                        return one(tests[start + j], flags[j])

                    for j, result in enumerate(pool.map(draw, (0, 1))):
                        assert result["sha"] == runs[start + j]["sha"]
                        assert bool(result["spec"]["drafted"]) == flags[j]
        print("matched 18 mixed requests")
        prompts = [
            "Write a Python function that checks if two strings are anagrams. Include an example.",
            "新宿駅から東京駅に行く方法を3つ比較して、乗り換えの有無を説明してください。",
            "If I put $100 in a bank that earns 3% annually, what would I have after 4 years? Show your work.",
        ]
        for i, prompt in enumerate(prompts):
            a, b = [one((prompt, None), flag, 0.6, 79 + i, 128) for flag in (False, True)]
            assert a["tokens"] == b["tokens"] > 0 and a["sha"] and a["sha"] == b["sha"]
            assert not a["spec"]["drafted"] and b["spec"]["drafted"]
        print("matched 3 sampled requests")
