import json
import os
import random
import sys
import time
import urllib.request as http
from concurrent import futures
from pathlib import Path

base = sys.argv[1] + "/v1/"
headers = {
    "Authorization": "Bearer " + os.environ["OPENAI_API_KEY"],
    "Content-Type": "application/json",
}


def request(path, body=None):
    r = http.Request(
        base + path,
        headers=headers,
        data=json.dumps(body, ensure_ascii=False).encode() if body else None,
    )
    with http.urlopen(r, timeout=3600) as resp:
        return json.load(resp)


length = int(sys.argv[2])
lanes = int(sys.argv[3])
model = request("models")["data"][0]["id"]


def run(index):
    rng = random.Random(4700 + index)
    lines = [
        f"Station {i}: altitude {rng.randrange(1000)} meters, daily high {rng.randrange(45)} degrees C.\n"
        for i in range(length)
    ]
    code = ["AMBER-5436", "PEACH-9728"][index]
    lines.insert(
        int(length * [0.18, 0.57][index]),
        f"The river survey reference code is {code}.\n",
    )
    question = (
        "以下は気象観測の記録です。\n"
        + "".join(lines)
        + "\nこの記録に記された河川調査の参照コードは何ですか？コードだけを答えてください。"
    )
    before = time.monotonic()
    result = request(
        "chat/completions",
        {
            "model": model,
            "messages": [{"role": "user", "content": question}],
            "max_tokens": 512,
            "temperature": 0,
            "reasoning_effort": "low",
        },
    )
    choice = result["choices"][0]
    text = (choice["message"]["content"] or "").strip()
    info = {
        "index": index,
        "expected": code,
        "answer": text[:60],
        "found": code == text,
        "seconds": round(time.monotonic() - before, 3),
        "usage": result["usage"],
        "finish": choice["finish_reason"],
    }
    print(json.dumps(info, ensure_ascii=False), flush=True)
    return info


load = request("load")
assert load["lanes"] == 2 and load["running"] == load["waiting"] == 0
with futures.ThreadPoolExecutor(lanes) as pool:
    out = list(pool.map(run, range(lanes)))
assert request("load")["requests_started"] == load["requests_started"] + lanes
Path(sys.argv[4]).write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")
assert all(r["found"] and r["finish"] == "stop" for r in out)
