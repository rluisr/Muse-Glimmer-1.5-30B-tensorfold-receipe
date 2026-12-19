#!/usr/bin/env python3
"""Measure generation on a warm Muse server with a cold prompt cache."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import statistics
import threading
import time
import urllib.request


INSTRUCTION = "请将以下英语文本翻译为日语，直接输出翻译结果，不要进行任何解释。\n\n"
SENTENCES = [
    "The city library closed its main reading room in March so that the old heating system could be replaced.",
    "Volunteers moved more than forty thousand books into a temporary warehouse near the railway station.",
    "During the renovation, children's story hours were held every Saturday morning in the community centre.",
    "The architects kept the original oak shelves but added wide windows that face the river.",
    "A new study area on the second floor offers quiet desks, power outlets and reliable wireless access.",
    "Local historians asked that the hand-painted ceiling in the entrance hall be restored rather than covered.",
    "The project took longer than planned because the roof beams turned out to be damaged by water.",
    "When the building reopened in October, a queue of visitors stretched around the corner of the square.",
    "The head librarian said that loans of printed books rose by a third in the first month.",
    "Older residents especially welcomed the lift, which makes the upper floors accessible without stairs.",
    "Next year the library plans to digitise its collection of nineteenth-century maps and newspapers.",
    "Anyone with a valid address in the district can register for a card at the front desk free of charge.",
]


def workload(blocks: int, tag: str) -> str:
    paragraphs = []
    for i in range(blocks or 1):
        k = i % len(SENTENCES)
        paragraphs.append(" ".join(SENTENCES[k:] + SENTENCES[:k]))
    # エンジン名を含めないので、両サーバーへ同じ入力が届く。
    nonce = hashlib.sha256(f"nemotron-compare-v1:{tag}".encode()).hexdigest()[:12]
    return f"[doc {nonce}]\n" + INSTRUCTION + "\n\n".join(paragraphs)


def make_body(model: str, prompt: str, tokens: int, draft_off: bool) -> dict:
    body = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": tokens,
        "stream": True,
        "stream_options": {"include_usage": True},
        "reasoning_effort": "low",
    }
    if model.endswith("uncensored"):
        body["cache_prompt"] = False
    if draft_off:
        body["draft"] = False
    return body


def read_stream(response) -> dict:
    first = last = None
    content, reasoning = [], []
    usage, runtime, speculative = {}, {}, {}
    finish, done, pieces = None, False, 0
    for raw in response:
        line = raw.decode("utf-8").strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            break
        chunk = json.loads(payload)
        if chunk.get("error"):
            raise RuntimeError(f"server stream error: {chunk['error']}")
        usage = chunk.get("usage") or usage
        runtime = chunk.get("tensorfold") or runtime
        speculative = chunk.get("speculative") or speculative
        for choice in chunk.get("choices", []):
            finish = choice.get("finish_reason") or finish
            delta = choice.get("delta") or {}
            text = delta.get("content") or ""
            thought = delta.get("reasoning_content") or delta.get("reasoning") or ""
            if text or thought:
                now = time.perf_counter()
                if first is None:
                    first = now
                last = now
                pieces += 1
                content.append(text)
                reasoning.append(thought)
    tokens = usage.get("completion_tokens")
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens", usage.get("cached_tokens"))
    if not done or finish not in {"length", "stop"} or first is None or not tokens or pieces < (1 if tokens <= 12 else 4):
        raise RuntimeError(f"incomplete/unmeasurable stream: done={done}, finish={finish}, usage={usage}, pieces={pieces}")
    if cached not in {None, 0}:
        raise RuntimeError(f"prefix cache was reused: {cached} tokens")
    text = "".join(content)
    thought = "".join(reasoning)
    return {
        "first": first,
        "last": last,
        "tokens": tokens,
        "prompt_tokens": usage.get("prompt_tokens"),
        "cached_tokens": cached,
        "pieces": pieces,
        "finish_reason": finish,
        "usage": usage,
        "runtime": runtime,
        "speculative": speculative,
        "content": text[:100],
        "text_sha256": hashlib.sha256(json.dumps([text, thought], ensure_ascii=False).encode()).hexdigest(),
    }


def cohort(args, prompts: list[str], tokens: int, headers: dict) -> dict:
    gate = threading.Barrier(len(prompts))

    def one(prompt):
        body = make_body(args.model, prompt, tokens, args.draft_off)
        request = urllib.request.Request(
            args.base.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(body).encode(), headers=headers, method="POST",
        )
        gate.wait(timeout=30)
        sent = time.perf_counter()
        with urllib.request.urlopen(request, timeout=args.timeout) as response:
            result = read_stream(response)
        result.update(sent=sent, ended=time.perf_counter(), prompt=prompt,
                      prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
        return result

    with ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        results = list(pool.map(one, prompts))
    t0 = min(r["sent"] for r in results)
    wall = max(r["last"] for r in results) - t0
    for i, r in enumerate(results):
        r["request"] = i + 1
        r["ttft_s"] = r["first"] - r["sent"]
        # 非空 SSE chunk は1 tokenとは限らない。可視chunk間の速度は推定値。
        interval = r["last"] - r["first"]
        r["decode_tps_est"] = (r["tokens"] - 1) / interval if interval else None
        for key in ["sent", "first", "last", "ended"]:
            r[key] -= t0
    return {
        "n": len(prompts), "wall_s": wall,
        "aggregate_tps": sum(r["tokens"] for r in results) / wall,
        "ttft_min_s": min(r["ttft_s"] for r in results),
        "ttft_max_s": max(r["ttft_s"] for r in results),
        "runs": results,
    }


def save(path: Path, report: dict) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def summaries(cells: list[dict]) -> list[dict]:
    out = []
    keys = list(dict.fromkeys((c["blocks"], c["n"]) for c in cells))
    for blocks, n in keys:
        group = [c for c in cells if (c["blocks"], c["n"]) == (blocks, n)]
        result = {"blocks": blocks, "n": n, "reps": len(group)}
        for key in ["wall_s", "aggregate_tps", "ttft_min_s", "ttft_max_s"]:
            result[key] = statistics.median(c[key] for c in group)
        decode = [r["decode_tps_est"] for c in group for r in c["runs"] if r["decode_tps_est"] is not None]
        result["decode_tps_est"] = statistics.median(decode) if decode else None
        result["prompt_tokens"] = sorted({r["prompt_tokens"] for c in group for r in c["runs"]})
        result["completion_tokens"] = sorted({r["tokens"] for c in group for r in c["runs"]})
        out.append(result)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=6)
    parser.add_argument("--max-tokens", type=int, default=96)
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument("--draft-off", action="store_true", help="TensorFold のみ: request の draft=false")
    args = parser.parse_args()
    if args.reps < 1 or args.max_tokens < 4:
        parser.error("--reps >= 1 and --max-tokens >= 4 are required")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Content-Type": "application/json"}
    key = os.environ.get("OPENAI_API_KEY", "")
    if key:
        headers["Authorization"] = f"Bearer {key}"
    report = {
        "started_at": datetime.now(timezone.utc).isoformat(),
        "label": args.label, "base": args.base, "model": args.model,
        "reps": args.reps, "max_tokens": args.max_tokens, "draft_off": args.draft_off,
        "fixture": "nemotron-compare-v1", "warmups": [], "performance": [],
    }
    save(args.out, report)
    for blocks in [0, 16]:
        warm = cohort(args, [workload(blocks, f"warm:{blocks}")], 8, headers)
        report["warmups"].append({"blocks": blocks, **warm})
        save(args.out, report)
    for rep in range(args.reps):
        for blocks, n in [(0, 1), (0, 2), (16, 1)]:
            prompts = [workload(blocks, f"perf:{blocks}:{n}:{rep}:{i}") for i in range(n)]
            cell = cohort(args, prompts, args.max_tokens, headers)
            if any(r["tokens"] != args.max_tokens or r["finish_reason"] != "length" for r in cell["runs"]):
                raise RuntimeError("performance request ended before max_tokens; do not compare fixed-length rates")
            report["performance"].append({"rep": rep + 1, "blocks": blocks, **cell})
            save(args.out, report)
            print(json.dumps({"label": args.label, "rep": rep + 1, "blocks": blocks, "n": n,
                              "wall_s": round(cell["wall_s"], 3),
                              "aggregate_tps": round(cell["aggregate_tps"], 1)}, ensure_ascii=False), flush=True)
    report["summary"] = summaries(report["performance"])
    report["finished_at"] = datetime.now(timezone.utc).isoformat()
    save(args.out, report)
    print(json.dumps(report["summary"], indent=2))
    print("Total wall time (s):", sum(x["wall_s"] for x in report["performance"]))


if __name__ == "__main__":
    main()
