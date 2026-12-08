"""Load test for any OpenAI-compatible server (vLLM, Ollama, TGI, ...).

Sends streaming chat requests at fixed concurrency levels and records, per
request, time-to-first-token (TTFT), end-to-end latency and output tokens.
Running the same script against Ollama and vLLM gives a like-for-like
comparison of the two serving stacks.
"""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class RequestStats:
    ttft: float
    latency: float
    output_tokens: int
    ok: bool


def percentile(values: Sequence[float], q: float) -> float:
    """Nearest-rank percentile, q in [0, 100]."""
    if not values:
        return math.nan
    ordered = sorted(values)
    rank = max(1, math.ceil(q / 100 * len(ordered)))
    return ordered[rank - 1]


def summarize_run(stats: Sequence[RequestStats], wall_seconds: float, concurrency: int) -> dict[str, float]:
    ok = [s for s in stats if s.ok]
    tokens = sum(s.output_tokens for s in ok)
    return {
        "concurrency": concurrency,
        "requests": len(stats),
        "errors": len(stats) - len(ok),
        "requests_per_second": len(ok) / wall_seconds if wall_seconds > 0 else 0.0,
        "output_tokens_per_second": tokens / wall_seconds if wall_seconds > 0 else 0.0,
        "ttft_p50": percentile([s.ttft for s in ok], 50),
        "ttft_p95": percentile([s.ttft for s in ok], 95),
        "latency_p50": percentile([s.latency for s in ok], 50),
        "latency_p95": percentile([s.latency for s in ok], 95),
    }


async def one_request(client: Any, model: str, messages: list[dict], max_tokens: int) -> RequestStats:
    start = time.perf_counter()
    ttft: float | None = None
    chunks = 0
    usage_tokens: int | None = None
    try:
        stream = await client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=max_tokens,
            temperature=0,
            stream=True,
            stream_options={"include_usage": True},
        )
        async for chunk in stream:
            if chunk.usage is not None:
                usage_tokens = chunk.usage.completion_tokens
            if chunk.choices and chunk.choices[0].delta.content:
                if ttft is None:
                    ttft = time.perf_counter() - start
                chunks += 1
    except Exception:  # noqa: BLE001 - any server error counts as a failed request
        return RequestStats(ttft=math.nan, latency=time.perf_counter() - start, output_tokens=0, ok=False)
    latency = time.perf_counter() - start
    # Fall back to counting streamed chunks if the server sends no usage block.
    return RequestStats(
        ttft=ttft if ttft is not None else latency,
        latency=latency,
        output_tokens=usage_tokens if usage_tokens is not None else chunks,
        ok=True,
    )


async def run_level(
    client: Any,
    model: str,
    prompts: Sequence[list[dict]],
    concurrency: int,
    num_requests: int,
    max_tokens: int,
) -> dict[str, float]:
    semaphore = asyncio.Semaphore(concurrency)

    async def worker(i: int) -> RequestStats:
        async with semaphore:
            return await one_request(client, model, list(prompts[i % len(prompts)]), max_tokens)

    start = time.perf_counter()
    stats = await asyncio.gather(*(worker(i) for i in range(num_requests)))
    return summarize_run(stats, time.perf_counter() - start, concurrency)


def to_markdown(rows: Sequence[dict[str, float]]) -> str:
    header = (
        "| Concurrency | Req/s | Output tok/s | TTFT p50 (s) | TTFT p95 (s) "
        "| Latency p50 (s) | Latency p95 (s) | Errors |\n"
        "|---:|---:|---:|---:|---:|---:|---:|---:|"
    )
    lines = [
        f"| {r['concurrency']} | {r['requests_per_second']:.2f} | {r['output_tokens_per_second']:.1f} "
        f"| {r['ttft_p50']:.2f} | {r['ttft_p95']:.2f} | {r['latency_p50']:.2f} "
        f"| {r['latency_p95']:.2f} | {r['errors']} |"
        for r in rows
    ]
    return "\n".join([header, *lines])
