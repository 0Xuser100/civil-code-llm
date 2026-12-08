"""Throughput / latency benchmark for an OpenAI-compatible server.

    uv run python scripts/benchmark_serving.py --model civil-code --name vllm-lora
    uv run python scripts/benchmark_serving.py --base-url http://localhost:11434/v1 \
        --model qwen2.5:3b --name ollama

Prompts are the real evaluation prompts (system + 5 retrieved articles +
question), so the numbers reflect this workload rather than a toy prompt.
"""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from openai import AsyncOpenAI

from civil_code_llm.benchmark import run_level, to_markdown
from civil_code_llm.corpus import Article, build_messages


def load_prompts(cases_path: Path, contexts_path: Path) -> list[list[dict]]:
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    contexts = json.loads(contexts_path.read_text(encoding="utf-8"))
    return [
        build_messages(case["question"], [Article(**a) for a in contexts[str(case["id"])]]) for case in cases
    ]


async def main_async(args: argparse.Namespace) -> None:
    client = AsyncOpenAI(base_url=args.base_url, api_key=args.api_key)
    prompts = load_prompts(args.cases, args.contexts)

    # Warm-up so model loading / CUDA graph capture is not measured.
    await run_level(client, args.model, prompts, concurrency=1, num_requests=2, max_tokens=args.max_tokens)

    rows = []
    for level in args.concurrency:
        n = max(args.requests_per_level, level * 2)
        row = await run_level(client, args.model, prompts, level, n, args.max_tokens)
        rows.append(row)
        print(
            f"concurrency={level:>3}  {row['requests_per_second']:.2f} req/s  "
            f"{row['output_tokens_per_second']:.1f} tok/s  p95={row['latency_p95']:.2f}s"
        )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / f"bench_{args.name}.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    table = to_markdown(rows)
    (args.out_dir / f"bench_{args.name}.md").write_text(table + "\n", encoding="utf-8")
    print(table)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--concurrency", type=int, nargs="+", default=[1, 4, 8, 16, 32])
    parser.add_argument("--requests-per-level", type=int, default=50)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--cases", type=Path, default=Path("data/eval_cases.json"))
    parser.add_argument("--contexts", type=Path, default=Path("data/eval_contexts.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    asyncio.run(main_async(parser.parse_args()))


if __name__ == "__main__":
    main()
