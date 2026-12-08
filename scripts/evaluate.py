"""Score a model on the 25 Civil Code evaluation questions.

Works against any OpenAI-compatible endpoint, so the same command scores the
Ollama baseline and the vLLM-served adapter:

    # baseline (Ollama)
    uv run python scripts/evaluate.py --base-url http://localhost:11434/v1 \
        --model qwen2.5:3b --name ollama-base

    # base and fine-tuned on vLLM (one server, two model names)
    uv run python scripts/evaluate.py --model Qwen/Qwen2.5-3B-Instruct --name vllm-base
    uv run python scripts/evaluate.py --model civil-code --name vllm-finetuned
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import asdict
from pathlib import Path

from openai import OpenAI

from civil_code_llm.corpus import Article, build_context, build_messages
from civil_code_llm.metrics import score_case, summarize


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--model", required=True)
    parser.add_argument("--name", required=True, help="label for the results file")
    parser.add_argument("--cases", type=Path, default=Path("data/eval_cases.json"))
    parser.add_argument("--contexts", type=Path, default=Path("data/eval_contexts.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("results"))
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key=args.api_key)
    cases = json.loads(args.cases.read_text(encoding="utf-8"))
    contexts = json.loads(args.contexts.read_text(encoding="utf-8"))

    results = []
    for case in cases:
        articles = [Article(**a) for a in contexts[str(case["id"])]]
        start = time.perf_counter()
        response = client.chat.completions.create(
            model=args.model,
            messages=build_messages(case["question"], articles),
            temperature=0,
            max_tokens=512,
        )
        latency = time.perf_counter() - start
        answer = (response.choices[0].message.content or "").strip()
        result = score_case(case, answer, build_context(articles), latency)
        results.append(result)
        print(
            f"[{case['id']:>2}] cite={result.citation_correct!s:5} "
            f"abstain={result.abstained!s:5} {latency:5.2f}s"
        )

    summary = summarize(results)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    out = args.out_dir / f"eval_{args.name}.json"
    out.write_text(
        json.dumps(
            {
                "model": args.model,
                "base_url": args.base_url,
                "metrics": summary,
                "results": [asdict(r) for r in results],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
