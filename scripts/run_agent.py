"""Ask the planner + specialist agent a question.

uv run --extra retrieval python scripts/run_agent.py "ما هو سن الرشد؟"
"""

from __future__ import annotations

import argparse
import json

from openai import OpenAI

from civil_code_llm.agent import CivilCodeAgent
from civil_code_llm.retrieval import Retriever


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--base-url", default="http://localhost:8000/v1")
    parser.add_argument("--planner-model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--answer-model", default="civil-code")
    args = parser.parse_args()

    agent = CivilCodeAgent(
        client=OpenAI(base_url=args.base_url, api_key="EMPTY"),
        source=Retriever(),
        planner_model=args.planner_model,
        answer_model=args.answer_model,
    )
    result = agent.run(args.question)
    print(result.answer)
    print()
    print(
        json.dumps(
            {
                "cited": result.cited_articles,
                "context": result.context_articles,
                "tool_calls": result.tool_calls,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
