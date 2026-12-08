"""Planner + specialist agent.

* The **planner** (base Qwen2.5 with tool calling, served by vLLM with
  ``--enable-auto-tool-choice --tool-call-parser hermes``) decides what to look
  up: it can rewrite the question, run several searches and fetch articles by
  number, e.g. when one article refers to another.
* The **specialist** (the LoRA adapter on the same vLLM server) writes the
  final answer from the collected articles, in exactly the format it was
  fine-tuned on.

Both talk to one OpenAI-compatible server, so they share GPU memory: vLLM
routes each request to the base model or the adapter by the ``model`` name.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

from civil_code_llm.corpus import Article, build_messages
from civil_code_llm.metrics import extract_article_numbers

PLANNER_PROMPT = """You research questions about the Egyptian Civil Code.
Use the tools to find every article needed to answer the user's question.
Search in Arabic and in English if that helps. If an article refers to another
article, fetch it. When you have enough articles, or the Civil Code clearly
does not cover the question, reply with the single word DONE."""

TOOLS: list[dict[str, Any]] = [
    {
        "type": "function",
        "function": {
            "name": "search_civil_code",
            "description": "Semantic search over Egyptian Civil Code articles (Arabic or English).",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Search query."},
                    "k": {"type": "integer", "minimum": 1, "maximum": 10, "default": 5},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_article",
            "description": "Fetch one Civil Code article by its number.",
            "parameters": {
                "type": "object",
                "properties": {"article_number": {"type": "integer"}},
                "required": ["article_number"],
            },
        },
    },
]


class ArticleSource(Protocol):
    def search(self, query: str, k: int = 5) -> list[Article]: ...

    def get(self, article_number: int) -> Article | None: ...


@dataclass
class AgentResult:
    answer: str
    cited_articles: list[int]
    context_articles: list[int]
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _render(article: Article, limit: int = 600) -> dict[str, Any]:
    return {
        "article_number": article.article_number,
        "text_ar": article.text_ar[:limit],
        "text_en": article.text_en[:limit],
    }


class CivilCodeAgent:
    def __init__(
        self,
        client: Any,
        source: ArticleSource,
        planner_model: str,
        answer_model: str,
        max_steps: int = 4,
        max_context_articles: int = 5,
    ) -> None:
        self.client = client
        self.source = source
        self.planner_model = planner_model
        self.answer_model = answer_model
        self.max_steps = max_steps
        self.max_context_articles = max_context_articles

    def _run_tool(self, name: str, args: dict[str, Any], found: dict[int, Article]) -> Any:
        if name == "search_civil_code":
            k = max(1, min(int(args.get("k", 5)), 10))
            hits = self.source.search(str(args.get("query", "")), k)
            for a in hits:
                found.setdefault(a.article_number, a)
            return [_render(a) for a in hits]
        if name == "get_article":
            article = self.source.get(int(args["article_number"]))
            if article is None:
                return {"error": "article not found"}
            found.setdefault(article.article_number, article)
            return _render(article, limit=2000)
        return {"error": f"unknown tool {name}"}

    def collect(self, question: str) -> tuple[list[Article], list[dict[str, Any]]]:
        """Run the planner loop and return the articles it gathered (in order)."""
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": PLANNER_PROMPT},
            {"role": "user", "content": question},
        ]
        found: dict[int, Article] = {}
        trace: list[dict[str, Any]] = []

        for _ in range(self.max_steps):
            response = self.client.chat.completions.create(
                model=self.planner_model,
                messages=messages,
                tools=TOOLS,
                tool_choice="auto",
                temperature=0,
            )
            message = response.choices[0].message
            calls = message.tool_calls or []
            if not calls:
                break
            messages.append(
                {
                    "role": "assistant",
                    "content": message.content or "",
                    "tool_calls": [
                        {
                            "id": c.id,
                            "type": "function",
                            "function": {"name": c.function.name, "arguments": c.function.arguments},
                        }
                        for c in calls
                    ],
                }
            )
            for call in calls:
                try:
                    args = json.loads(call.function.arguments or "{}")
                    output = self._run_tool(call.function.name, args, found)
                except (json.JSONDecodeError, KeyError, TypeError, ValueError) as exc:
                    args, output = {}, {"error": f"bad arguments: {exc}"}
                trace.append({"tool": call.function.name, "args": args})
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(output, ensure_ascii=False),
                    }
                )

        if not found:  # planner made no useful call: fall back to plain retrieval
            for a in self.source.search(question, self.max_context_articles):
                found.setdefault(a.article_number, a)
            trace.append({"tool": "search_civil_code", "args": {"query": question}, "fallback": True})

        return list(found.values())[: self.max_context_articles], trace

    def run(self, question: str) -> AgentResult:
        articles, trace = self.collect(question)
        response = self.client.chat.completions.create(
            model=self.answer_model,
            messages=build_messages(question, articles),
            temperature=0,
            max_tokens=512,
        )
        answer = (response.choices[0].message.content or "").strip()
        return AgentResult(
            answer=answer,
            cited_articles=extract_article_numbers(answer),
            context_articles=[a.article_number for a in articles],
            tool_calls=trace,
        )
