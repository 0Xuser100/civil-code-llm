import asyncio
import math
from types import SimpleNamespace

from civil_code_llm.benchmark import RequestStats, percentile, run_level, summarize_run, to_markdown


def test_percentile_nearest_rank():
    values = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
    assert percentile(values, 50) == 5
    assert percentile(values, 95) == 10
    assert math.isnan(percentile([], 50))


def test_summarize_excludes_failed_requests():
    stats = [
        RequestStats(0.1, 1.0, 100, True),
        RequestStats(0.3, 2.0, 50, True),
        RequestStats(math.nan, 5, 0, False),
    ]
    row = summarize_run(stats, wall_seconds=2.0, concurrency=2)
    assert row["errors"] == 1
    assert row["requests_per_second"] == 1.0
    assert row["output_tokens_per_second"] == 75.0
    assert "| 2 |" in to_markdown([row])


class FakeStream:
    def __init__(self, tokens):
        self.items = [
            SimpleNamespace(usage=None, choices=[SimpleNamespace(delta=SimpleNamespace(content=t))])
            for t in tokens
        ]
        self.items.append(SimpleNamespace(usage=SimpleNamespace(completion_tokens=len(tokens)), choices=[]))

    def __aiter__(self):
        self._it = iter(self.items)
        return self

    async def __anext__(self):
        try:
            return next(self._it)
        except StopIteration:
            raise StopAsyncIteration from None


def test_run_level_with_fake_server():
    async def create(**kwargs):
        assert kwargs["stream"] is True
        return FakeStream(["a", "b", "c"])

    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
    prompts = [[{"role": "user", "content": "hi"}]]
    row = asyncio.run(run_level(client, "m", prompts, concurrency=4, num_requests=8, max_tokens=16))
    assert row["requests"] == 8 and row["errors"] == 0
    assert row["output_tokens_per_second"] > 0
