import json
from types import SimpleNamespace

from civil_code_llm.agent import CivilCodeAgent


class FakeSource:
    def __init__(self, articles):
        self.articles = {a.article_number: a for a in articles}
        self.queries = []

    def search(self, query, k=5):
        self.queries.append(query)
        return list(self.articles.values())[:k]

    def get(self, article_number):
        return self.articles.get(article_number)


def _tool_call(i, name, args):
    return SimpleNamespace(id=f"call_{i}", function=SimpleNamespace(name=name, arguments=json.dumps(args)))


def _response(content="", tool_calls=None):
    message = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message)])


class ScriptedClient:
    """Planner turns come from ``planner_script``; the answer model echoes a fixed answer."""

    def __init__(self, planner_script, answer):
        self.planner_script = list(planner_script)
        self.answer = answer
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(kwargs)
        if kwargs["model"] == "planner":
            return self.planner_script.pop(0) if self.planner_script else _response("DONE")
        return _response(self.answer)


def test_agent_uses_tools_then_specialist(articles):
    source = FakeSource(articles)
    client = ScriptedClient(
        [
            _response(tool_calls=[_tool_call(1, "search_civil_code", {"query": "سن الرشد", "k": 2})]),
            _response(tool_calls=[_tool_call(2, "get_article", {"article_number": 100})]),
            _response("DONE"),
        ],
        answer="سن الرشد إحدى وعشرون سنة (المادة 44).",
    )
    agent = CivilCodeAgent(client, source, planner_model="planner", answer_model="specialist")
    result = agent.run("ما هو سن الرشد؟")

    assert [c["tool"] for c in result.tool_calls] == ["search_civil_code", "get_article"]
    assert result.context_articles == [44, 45, 100]
    assert result.cited_articles == [44]
    final = client.requests[-1]
    assert final["model"] == "specialist" and "tools" not in final
    assert "Article 100\n" in final["messages"][1]["content"]
    # tool results were fed back to the planner with matching ids
    planner_msgs = client.requests[2]["messages"]
    assert [m["tool_call_id"] for m in planner_msgs if m["role"] == "tool"] == ["call_1", "call_2"]


def test_agent_falls_back_to_search_when_planner_does_nothing(articles):
    source = FakeSource(articles)
    client = ScriptedClient([_response("DONE")], answer="The answer cannot be determined.")
    result = CivilCodeAgent(client, source, "planner", "specialist", max_context_articles=3).run("q?")
    assert source.queries == ["q?"]
    assert result.context_articles == [44, 45, 100]
    assert result.tool_calls[-1]["fallback"] is True


def test_agent_survives_bad_tool_arguments(articles):
    bad = SimpleNamespace(id="x", function=SimpleNamespace(name="get_article", arguments="{not json"))
    client = ScriptedClient([_response(tool_calls=[bad]), _response("DONE")], answer="ok")
    result = CivilCodeAgent(client, FakeSource(articles), "planner", "specialist").run("q?")
    assert result.tool_calls[0]["tool"] == "get_article"
    assert result.answer == "ok"
