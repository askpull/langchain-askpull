# ruff: noqa: RUF012
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from unittest import mock

import askpull
import pytest
from langchain_core.messages import ToolMessage
from langchain_tests.unit_tests import ToolsUnitTests

from langchain_askpull import AskPullAnswers, AskPullBrandVisibility, AskPullTaskAnswers, AskPullToolkit


def answer(number, outcome="answered", **extra):
    result = {
        "text": f"Answer {number}",
        "sources": [
            {"url": "https://a.example", "title": "A", "cited": True},
            {"url": "https://b.example", "title": "B", "cited": False},
            {"url": "https://c.example", "title": "C", "cited": None},
        ],
        "search_queries": ["crm"],
        "captured_at": "2026-12-26T00:00:00Z",
    }
    done = outcome == "answered"
    return {
        "answer_id": f"req_{number}", "engine": "doubao.web", "prompt": "Q", "sample": 1, "outcome": outcome,
        "error": None, "result": result if done else None, **extra,
    }  # fmt: skip


RATE = {"value": 0.5, "low": 0.2, "high": 0.8, "count": 1, "sample_size": 2, "enough": False, "method": "x"}


class Api(BaseHTTPRequestHandler):
    def do_POST(self):
        size = int(self.headers.get("Content-Length", 0))
        body = json.loads(self.rfile.read(size)) if size else None
        state = self.server.state
        state["seen"].append((self.path, dict(self.headers), body))
        if self.path in state["errors"]:
            status, reply = state["errors"][self.path]
        elif self.path == "/v1/answers/quote":
            status, reply = 200, {"max_price_usd": state["price"]}
        elif self.path == "/v1/answers":
            status, reply = 202, {"task_id": "task_1"}
        elif self.path == "/v1/reports/visibility":
            row = {"engine": "doubao.web", "status_counts": {"answered": 2}, "mention_rate": RATE,
                   "citation_rate": None, "brands": None}  # fmt: skip
            status, reply = 200, {"rows": [row]}
        else:
            offset = int(self.path.split("offset=")[1])
            answers = state["answers"]
            pending = any(a["outcome"] == "pending" for a in answers)
            status, reply = 200, {
                "status": "processing" if pending else "completed",
                "charged_micros": 19100,
                "requests": answers[offset : offset + 10],
                "next_offset": offset + 10 if offset + 10 < len(answers) else None,
            }  # fmt: skip
        self.send_response(status)
        self.end_headers()
        self.wfile.write(json.dumps(reply).encode())

    do_GET = do_POST

    def log_message(self, *args):
        pass


@pytest.fixture
def api(socket_enabled):
    server = HTTPServer(("127.0.0.1", 0), Api)
    server.state = {"seen": [], "price": 0.0191, "answers": [answer(1)], "errors": {}}
    threading.Thread(target=server.serve_forever, daemon=True).start()
    server.state["client"] = askpull.AskPull("ap_test", f"http://127.0.0.1:{server.server_port}", retries=0)
    with mock.patch.object(askpull.time, "sleep"):
        yield server.state
    server.shutdown()
    server.server_close()


def call(tool, **args):
    message = tool.invoke({"type": "tool_call", "id": "1", "name": tool.name, "args": args})
    assert isinstance(message, ToolMessage)
    return message


def test_asks_the_default_platforms_and_returns_every_page(api):
    api["answers"] = [answer(n) for n in range(12)]
    message = call(AskPullAnswers(client=api["client"], request={"thinking": True}), questions=["Q"], samples=2)
    _, submit = [s for s in api["seen"] if s[0].startswith("/v1/answers")]
    assert submit[2] == {
        "prompts": ["Q"], "engines": ["doubao.web", "deepseek.web", "chatgpt.web"], "samples": 2, "thinking": True,
    }  # fmt: skip
    assert submit[1]["X-Max-Price"] == "0.019100"
    content = json.loads(message.content)
    assert (content["task_id"], content["status"], content["pending"]) == ("task_1", "completed", 0)
    assert content["charged_usd"] == 0.0191
    assert len(content["answers"]) == len(message.artifact) == 12
    first = content["answers"][0]
    assert first["cited"] == ["https://a.example"]
    assert first["found_not_cited"] == ["https://b.example"]
    assert first["sources_unclear"] == ["https://c.example"]


def test_the_model_cannot_go_over_the_price_limit(api):
    message = call(AskPullAnswers(client=api["client"], max_price=0.01), questions=["Q"], max_price=5)
    assert message.status == "error"
    assert "over the limit of $0.01" in message.content
    assert [s[0] for s in api["seen"]] == ["/v1/answers/quote"]


def test_a_slow_task_returns_what_is_ready_and_can_be_read_later(api):
    api["answers"] = [answer(1), answer(2, "pending")]
    content = json.loads(call(AskPullAnswers(client=api["client"], max_wait=0), questions=["Q"]).content)
    assert (content["status"], content["pending"], len(content["answers"])) == ("processing", 1, 1)
    api["answers"][1] = answer(2, "failed", error="timeout")
    content = json.loads(call(AskPullTaskAnswers(client=api["client"]), task_id=content["task_id"]).content)
    assert content["pending"] == 0
    assert [(a["outcome"], a["answer"], a["error"]) for a in content["answers"]] == [
        ("answered", "Answer 1", None),
        ("failed", None, "timeout"),
    ]


def test_a_rejected_request_reaches_the_model_without_the_key(api):
    api["errors"]["/v1/answers"] = (402, {"error": "insufficient_balance"})
    message = call(AskPullAnswers(client=api["client"]), questions=["Q"])
    assert message.status == "error"
    assert "insufficient_balance" in message.content
    assert "ap_test" not in message.content


def test_brand_visibility_sends_only_what_was_given(api):
    message = call(AskPullBrandVisibility(client=api["client"]), task_ids=["task_1"], brand="Acme", aliases=["ACME"])
    assert api["seen"][-1][2] == {"task_ids": ["task_1"], "brand": "Acme", "aliases": ["ACME"]}
    row = json.loads(message.content)["platforms"][0]
    assert row["mention_rate"]["value"] == 0.5
    assert row["citation_rate"] is None
    assert message.artifact["rows"][0]["engine"] == "doubao.web"


def test_the_toolkit_shares_its_settings(monkeypatch):
    monkeypatch.setenv("ASKPULL_KEY", "ap_test")
    ask, read, count = AskPullToolkit(platforms=["qwen.web"], max_price=0.02).get_tools()
    assert (ask.platforms, ask.max_price) == (["qwen.web"], 0.02)
    assert ask.client is read.client is count.client


def test_a_missing_key_is_explained(monkeypatch):
    monkeypatch.delenv("ASKPULL_KEY", raising=False)
    with pytest.raises(ValueError, match="Set ASKPULL_KEY"):
        AskPullAnswers()


def test_the_key_is_not_printed():
    assert "ap_test" not in repr(AskPullAnswers(api_key="ap_test"))


class Standard(ToolsUnitTests):
    @property
    def tool_constructor_params(self):
        return {"api_key": "ap_test"}


class TestAnswers(Standard):
    tool_constructor = AskPullAnswers
    tool_invoke_params_example = {"questions": ["Which CRM suits a team of five?"]}

    @property
    def init_from_env_params(self):
        return {"ASKPULL_KEY": "ap_env"}, {}, {"api_key": "ap_env"}


class TestTaskAnswers(Standard):
    tool_constructor = AskPullTaskAnswers
    tool_invoke_params_example = {"task_id": "task_1"}


class TestBrandVisibility(Standard):
    tool_constructor = AskPullBrandVisibility
    tool_invoke_params_example = {"task_ids": ["task_1"], "brand": "Acme"}
