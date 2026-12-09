import json

import httpx
import pytest

from metricmind.errors import LLMError
from metricmind.llm import OllamaLLM, ScriptedLLM, extract_json


@pytest.mark.parametrize("text, expected", [
    ('{"a": 1}', {"a": 1}),
    ('```json\n{"a": [1, 2]}\n```', {"a": [1, 2]}),
    ('Sure! Here is the plan:\n{"intent": "metric", "steps": []}\nHope that helps.', {"intent": "metric", "steps": []}),
    ('{"a": 1, "b": [1, 2,],}', {"a": 1, "b": [1, 2]}),
    ('[1, 2, 3]', [1, 2, 3]),
    ('{"text": "curly } inside", "n": 2}', {"text": "curly } inside", "n": 2}),
    ('Use {braces} like so: {"ok": true}', {"ok": True}),
    ('{"a": {"b": 1}, }', {"a": {"b": 1}}),
])
def test_extract_json(text, expected):
    assert extract_json(text) == expected


@pytest.mark.parametrize("text", ["no json here", "", "5", '"just a string"', "{broken", "```json\nnot json\n```"])
def test_extract_json_failures(text):
    with pytest.raises(LLMError, match="valid JSON"):
        extract_json(text)


def _llm(handler, **kw):
    return OllamaLLM("http://ollama.test", "qwen-test", transport=httpx.MockTransport(handler), **kw)


def test_ollama_request_and_response():
    seen = []

    def handler(request):
        seen.append((request.url.path, json.loads(request.content)))
        return httpx.Response(200, json={"message": {"role": "assistant", "content": "hello"},
                                         "prompt_eval_count": 11, "eval_count": 3})

    llm = _llm(handler)
    r = llm.complete("be brief", "hi", json_mode=True, max_tokens=50)
    path, body = seen[0]
    assert path == "/api/chat" and body["model"] == "qwen-test" and body["stream"] is False
    assert body["messages"] == [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
    assert body["format"] == "json" and body["options"]["temperature"] == 0.0 and body["options"]["num_predict"] == 50
    assert (r.text, r.model, r.prompt_tokens, r.completion_tokens) == ("hello", "qwen-test", 11, 3)
    llm.complete("s", "u")
    assert "format" not in seen[1][1]


def test_ollama_retries_server_errors_once():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(503, text="busy")
        return httpx.Response(200, json={"message": {"content": "ok"}})

    assert _llm(handler).complete("s", "u").text == "ok" and len(calls) == 2
    with pytest.raises(LLMError, match="500"):
        _llm(lambda r: httpx.Response(500, text="boom")).complete("s", "u")


def test_ollama_errors_are_actionable():
    with pytest.raises(LLMError) as e:
        _llm(lambda r: httpx.Response(404, json={"error": "model 'qwen-test' not found"})).complete("s", "u")
    assert "ollama pull qwen-test" in e.value.suggestions

    def down(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(LLMError, match="cannot reach"):
        _llm(down).complete("s", "u")
    with pytest.raises(LLMError, match="400"):
        _llm(lambda r: httpx.Response(400, text="bad request")).complete("s", "u")
    with pytest.raises(LLMError, match="unexpected"):
        _llm(lambda r: httpx.Response(200, json={"nope": 1})).complete("s", "u")
    with pytest.raises(LLMError, match="unexpected"):
        _llm(lambda r: httpx.Response(200, json={"message": {"content": 5}})).complete("s", "u")


def test_scripted_llm():
    llm = ScriptedLLM(["one", "two"])
    assert llm.complete("s", "u").text == "one" and llm.complete("s2", "u2", json_mode=True).text == "two"
    assert [c["system"] for c in llm.calls] == ["s", "s2"] and llm.calls[1]["json_mode"] is True
    with pytest.raises(LLMError, match="no more"):
        llm.complete("s", "u")
    assert ScriptedLLM(lambda s, u: u.upper()).complete("s", "abc").text == "ABC"
