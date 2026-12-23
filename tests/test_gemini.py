from toolagent.app import App
from toolagent.cli import chat
from toolagent.gemini import GeminiLLM, clean_schema
from toolagent.graph import build_graph

SIG = {"google": {"thought_signature": "abc"}}


def test_tool_round_trip_keeps_thought_signature(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test")
    llm, sent = GeminiLLM(), []

    def fake(payload):
        sent.append(payload)
        if len(sent) == 1:
            message = {"tool_calls": [{"id": "c1", "extra_content": SIG, "function": {
                "name": "system_search", "arguments": '{"scope": "requests"}'}}]}
        else:
            message = {"content": "done"}
        return {"choices": [{"message": message}]}

    llm._post = fake
    reply, _ = chat(build_graph(App(llm)), {"configurable": {"thread_id": "g"}}, [],
                    "status of my last request?", "u1", lambda p: True)
    assistant, result = sent[1]["messages"][-2:]
    assert reply == "done"
    assert assistant["tool_calls"][0]["extra_content"] == SIG
    assert result["role"] == "tool" and result["tool_call_id"] == "c1"


def test_schema_is_reduced_for_gemini():
    out = clean_schema({"type": "object", "required": ["a", "ghost"], "properties": {
        "a": {"type": "array"}, "n": {"type": "integer", "enum": [1, 2]}}})
    assert out["required"] == ["a"] and out["properties"]["a"]["items"] == {"type": "object"}
    assert "enum" not in out["properties"]["n"]
