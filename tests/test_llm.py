import json

import httpx
import pytest

from devirag.config import RAGConfig
from devirag.llm import Delta, OpenAICompatibleLLM, ThinkSplitter, complete, split_think


def run(splitter: ThinkSplitter, pieces: list[str]) -> list[Delta]:
    out: list[Delta] = []
    for p in pieces:
        out += splitter.feed(p)
    out += splitter.flush()
    merged: list[Delta] = []
    for d in out:
        if merged and merged[-1].kind == d.kind:
            merged[-1] = Delta(d.kind, merged[-1].text + d.text)
        else:
            merged.append(d)
    return merged


TEXT = "<think>plan it</think>\n\nFinal answer [1]."


@pytest.mark.parametrize("size", [1, 2, 3, 5, 7, 100])
def test_think_split_across_any_boundary(size):
    pieces = [TEXT[i : i + size] for i in range(0, len(TEXT), size)]
    assert run(ThinkSplitter(), pieces) == [
        Delta("reasoning", "plan it"),
        Delta("answer", "Final answer [1]."),
    ]


def test_think_starts_open_when_template_preopens():
    out = run(ThinkSplitter(starts_in_reasoning=True), ["reason", "ing</th", "ink>ans", "wer"])
    assert out == [Delta("reasoning", "reasoning"), Delta("answer", "answer")]


def test_no_think_tags_and_lookalike_text():
    assert run(ThinkSplitter(), ["a < b and <thin", " ice"]) == [
        Delta("answer", "a < b and <thin ice")
    ]


def test_split_think_non_streaming():
    assert split_think("r1</think> ans").answer == "ans"
    assert split_think("r1</think> ans").reasoning == "r1"
    assert split_think("plain").answer == "plain"
    assert split_think("<think>x</think>y").reasoning == "x"


def _sse(chunks: list[dict]) -> bytes:
    body = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
    return body.encode()


def _chunk(delta: dict) -> dict:
    return {
        "id": "x",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "m",
        "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
    }


def make_llm(chunks: list[dict], seen: list) -> OpenAICompatibleLLM:
    from openai import OpenAI

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(json.loads(request.content))
        return httpx.Response(
            200, content=_sse(chunks), headers={"content-type": "text/event-stream"}
        )

    client = OpenAI(
        base_url="http://test/v1",
        api_key="k",
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )
    cfg = RAGConfig(llm_model="m", max_new_tokens=77, llm_extra_body={"reasoning_effort": "low"})
    return OpenAICompatibleLLM(cfg, client=client)


def test_openai_backend_reasoning_field_and_inline_think():
    seen: list = []
    llm = make_llm(
        [
            _chunk({"role": "assistant", "reasoning_content": "field-reasoning "}),
            _chunk({"reasoning": "more"}),
            _chunk({"content": "<think>inline</th"}),
            _chunk({"content": "ink>Hello"}),
            _chunk({"content": " world [1]"}),
        ],
        seen,
    )
    c = complete(llm, [{"role": "user", "content": "hi"}])
    assert c.answer == "Hello world [1]"
    assert c.reasoning == "field-reasoning moreinline"
    body = seen[0]
    assert body["model"] == "m" and body["max_tokens"] == 77 and body["stream"] is True
    assert body["reasoning_effort"] == "low"  # extra_body passthrough
