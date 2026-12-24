from dataclasses import replace
import json
from io import BytesIO
from urllib.parse import urlsplit, parse_qs
import pytest
from openai import APIStatusError

from llm_client.providers.gemini_native import GeminiProvider, NativeResponse
from llm_client.providers.base import Usage
from llm_client.providers.retry import RateLimitExceeded, limit_retries
from llm_client.settings.profiles import load_profile, Capabilities


def mock_transport(fn):
    return lambda request, timeout: fn(request)


def response(code, *, json=None, text=None, headers=None):
    import json as codec
    return NativeResponse(code, BytesIO((text if text is not None else codec.dumps(json)).encode()), headers)


@pytest.fixture
def profile(config, monkeypatch):
    monkeypatch.setenv("FAKE_GEMINI_TEST_KEY", "synthetic-key")
    return replace(load_profile("local", config), provider="gemini_native", model="gemini-helium",
                   base_url="https://example.invalid/v1beta", api_key_env="FAKE_GEMINI_TEST_KEY",
                   capabilities=Capabilities(reasoning=True, stream_usage=True))


MESSAGES = [{"role": "system", "content": "instruction"}, {"role": "user", "content": "past"},
            {"role": "assistant", "content": "answer"}, {"role": "user", "content": "materials"},
            {"role": "user", "content": "task \u03a9"}]
USAGE = {"promptTokenCount":49,"candidatesTokenCount":3,"thoughtsTokenCount":45,"totalTokenCount":97}
RESPONSE = {"candidates":[{"content":{"parts":[{"text":"hidden","thought":True},{"text":"hel"},{"text":"lo"}]},"finishReason":"STOP"}],"usageMetadata":USAGE}


def test_g04_native_request_and_parts(profile):
    calls=[]
    def respond(req):
        calls.append(req)
        return response(200,json=RESPONSE)
    result=GeminiProvider(profile, transport=mock_transport(respond)).chat(MESSAGES, reasoning_effort="low")
    assert len(calls)==1 and urlsplit(calls[0].full_url).path=="/v1beta/models/gemini-helium:generateContent"
    assert calls[0].get_header("X-goog-api-key")=="synthetic-key" and "synthetic-key" not in calls[0].full_url
    assert json.loads(calls[0].data)=={"systemInstruction":{"parts":[{"text":"instruction"}]},
        "contents":[{"role":"user","parts":[{"text":"past"}]},{"role":"model","parts":[{"text":"answer"}]},
                    {"role":"user","parts":[{"text":"materials"},{"text":"task \u03a9"}]}],
        "generationConfig":{"maxOutputTokens":100,"thinkingConfig":{"thinkingLevel":"LOW","includeThoughts":False}}}
    assert result.content=="hello" and result.reasoning=="" and result.finish_reason=="stop"
    assert result.usage.total==97 and result.usage.reasoning==45


def sse(*objects):
    return "".join("data: "+json.dumps(obj)+"\n\n" for obj in objects)


def test_g05_stream_cumulative_usage(profile):
    chunks=[{"candidates":[{"content":{"parts":[{"text":"hel"}]}}],"usageMetadata":{"promptTokenCount":49}},
            {"candidates":[{"content":{"parts":[{"text":"lo"},{"thought":True,"text":"private"}]},"finishReason":"STOP"}]},
            {"usageMetadata":USAGE},{"usageMetadata":USAGE}]
    parts=[]
    def respond(req):
        assert urlsplit(req.full_url).path.endswith(":streamGenerateContent") and parse_qs(urlsplit(req.full_url).query)["alt"]==["sse"]
        return response(200,text=sse(*chunks),headers={"content-type":"text/event-stream"})
    result=GeminiProvider(profile,transport=mock_transport(respond)).chat(MESSAGES,on_token=parts.append)
    assert result.content=="hello" and parts==["hel","lo"] and result.usage.total==97
    single=GeminiProvider(profile,transport=mock_transport(lambda req:response(200,json=RESPONSE))).chat(MESSAGES)
    assert result.usage==single.usage and result.finish_reason==single.finish_reason


@pytest.mark.parametrize("code",[400,401,403,429,503])
def test_g06_http_failure_no_leak_no_fallback(profile,code):
    calls=[]
    def respond(req):
        calls.append(urlsplit(req.full_url).path)
        return response(code,json={"error":{"message":"synthetic-key private-body"}})
    with limit_retries(1),pytest.raises((APIStatusError,RateLimitExceeded)) as caught:
        GeminiProvider(profile,transport=mock_transport(respond)).chat(MESSAGES)
    assert len(calls)==1 and "synthetic-key" not in str(caught.value) and "private-body" not in str(caught.value)


def test_g06_empty_blocked_invalid_truncated_timeout(profile):
    def call(data):
        return GeminiProvider(profile,transport=mock_transport(lambda req:response(200,json=data))).chat(MESSAGES)
    assert call({"candidates":[]}).content==""
    blocked=call({"promptFeedback":{"blockReason":"SAFETY"},"usageMetadata":USAGE})
    assert blocked.content=="" and blocked.finish_reason=="content_filter" and blocked.usage.total==97
    with pytest.raises(RuntimeError): call({"candidates":"bad"})
    def partial(req):
        return response(200,text=sse({"candidates":[{"content":{"parts":[{"text":"partial"}]}}]}))
    with pytest.raises(RuntimeError): GeminiProvider(profile,transport=mock_transport(partial)).chat(MESSAGES,on_token=lambda _:None)
    def timeout(req): raise TimeoutError("synthetic-key")
    with pytest.raises(TimeoutError) as caught: GeminiProvider(profile,transport=mock_transport(timeout)).chat(MESSAGES)
    assert "synthetic-key" not in str(caught.value)


def test_g05_multiline_crlf_and_last_usage_only(profile):
    first = '{"candidates":[{"content":{"parts":[{"text":"hello"}]},"finishReason":"STOP"}]}'
    last = json.dumps({"usageMetadata":USAGE})
    text = "data: " + first + "\r\n\r\ndata: " + last[:1] + "\r\ndata: " + last[1:] + "\r\n\r\n"
    result=GeminiProvider(profile,transport=mock_transport(lambda req:response(200,text=text))).chat(MESSAGES,on_token=lambda _:None)
    assert result.content=="hello" and result.usage.total==97


def test_g06_429_policy_and_redirect_no_follow(profile, monkeypatch):
    from llm_client.providers import retry
    from llm_client.providers.gemini_native import _NoRedirect
    monkeypatch.setattr(retry.time,"sleep",lambda _:None)
    calls=[]
    def respond(req):
        calls.append(req)
        return response(429,json={},headers={"Retry-After":"0"}) if len(calls)<3 else response(200,json=RESPONSE)
    assert GeminiProvider(profile,transport=mock_transport(respond)).chat(MESSAGES).content=="hello"
    assert len(calls)==3
    assert _NoRedirect().redirect_request(calls[0],None,302,"",{},"https://other.invalid") is None
    calls.clear()
    def redirect(req):
        calls.append(req)
        return response(302,json={},headers={"Location":"https://other.invalid"})
    with pytest.raises(APIStatusError) as caught: GeminiProvider(profile,transport=mock_transport(redirect)).chat(MESSAGES)
    assert len(calls)==1 and caught.value.status_code==302 and not caught.value.request.headers


STREAM_USAGE = {
    "promptTokenCount": 10,
    "candidatesTokenCount": 1,
    "totalTokenCount": 11,
    "thoughtsTokenCount": 0,
    "cachedContentTokenCount": 0,
}


def stream_candidate(text=None, *, finish=None, thought=False, usage=None):
    candidate = {}
    if text is not None:
        candidate["content"] = {"parts": [{"text": text, "thought": thought}]}
    if finish is not None:
        candidate["finishReason"] = finish
    event = {"candidates": [candidate]}
    if usage is not None:
        event["usageMetadata"] = usage
    return event


def chat_stream(profile, events, emitted=None):
    http_response = response(200, text=sse(*events))
    sent = []
    def respond(request):
        sent.append(request)
        return http_response

    provider = GeminiProvider(profile, transport=mock_transport(respond))
    try:
        return provider.chat(MESSAGES, on_token=(emitted if emitted is not None else []).append)
    finally:
        assert len(sent) == 1 and http_response.stream.closed


@pytest.mark.parametrize("thought", [False, True])
def test_g18_rejects_text_after_stop(profile, thought):
    emitted = []
    with pytest.raises(RuntimeError) as caught:
        chat_stream(profile, [
            stream_candidate("part1", finish="STOP"),
            stream_candidate("unaccepted-text", thought=thought),
        ], emitted)
    assert "unaccepted-text" not in str(caught.value)
    assert emitted == ["part1"]


def test_g19_max_tokens_cannot_be_overwritten_by_stop(profile):
    emitted = []
    with pytest.raises(RuntimeError):
        chat_stream(profile, [
            stream_candidate("part1", finish="MAX_TOKENS"),
            stream_candidate("part2", finish="STOP"),
        ], emitted)
    assert emitted == ["part1"]


@pytest.mark.parametrize(("first", "second"), [
    ("STOP", "MAX_TOKENS"), ("SAFETY", "RECITATION"), ("OTHER_A", "OTHER_B"),
])
def test_g20_conflicting_finish_reasons_without_additional_text(profile, first, second):
    with pytest.raises(RuntimeError):
        chat_stream(profile, [
            stream_candidate("part1", finish=first),
            stream_candidate(finish=second),
        ])


def test_g21_usage_only_is_allowed_after_finish(profile):
    emitted = []
    result = chat_stream(profile, [
        stream_candidate("part1", finish="MAX_TOKENS"),
        stream_candidate(finish="MAX_TOKENS"),
        {"candidates": [], "usageMetadata": STREAM_USAGE},
    ], emitted)
    assert emitted == ["part1"] and result.content == "part1" and result.finish_reason == "length"
    assert result.usage.total == 11 and result.usage.completion == 1


@pytest.mark.parametrize("trailing", [None, {}, {"promptTokenCount": 10}])
@pytest.mark.parametrize("thought", [False, True])
def test_g22_stale_counters_are_only_a_lower_bound(profile, trailing, thought):
    from llm_client.usage import UsageComparison, account_usage

    events = [
        stream_candidate("part1", usage=STREAM_USAGE),
        stream_candidate("part2", finish="STOP", thought=thought),
    ]
    if trailing is not None:
        events.append({"usageMetadata": trailing})
    result = chat_stream(profile, events)
    accounting = account_usage(result.usage)
    assert result.finish_reason == "stop" and result.content == ("part1" if thought else "part1part2")
    assert result.usage.prompt == 10 and result.usage.cached == 0
    assert result.usage.total is None and result.usage.completion is None and result.usage.reasoning is None
    assert result.usage.raw == STREAM_USAGE
    assert accounting.total is None and accounting.total_source == "unknown"
    assert accounting.minimum == 11 and not accounting.inconsistent
    assert UsageComparison.from_usage(None, result.usage).status == "partial"


@pytest.mark.parametrize(("input_rate", "output_rate"), [("1.50", "7.50"), ("0", "0")])
def test_g23_exact_price_unknown_with_stale_counts(profile, input_rate, output_rate):
    from llm_client.pricing import Tariff, calculate_cost_details
    from llm_client.usage import account_usage, usage_from_record, usage_record

    result = chat_stream(profile, [
        stream_candidate("part1", usage=STREAM_USAGE),
        stream_candidate("part2", finish="STOP"),
    ])
    tariff = Tariff("gemini", "gemini-helium", "2026-01-01", "local", input_rate, output_rate)
    cost = calculate_cost_details(result.usage, tariff)
    assert cost.nano is None and cost.reason == "incomplete_usage"
    record = usage_record(result.usage, cost.reason)
    assert record["accounted_total"] is None and record["minimum"] == 11
    reloaded = usage_from_record(json.loads(json.dumps(record)))
    assert account_usage(reloaded) == account_usage(result.usage)
    assert calculate_cost_details(reloaded, tariff) == cost and reloaded.raw == STREAM_USAGE


def test_g23_a_fresh_total_alone_cannot_validate_an_old_output_breakdown(profile):
    from llm_client.pricing import Tariff, calculate_cost_details
    from llm_client.usage import account_usage

    result = chat_stream(profile, [
        stream_candidate("part1", usage=STREAM_USAGE),
        stream_candidate("part2", finish="STOP", usage={"totalTokenCount": 12}),
    ])
    tariff = Tariff("gemini", "gemini-helium", "2026-01-01", "local", "1.50", "7.50")
    assert result.usage.total == account_usage(result.usage).total == 12
    assert result.usage.completion is None and result.usage.reasoning is None
    assert calculate_cost_details(result.usage, tariff).nano is None


def test_g23_stale_total_only_stays_partial_in_storage_and_cli(profile, tmp_path, run_client):
    from pathlib import Path
    from uuid import uuid4

    from alembic import command
    from alembic.config import Config
    from typer.testing import CliRunner

    from llm_client import LLMClient, cli
    from llm_client.usage import account_usage

    prior = {"totalTokenCount": 11}
    result = chat_stream(profile, [
        stream_candidate("part1", usage=prior),
        stream_candidate("part2", finish="STOP"),
    ])
    run_client.chat.return_value = result
    db = tmp_path / "stale.sqlite3"
    cfg = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    cfg.attributes["database_path"] = db
    command.upgrade(cfg, "head")
    (tmp_path / "config/pricing.yaml").write_text(
        "rates:\n  - provider: gemini\n    base_url: https://example.invalid/v1\n    model: test-cloud\n"
        "    effective_from: 2026-01-01\n    source: local\n    input: 1.50\n    output: 7.50\n",
        encoding="utf-8",
    )
    root = tmp_path / "project"
    root.mkdir()
    rid = uuid4()
    with LLMClient(tmp_path, database=db, provider_factory=run_client.factory) as client:
        project = client.register_project(root)
        session = client.create_session(project.id)
        first = client.ask("task", project_id=project.id, session_id=session.id, request_id=rid)
        assert first.cost_usd_nano is None and first.usage_comparison.status == "partial"
    with LLMClient(tmp_path, database=db, provider_factory=run_client.factory) as client:
        restored = client.ask("task", project_id=project.id, session_id=session.id, request_id=rid)
        assert restored.stats.usage_details["minimum"] == account_usage(restored.stats.usage()).minimum == 11
        assert restored.stats.usage_details["cost_reason"] == "incomplete_usage"
        assert restored.stats.usage().raw == prior
        assert restored.stats.total_tokens is None and restored.cost_usd_nano is None
        row = client.stats(session_id=session.id).total
        assert (row.partial, row.missing, row.complete) == (1, 0, 0)
        assert row.total_tokens is row.accounted_tokens is row.cost_usd_nano is None
    assert run_client.factory.call_count == 1
    stats = CliRunner().invoke(cli.app, ["stats", "--database", str(db), "--session-id", str(session.id)])
    assert stats.exit_code == 0 and "\u0447\u0430\u0441\u0442\u0438\u0447\u043d\u0430\u044f 1" in stats.output


@pytest.mark.parametrize("same_event", [False, True])
def test_g24_complete_final_usage_restores_exact_accounting(profile, same_event):
    from llm_client.pricing import Tariff, calculate_cost_details
    from llm_client.usage import UsageComparison, account_usage

    final = dict(STREAM_USAGE, candidatesTokenCount=3, thoughtsTokenCount=2, totalTokenCount=15)
    events = [
        stream_candidate("part1", usage=STREAM_USAGE),
        stream_candidate("part2", finish="STOP", usage=final if same_event else None),
    ]
    if not same_event:
        events.append({"usageMetadata": final})
    result = chat_stream(profile, events)
    accounting = account_usage(result.usage)
    tariff = Tariff("gemini", "gemini-helium", "2026-01-01", "local", "1.50", "7.50")
    assert result.content == "part1part2" and result.finish_reason == "stop"
    assert accounting.total == 15 and accounting.total_source == "api" and not accounting.inconsistent
    assert UsageComparison.from_usage(None, result.usage).status == "complete"
    assert calculate_cost_details(result.usage, tariff).nano == 52500
